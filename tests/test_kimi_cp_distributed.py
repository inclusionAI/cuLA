# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Run with two or more ranks under ``torchrun``."""

import inspect
import os

import pytest
import torch
import torch.distributed as dist


def _relative_rms(actual, expected):
    delta = actual.float() - expected.float()
    return delta.norm() / expected.float().norm().clamp_min(1e-8)


@pytest.mark.distributed
def test_cudnn_kda_cp_matches_monolithic_forward_backward():
    if int(os.environ.get("WORLD_SIZE", "1")) < 2:
        pytest.skip("launch this deterministic fixture with at least two processes")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    prev_allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl")
    try:
        cudnn_la = pytest.importorskip("cudnn.linear_attention")
        try:
            supports_initial_state = "initial_state" in inspect.signature(cudnn_la.kimi_delta_attention).parameters
        except (TypeError, ValueError):
            supports_initial_state = False
        if not supports_initial_state:
            pytest.skip("cuDNN Frontend build does not include KDA state inputs")
        capability_major = torch.cuda.get_device_capability(local_rank)[0]
        if capability_major < 9:
            pytest.skip("cuDNN Kimi CP requires SM90 or newer")
        if (
            capability_major >= 10
            and "preceding_state_update" not in inspect.signature(cudnn_la.kimi_delta_attention).parameters
        ):
            pytest.skip("the Blackwell build does not include concatenated KDA summary apply")

        def stage(name):
            print(f"rank={local_rank} stage={name}", flush=True)

        from cula.distributed import AllGatherKimiCPTransport, build_kimi_cp_plan, cudnn_kda_cp

        device = torch.device("cuda", local_rank)
        generator = torch.Generator(device=device).manual_seed(20261102)
        heads, key_dim, value_dim = 8, 128, 128
        lengths = (48, 112)
        total = sum(lengths)
        global_cu_cpu = torch.tensor([0, lengths[0], total], dtype=torch.int32)
        global_cu = global_cu_cpu.to(device)
        plan = build_kimi_cp_plan(global_cu_cpu, group=dist.group.WORLD)
        boundary_transport = AllGatherKimiCPTransport.prepare(
            plan,
            heads=heads,
            key_dim=key_dim,
            value_dim=value_dim,
            device=device,
        )
        local_cu = torch.tensor(plan.local_cu_seqlens, dtype=torch.int32, device=device)
        start, end = plan.token_start, plan.token_end

        def randn(*shape, dtype=torch.bfloat16):
            return torch.randn(*shape, dtype=dtype, device=device, generator=generator)

        q = torch.nn.functional.normalize(randn(total, heads, key_dim).float(), dim=-1).to(torch.bfloat16)
        k = torch.nn.functional.normalize(randn(total, heads, key_dim).float(), dim=-1).to(torch.bfloat16)
        v = randn(total, heads, value_dim)
        g = -(0.01 + 0.04 * torch.rand(total, heads, key_dim, dtype=torch.float32, device=device, generator=generator))
        beta = torch.sigmoid(randn(total, heads, dtype=torch.float32))
        grad_output = randn(total, heads, value_dim)

        full_inputs = [tensor.detach().clone().requires_grad_(True) for tensor in (q, k, v, g, beta)]
        local_inputs = [tensor[start:end].detach().clone().requires_grad_(True) for tensor in (q, k, v, g, beta)]

        stage("monolithic-forward-start")
        full_output, _ = cudnn_la.kimi_delta_attention(
            *full_inputs,
            global_cu,
            output_final_state=True,
            batch_invariant=True,
            plan_name=None,
        )
        stage("monolithic-forward-done")
        full_output.backward(grad_output)
        stage("monolithic-backward-done")
        stage("cp-forward-start")
        local_output = cudnn_kda_cp(
            *local_inputs,
            local_cu,
            plan=plan,
            group=dist.group.WORLD,
            boundary_transport=boundary_transport,
        )
        stage("cp-forward-done")
        local_output.backward(grad_output[start:end])
        stage("cp-backward-done")

        torch.testing.assert_close(local_output, full_output[start:end], rtol=2e-2, atol=1e-2)
        for actual, expected in zip(local_inputs, full_inputs):
            assert torch.isfinite(actual.grad).all()
            delta = (actual.grad.float() - expected.grad[start:end].float()).abs()
            assert delta.max().item() <= 1.25e-1
            assert _relative_rms(actual.grad, expected.grad[start:end]).item() < 5e-2

        # Regression 1 (P1-1): Reusing one prepared AllGatherKimiCPTransport across two distinct
        # forwards before backpropagating must not overwrite saved rank-1 incoming states.
        single_len = 160
        single_cu_cpu = torch.tensor([0, single_len], dtype=torch.int32)
        single_plan = build_kimi_cp_plan(single_cu_cpu, group=dist.group.WORLD)
        single_local_cu = torch.tensor(single_plan.local_cu_seqlens, dtype=torch.int32, device=device)
        s0, s1 = single_plan.token_start, single_plan.token_end

        def make_span_inputs(seed):
            gen = torch.Generator(device=device).manual_seed(seed)
            q_s = torch.nn.functional.normalize(
                torch.randn(single_len, heads, key_dim, device=device, generator=gen), dim=-1
            ).to(torch.bfloat16)
            k_s = torch.nn.functional.normalize(
                torch.randn(single_len, heads, key_dim, device=device, generator=gen), dim=-1
            ).to(torch.bfloat16)
            v_s = torch.randn(single_len, heads, value_dim, dtype=torch.bfloat16, device=device, generator=gen)
            g_s = -(0.01 + 0.04 * torch.rand(single_len, heads, key_dim, dtype=torch.float32, device=device, generator=gen))
            b_s = torch.sigmoid(torch.randn(single_len, heads, dtype=torch.float32, device=device, generator=gen))
            do_s = torch.randn(single_len, heads, value_dim, dtype=torch.bfloat16, device=device, generator=gen)
            return [t[s0:s1].detach().clone() for t in (q_s, k_s, v_s, g_s, b_s)], do_s[s0:s1]

        raw_a, do_a = make_span_inputs(20261229)
        raw_b, do_b = make_span_inputs(20261230)
        backends_to_check = ("hopper-native-summary", "hopper-state-probe") if capability_major == 9 else ("auto",)
        for cp_backend in backends_to_check:
            shared_tp = AllGatherKimiCPTransport.prepare(
                single_plan, heads=heads, key_dim=key_dim, value_dim=value_dim, device=device
            )
            sep_tp_a = AllGatherKimiCPTransport.prepare(
                single_plan, heads=heads, key_dim=key_dim, value_dim=value_dim, device=device
            )
            sep_tp_b = AllGatherKimiCPTransport.prepare(
                single_plan, heads=heads, key_dim=key_dim, value_dim=value_dim, device=device
            )
            in_a = [t.clone().requires_grad_(True) for t in raw_a]
            in_b = [t.clone().requires_grad_(True) for t in raw_b]
            out_a = cudnn_kda_cp(
                *in_a,
                single_local_cu,
                plan=single_plan,
                group=dist.group.WORLD,
                boundary_transport=shared_tp,
                backend=cp_backend,
            )
            out_b = cudnn_kda_cp(
                *in_b,
                single_local_cu,
                plan=single_plan,
                group=dist.group.WORLD,
                boundary_transport=shared_tp,
                backend=cp_backend,
            )
            out_a.backward(do_a)
            out_b.backward(do_b)

            ref_a = [t.clone().requires_grad_(True) for t in raw_a]
            ref_b = [t.clone().requires_grad_(True) for t in raw_b]
            ref_out_a = cudnn_kda_cp(
                *ref_a,
                single_local_cu,
                plan=single_plan,
                group=dist.group.WORLD,
                boundary_transport=sep_tp_a,
                backend=cp_backend,
            )
            ref_out_a.backward(do_a)
            ref_out_b = cudnn_kda_cp(
                *ref_b,
                single_local_cu,
                plan=single_plan,
                group=dist.group.WORLD,
                boundary_transport=sep_tp_b,
                backend=cp_backend,
            )
            ref_out_b.backward(do_b)

            torch.testing.assert_close(out_a, ref_out_a, rtol=1e-3, atol=1e-3)
            torch.testing.assert_close(out_b, ref_out_b, rtol=1e-3, atol=1e-3)
            for got_t, exp_t in zip(in_a, ref_a):
                torch.testing.assert_close(got_t.grad, exp_t.grad, rtol=1e-3, atol=1e-3)
            for got_t, exp_t in zip(in_b, ref_b):
                torch.testing.assert_close(got_t.grad, exp_t.grad, rtol=1e-3, atol=1e-3)

        # Regression 2 (P1-2): CUDA BF16 autocast with unequal packed boundary spans must keep
        # FP32 summaries and match non-autocast outputs and gradients without hanging peers.
        ac_cu_cpu = torch.tensor([0, 96, 1280], dtype=torch.int32)
        ac_plan = build_kimi_cp_plan(ac_cu_cpu, group=dist.group.WORLD)
        ac_local_cu = torch.tensor(ac_plan.local_cu_seqlens, dtype=torch.int32, device=device)
        ac_s, ac_e = ac_plan.token_start, ac_plan.token_end
        ac_gen = torch.Generator(device=device).manual_seed(20261231)
        ac_total = 1280
        ac_q = torch.nn.functional.normalize(
            torch.randn(ac_total, heads, key_dim, device=device, generator=ac_gen), dim=-1
        ).to(torch.bfloat16)
        ac_k = torch.nn.functional.normalize(
            torch.randn(ac_total, heads, key_dim, device=device, generator=ac_gen), dim=-1
        ).to(torch.bfloat16)
        ac_v = torch.randn(ac_total, heads, value_dim, dtype=torch.bfloat16, device=device, generator=ac_gen)
        ac_g = -(0.01 + 0.04 * torch.rand(ac_total, heads, key_dim, dtype=torch.float32, device=device, generator=ac_gen))
        ac_b = torch.sigmoid(torch.randn(ac_total, heads, dtype=torch.float32, device=device, generator=ac_gen))
        ac_do = torch.randn(ac_total, heads, value_dim, dtype=torch.bfloat16, device=device, generator=ac_gen)

        ac_ref_in = [t[ac_s:ac_e].detach().clone().requires_grad_(True) for t in (ac_q, ac_k, ac_v, ac_g, ac_b)]
        ac_ref_out = cudnn_kda_cp(*ac_ref_in, ac_local_cu, plan=ac_plan, group=dist.group.WORLD)
        ac_ref_out.backward(ac_do[ac_s:ac_e])

        ac_in = [t[ac_s:ac_e].detach().clone().requires_grad_(True) for t in (ac_q, ac_k, ac_v, ac_g, ac_b)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ac_out = cudnn_kda_cp(*ac_in, ac_local_cu, plan=ac_plan, group=dist.group.WORLD)
            ac_out.backward(ac_do[ac_s:ac_e])
        torch.testing.assert_close(ac_out, ac_ref_out, rtol=1e-3, atol=1e-3)
        for got_t, exp_t in zip(ac_in, ac_ref_in):
            torch.testing.assert_close(got_t.grad, exp_t.grad, rtol=1e-3, atol=1e-3)

        # Regression 3 (P1-4): Pinned cuDNN Hopper wrapper rejects gate_domain='log2' and
        # allow_neg_eigval=True before collective communication.
        if capability_major == 9:

            class _NoCommTransport:
                def boundary_summaries(self, *args, **kwargs):
                    raise AssertionError("collective transport must not run for unsupported Hopper options")

            for bad_kwargs in ({"gate_domain": "log2"}, {"allow_neg_eigval": True}):
                for cp_backend in ("auto", "hopper-native-summary", "hopper-state-probe"):
                    with pytest.raises(ValueError):
                        cudnn_kda_cp(
                            *[t.detach() for t in local_inputs],
                            local_cu,
                            plan=plan,
                            group=dist.group.WORLD,
                            boundary_transport=_NoCommTransport(),
                            backend=cp_backend,
                            **bad_kwargs,
                        )
        dist.barrier()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_allow_tf32
        dist.destroy_process_group()


if __name__ == "__main__":
    test_cudnn_kda_cp_matches_monolithic_forward_backward()
