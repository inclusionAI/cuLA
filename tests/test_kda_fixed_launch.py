from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")

from triton.runtime.autotuner import Autotuner

from cula._device import _device_sm, get_device_sm
from cula._vendor.fla.ops.common import chunk_delta_h as common
from cula._vendor.fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64
from cula._vendor.fla.ops.cp import chunk_delta_h as cp
from cula._vendor.fla.ops.cp.chunk_delta_h import merge_fwd_bwd_kernel, pre_process_bwd_kernel_merged
from cula.kda import chunk_bwd


@pytest.mark.parametrize(
    "kernel", [merge_fwd_bwd_kernel, pre_process_bwd_kernel_merged, chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64]
)
def test_backward_state_launch_does_not_benchmark_candidates(kernel):
    # A rejected launch used to retain the entire training step through its traceback.
    while hasattr(kernel, "fn"):
        assert not isinstance(kernel, Autotuner)
        kernel = kernel.fn


@pytest.fixture
def mock_sm(monkeypatch):
    # Use meta tensors so every architecture and large packed shape can be tested on one host.
    def set_sm(sm):
        def capability(device):
            assert device == torch.device("meta")
            return sm

        monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
        monkeypatch.setattr(torch.version, "hip", None)

    _device_sm.cache_clear()
    yield set_sm
    _device_sm.cache_clear()


def test_sm_cache_is_per_device(monkeypatch):
    calls = []

    def capability(device):
        calls.append(device.index)
        return [(9, 0), (10, 0), (10, 3)][device.index]

    _device_sm.cache_clear()
    try:
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
        for idx, expected in [(0, 90), (1, 100), (2, 103), (1, 100), (0, 90)]:
            monkeypatch.setattr(torch.cuda, "current_device", lambda idx=idx: idx)
            assert get_device_sm(torch.device("cuda")) == expected
            assert get_device_sm(torch.device("cuda", idx)) == expected
        assert calls == [0, 1, 2]
    finally:
        _device_sm.cache_clear()


def launch_args(monkeypatch, kernel, wrapper, **inputs):
    class Captured(Exception):
        pass

    def capture(*args, **kwargs):
        raise Captured(kwargs)

    monkeypatch.setattr(kernel, "run", capture)
    with pytest.raises(Captured) as call:
        wrapper(**inputs)
    return call.value.args[0]


@pytest.mark.parametrize(
    ("sm", "heads", "width", "tokens", "expected"),
    [
        ((9, 0), 16, 128, 4096, (32, 4)),
        ((9, 0), 64, 128, 4096, (64, 3)),
        ((9, 0), 47, 128, 4097, (32, 4)),
        ((9, 0), 48, 128, 4097, (64, 3)),
        ((9, 0), 80, 128, 4097, (64, 2)),
        ((9, 0), 32, 128, 16384, (32, 4)),
        ((9, 0), 64, 256, 4096, (32, 1)),
        ((9, 0), 64, 128, 127, (32, 1)),
        ((10, 0), 64, 128, 4096, (32, 1)),
        ((10, 3), 64, 128, 4096, (32, 1)),
    ],
)
def test_delta_h_route_uses_tensor_device_and_shape(monkeypatch, mock_sm, sm, heads, width, tokens, expected):
    mock_sm(sm)
    k = torch.empty((1, tokens, heads, width), device="meta")
    config = launch_args(
        monkeypatch, common.chunk_gated_delta_rule_fwd_kernel_h_blockdim64, common.chunk_gated_delta_rule_fwd_h, k=k, w=k, u=k
    )
    assert (config["BV"], config["num_stages"]) == expected


@pytest.mark.parametrize(
    ("sm", "heads", "tokens", "backward", "expected_cp", "expected_dav"),
    [
        ((10, 0), 16, 4096, False, (4, 4), (8, 2)),
        ((10, 0), 32, 16384, True, (8, 3), (8, 2)),
        ((10, 0), 24, 2047, True, (8, 3), (8, 2)),
        ((10, 0), 8, 1023, True, (4, 1), (4, 3)),
        ((10, 3), 40, 16383, False, (4, 4), (8, 2)),
        ((9, 0), 64, 4096, True, (4, 3), (4, 4)),
        ((9, 0), 24, 1024, False, (4, 4), (4, 3)),
        ((8, 9), 48, 4097, True, (4, 1), (4, 3)),
    ],
)
def test_cp_and_dav_launch(monkeypatch, mock_sm, sm, heads, tokens, backward, expected_cp, expected_dav):
    mock_sm(sm)
    x = torch.empty((1, tokens, heads, 128), device="meta")
    cu = torch.empty(2, dtype=torch.int32, device="meta")
    context = SimpleNamespace(group=object(), is_first_rank=False, is_last_rank=False)
    monkeypatch.setattr(cp.dist, "get_rank", lambda group: 0)
    if backward:
        kernel, wrapper = cp.pre_process_bwd_kernel_merged, cp.chunk_gated_delta_rule_bwd_dhu_pre_process
        inputs = dict(q=x, k=x, w=x, do=x, dv=x)
    else:
        kernel, wrapper = cp.pre_process_fwd_kernel_merged, cp.chunk_gated_delta_rule_fwd_h_pre_process
        inputs = dict(k=x, w=x, u=x)
    for bg, expected in [(None, expected_cp), (x, (4, 1))]:
        config = launch_args(monkeypatch, kernel, wrapper, **inputs, bg=bg, context=context, cu_seqlens=cu)
        assert (config["num_warps"], config["num_stages"]) == expected
    monkeypatch.setattr(chunk_bwd, "check_shared_mem", lambda *args: True)
    config = launch_args(monkeypatch, chunk_bwd.chunk_kda_bwd_kernel_dAv, chunk_bwd.chunk_kda_bwd_dAv, q=x, k=x, v=x, do=x)
    assert (config["num_warps"], config["num_stages"]) == expected_dav


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability()[0] < 10,
    reason="requires CUDA SM100+",
)
@pytest.mark.parametrize(("tokens", "heads"), [(4096, 16), (4097, 24)])
def test_sm100_packed_scans_preserve_results(monkeypatch, tokens, heads):
    from cula._vendor.fla.ops.kda.gate import kda_gate_chunk_cumsum
    from cula._vendor.fla.ops.utils import chunk_local_cumsum

    rng = torch.Generator(device="cuda").manual_seed(447)
    g = torch.randn(1, tokens, heads, 128, device="cuda", dtype=torch.bfloat16, generator=rng)
    dy = torch.randn(g.shape, device="cuda", dtype=torch.float32, generator=rng)
    a = torch.randn(heads, device="cuda", generator=rng)
    bias = torch.randn(heads * 128, device="cuda", generator=rng)
    cu = torch.tensor([0, 127, tokens], device="cuda", dtype=torch.int32)

    def scans():
        return (
            kda_gate_chunk_cumsum(g, a, 64, dt_bias=bias, cu_seqlens=cu, lower_bound=-5.0),
            chunk_local_cumsum(dy, 64, reverse=True, cu_seqlens=cu),
        )

    new = scans()
    from cula._vendor.fla.ops.kda.gate import kda_gate_chunk_cumsum_vector_kernel
    from cula._vendor.fla.ops.utils.cumsum import chunk_local_cumsum_vector_kernel

    for kernel in (kda_gate_chunk_cumsum_vector_kernel, chunk_local_cumsum_vector_kernel):

        def baseline_run(*args, run=kernel.run, **kwargs):
            kwargs.update(BS=16, num_warps=4)
            return run(*args, **kwargs)

        monkeypatch.setattr(kernel, "run", baseline_run)
    for actual, baseline in zip(new, scans(), strict=True):
        assert torch.equal(actual, baseline)


@pytest.mark.parametrize(
    ("heads", "sequences", "expected"),
    [
        (24, 2, (16, 4, 3)),
        (32, 2, (32, 8, 3)),
        (40, 2, (32, 8, 3)),
        (41, 2, (32, 4, 2)),
        (32, 4, (32, 4, 2)),
        (24, 5, (32, 4, 2)),
    ],
)
def test_sm100_delta_h_accounts_for_packed_sequences(monkeypatch, mock_sm, heads, sequences, expected):
    mock_sm((10, 0))
    x = torch.empty((1, 15361, heads, 128), device="meta")
    cu = torch.empty(sequences + 1, dtype=torch.int32, device="meta")
    indices = torch.empty(256, 2, dtype=torch.int32, device="meta")
    monkeypatch.setattr(common, "prepare_chunk_offsets", lambda *args: torch.empty_like(cu))
    config = launch_args(
        monkeypatch,
        common.chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64,
        common.chunk_gated_delta_rule_bwd_dhu,
        q=x,
        k=x,
        w=x,
        do=x,
        dv=x,
        cu_seqlens=cu,
        chunk_indices=indices,
    )
    assert (config["BV"], config["num_warps"], config["num_stages"]) == expected


@pytest.mark.parametrize(
    ("sm", "rows", "width", "forward", "backward"),
    [
        ((9, 0), 16383, 128, (8, 4), (8, 4)),
        ((9, 0), 65535, 96, (16, 1), (8, 4)),
        ((9, 0), 98304, 127, (8, 1), (8, 4)),
        ((9, 0), 262145, 128, (8, 4), (8, 4)),
        ((10, 0), 32767, 64, (16, 2), (8, 4)),
        ((10, 3), 32768, 96, (16, 2), (16, 4)),
        ((10, 0), 65537, 127, (16, 2), (8, 4)),
        ((10, 3), 65537, 256, (8, 4), (8, 4)),
        ((10, 0), 196608, 128, (16, 2), (8, 4)),
    ],
)
def test_l2norm_row_ranges(monkeypatch, mock_sm, sm, rows, width, forward, backward):
    from cula._vendor.fla.modules.l2norm import l2norm_bwd, l2norm_bwd_kernel, l2norm_fwd, l2norm_fwd_kernel

    mock_sm(sm)
    x = torch.empty(rows, width, device="meta")
    rstd = torch.empty(rows, device="meta")
    fw = launch_args(monkeypatch, l2norm_fwd_kernel, l2norm_fwd, x=x)
    bw = launch_args(monkeypatch, l2norm_bwd_kernel, l2norm_bwd, y=x, dy=x, rstd=rstd)
    assert (fw["BT"], fw["num_warps"]) == forward
    assert (bw["BT"], bw["num_warps"]) == backward
