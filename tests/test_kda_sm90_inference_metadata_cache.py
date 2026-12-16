import pytest
import torch

from cula.kda import flashkda_prefill as cula_kda_prefill

pytestmark = [
    pytest.mark.sm90_only,
    pytest.mark.kda_fast,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]

D = 128


@pytest.mark.parametrize("cu_before,cu_after", [([0, 128, 256], [0, 32, 256])])
def test_prefill_inference_cu_seqlens_cache_invalidation(cu_before, cu_after):
    torch.manual_seed(0)
    B, T, H = 1, 256, 2
    q = torch.rand(B, T, H, D, dtype=torch.bfloat16, device="cuda")
    k = torch.rand(B, T, H, D, dtype=torch.bfloat16, device="cuda")
    v = torch.rand(B, T, H, D, dtype=torch.bfloat16, device="cuda")
    g = torch.randn(B, T, H, D, dtype=torch.bfloat16, device="cuda")
    beta = torch.randn(B, T, H, dtype=torch.float32, device="cuda").sigmoid().to(torch.bfloat16)
    A_log = torch.randn(H, dtype=torch.float32, device="cuda")
    dt_bias = torch.randn(H * D, dtype=torch.float32, device="cuda")

    def call(cu):
        return cula_kda_prefill(
            q, k, v, g, beta,
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu,
            output_final_state=True,
            safe_gate=True,
            lower_bound=-5.0,
        )

    with torch.inference_mode():
        cu = torch.tensor(cu_before, dtype=torch.int32, device="cuda")
        assert torch.is_inference(cu)
        o_before, _ = call(cu)
        cu.copy_(torch.tensor(cu_after, dtype=torch.int32, device="cuda"))
        o_after, _ = call(cu)
        fresh = torch.tensor(cu_after, dtype=torch.int32, device="cuda")
        o_fresh, _ = call(fresh)

    assert not torch.equal(o_before, o_fresh)
    torch.testing.assert_close(o_after, o_fresh, atol=1e-3, rtol=1e-3)
