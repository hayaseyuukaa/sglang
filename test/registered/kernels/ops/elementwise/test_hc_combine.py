import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.elementwise.hc_combine import hc_combine, hc_combine_split
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

HC_COUNT = 4
HIDDEN_SIZE = 2560


def _reference_hc_combine(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    hc: int,
    hs: int,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Eager reference mirroring ``GatedResidual._combine_compute``;
    ``compute_dtype=torch.float64`` is the near-exact reference."""
    R = residual.to(compute_dtype).unflatten(-1, (hc, hs))
    gates = 2 * torch.sigmoid(
        F.linear(normed_residual.to(compute_dtype), inject_weight.to(compute_dtype))
        / hc
    )
    injection = block_output.to(compute_dtype).unsqueeze(-2) * gates.unsqueeze(-1)
    return (R + injection).flatten(-2)


def _make_inputs(
    num_tokens: int, dtype: torch.dtype, hc: int = HC_COUNT, hs: int = HIDDEN_SIZE
):
    torch.manual_seed(0)
    block_output = torch.randn(num_tokens, hs, dtype=dtype, device="cuda")
    residual = torch.randn(num_tokens, hc * hs, dtype=dtype, device="cuda")
    normed_residual = torch.randn(num_tokens, hc * hs, dtype=dtype, device="cuda")
    inject_weight = torch.randn(hc, hc * hs, dtype=dtype, device="cuda") * 0.02
    return block_output, residual, normed_residual, inject_weight


# Worst case over M in {1, 7, 128, 8192} against the fp64 reference on B300 (sm103):
# bf16 max rel err 7.8e-3 (1 ulp at a binade edge), fp16 below 1e-3 (1 ulp = 9.8e-4);
# the residual is fp32 reordering flipping the final rounding.
_TOLERANCES = {
    torch.bfloat16: dict(rtol=1e-2, atol=5e-3),
    torch.float16: dict(rtol=1e-3, atol=1e-3),
}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 7, 128, 8192])
def test_hc_combine_correctness(dtype, num_tokens):
    block_output, residual, normed_residual, inject_weight = _make_inputs(
        num_tokens, dtype
    )

    out = hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
    )
    expected = _reference_hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
        compute_dtype=torch.float64,
    ).to(dtype)

    torch.testing.assert_close(out, expected, **_TOLERANCES[dtype])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_hc_combine_out_param(dtype):
    block_output, residual, normed_residual, inject_weight = _make_inputs(64, dtype)
    out = torch.empty_like(residual)

    result = hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
        out=out,
    )
    expected = _reference_hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
        compute_dtype=torch.float64,
    ).to(dtype)

    assert result.data_ptr() == out.data_ptr()
    torch.testing.assert_close(result, expected, **_TOLERANCES[dtype])


def test_hc_combine_3d_input():
    dtype = torch.bfloat16
    block_output, residual, normed_residual, inject_weight = _make_inputs(32, dtype)
    block_output = block_output.reshape(4, 8, HIDDEN_SIZE)
    residual = residual.reshape(4, 8, HC_COUNT * HIDDEN_SIZE)
    normed_residual = normed_residual.reshape(4, 8, HC_COUNT * HIDDEN_SIZE)

    out = hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
    )
    expected = _reference_hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
        compute_dtype=torch.float64,
    ).to(dtype)

    assert out.shape == residual.shape
    torch.testing.assert_close(out, expected, **_TOLERANCES[dtype])


@pytest.mark.parametrize("hidden_size", [2048, 2560])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 4, 16, 32])
def test_hc_combine_split_correctness(hidden_size, dtype, num_tokens):
    block_output, residual, normed_residual, inject_weight = _make_inputs(
        num_tokens, dtype, hs=hidden_size
    )

    out_split = hc_combine_split(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        hidden_size,
    )
    out_stock = hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        hidden_size,
    )
    expected = _reference_hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        hidden_size,
        compute_dtype=torch.float64,
    ).to(dtype)

    assert torch.equal(out_split, out_stock)
    torch.testing.assert_close(out_split, expected, **_TOLERANCES[dtype])


def _reference_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, hc: int, hs: int
) -> torch.Tensor:
    x_f = x.float().unflatten(-1, (hc, hs))
    rrms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    w = (
        weight.float().unflatten(-1, (hc, hs))
        if weight.shape[0] == hc * hs
        else weight.float().view(1, 1, hs)
    )
    return (x_f * rrms * (1.0 + w)).flatten(-2).to(x.dtype)


def _can_run_hc_combine_decode() -> bool:
    if (
        not torch.cuda.is_available()
        or torch.version.hip is not None
        or torch.cuda.get_device_capability()[0] < 9
    ):
        return False
    from sglang.kernels.jit.utils.arch import is_arch_support_pdl

    return is_arch_support_pdl()


@pytest.mark.skipif(
    not _can_run_hc_combine_decode(),
    reason="hc_combine_decode requires NVIDIA Hopper (SM90) or newer with PDL",
)
@pytest.mark.parametrize("hidden_size", [2048, 2560])
@pytest.mark.parametrize("per_branch_norm", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 4, 8, 32])
def test_hc_combine_decode_and_norm_correctness(
    hidden_size, per_branch_norm, num_tokens
):
    from sglang.kernels.ops.elementwise.hc_combine_decode import (
        hc_combine_apply,
        hc_combine_apply_norm,
        hc_combine_gate,
    )

    dtype = torch.bfloat16
    eps = 1e-6
    block_output, residual, normed_residual, inject_weight = _make_inputs(
        num_tokens, dtype, hs=hidden_size
    )
    weight_dim = HC_COUNT * hidden_size if per_branch_norm else hidden_size
    norm_weight = torch.randn(weight_dim, dtype=dtype, device="cuda") * 0.05

    partials = hc_combine_gate(normed_residual, inject_weight)
    out_apply = hc_combine_apply(block_output, residual, partials)
    out_comb, out_norm = hc_combine_apply_norm(
        block_output, residual, partials, norm_weight, eps
    )

    out_stock = hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        hidden_size,
    )
    expected_norm = _reference_gemma_rmsnorm(
        out_comb, norm_weight, eps, HC_COUNT, hidden_size
    )

    assert torch.equal(out_apply, out_stock)
    assert torch.equal(out_comb, out_stock)
    torch.testing.assert_close(out_norm, expected_norm, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(
    not _can_run_hc_combine_decode(),
    reason="hc_combine_decode requires NVIDIA Hopper (SM90) or newer with PDL",
)
@pytest.mark.parametrize("hidden_size", [2048, 2560])
def test_hc_combine_decode_norm_cuda_graph(hidden_size):
    from sglang.kernels.ops.elementwise.hc_combine_decode import (
        hc_combine_apply_norm,
        hc_combine_gate,
    )

    dtype = torch.bfloat16
    eps = 1e-6
    num_tokens = 4
    block_output, residual, normed_residual, inject_weight = _make_inputs(
        num_tokens, dtype, hs=hidden_size
    )
    norm_weight = torch.randn(hidden_size, dtype=dtype, device="cuda") * 0.05

    # Warmup before capture
    p0 = hc_combine_gate(normed_residual, inject_weight)
    _ = hc_combine_apply_norm(block_output, residual, p0, norm_weight, eps)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        partials = hc_combine_gate(normed_residual, inject_weight)
        out_comb, out_norm = hc_combine_apply_norm(
            block_output, residual, partials, norm_weight, eps
        )

    block_output.copy_(torch.randn_like(block_output))
    residual.copy_(torch.randn_like(residual))
    normed_residual.copy_(torch.randn_like(normed_residual))
    graph.replay()
    torch.cuda.synchronize()

    expected_comb = hc_combine(
        block_output, residual, normed_residual, inject_weight, HC_COUNT, hidden_size
    )
    expected_norm = _reference_gemma_rmsnorm(
        expected_comb, norm_weight, eps, HC_COUNT, hidden_size
    )
    assert torch.equal(out_comb, expected_comb)
    torch.testing.assert_close(out_norm, expected_norm, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
