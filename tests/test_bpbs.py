import pytest
import torch
import torch.nn.functional as F
from torch import nn

import imc_challenge.bpbs as bpbs_module
from imc_challenge.bpbs import (
    bpbs_adc_quantize_counts,
    bpbs_integer_matmul_reference,
    bpbs_integer_matmul_vectorized,
    bpbs_read_noise_variance,
    bpbs_tile_conv2d,
    bpbs_tile_linear,
    twos_complement_coefficient_energy,
    twos_complement_bitplanes,
)
from imc_challenge.cim_simulator import CIMConfig
from imc_challenge.qat import QATConfig, QATWrapper
from imc_challenge.quantization import quantize_symmetric


def test_twos_complement_bitplanes_reconstruct_signed_codes():
    q = torch.arange(-4, 4, dtype=torch.int32)

    planes, coefficients = twos_complement_bitplanes(q, bits=3)
    reconstructed = (planes * coefficients).sum(dim=-1)

    assert planes.shape == (8, 3)
    assert torch.equal(coefficients, torch.tensor([1, 2, -4], dtype=torch.int32))
    assert torch.equal(reconstructed, q)


@pytest.mark.parametrize("bits,expected", [(2, 5), (4, 85), (8, 21_845)])
def test_twos_complement_coefficient_energy_has_closed_form(bits: int, expected: int):
    assert twos_complement_coefficient_energy(bits) == expected


def test_bpbs_read_noise_variance_scales_with_tiles_and_count_step():
    variance = bpbs_read_noise_variance(
        input_bits=2,
        weight_bits=3,
        adc_bits=3,
        full_scale_rows=7,
        num_tiles=4,
        read_noise_std_lsb=0.5,
    )

    assert variance == pytest.approx(4 * 0.5**2 * 5 * 21)


def test_bpbs_adc_uses_unsigned_count_codebook():
    counts = torch.tensor([0.0, 1.0, 2.0, 3.0])

    result = bpbs_adc_quantize_counts(
        counts,
        bits=2,
        full_scale_rows=3,
        ste=False,
    )

    assert result.qmin == 0
    assert result.qmax == 3
    assert torch.equal(result.codes, torch.tensor([0, 1, 2, 3], dtype=torch.int32))
    assert torch.equal(result.value, counts)
    assert not result.saturated.any()


def test_bpbs_adc_rounds_binary_counts_before_digital_weighting():
    counts = torch.tensor([0.0, 1.0, 2.0, 4.0, 5.0])

    result = bpbs_adc_quantize_counts(
        counts,
        bits=2,
        full_scale_rows=4,
        ste=False,
    )

    assert torch.equal(result.codes, torch.tensor([0, 1, 2, 3, 3], dtype=torch.int32))
    assert torch.allclose(
        result.value, torch.tensor([0.0, 4.0 / 3.0, 8.0 / 3.0, 4.0, 4.0])
    )
    assert torch.equal(
        result.saturated, torch.tensor([False, False, False, False, True])
    )


def test_bpbs_reference_matches_integer_matmul_when_adc_is_exact():
    qx = torch.tensor([[1, -2, 0], [-1, 1, 1]], dtype=torch.int32)
    qw = torch.tensor([[1, 0, -2], [-1, 1, 0]], dtype=torch.int32)

    actual = bpbs_integer_matmul_reference(
        qx,
        qw,
        input_bits=2,
        weight_bits=2,
        adc_bits=2,
        full_scale_rows=3,
    )

    assert torch.allclose(actual, F.linear(qx.float(), qw.float()))


def test_bpbs_adc_is_applied_to_each_binary_plane_before_reconstruction():
    qx = torch.tensor([[1, 0, 0, 0]], dtype=torch.int32)
    qw = torch.ones(1, 4, dtype=torch.int32)

    actual = bpbs_integer_matmul_reference(
        qx,
        qw,
        input_bits=2,
        weight_bits=2,
        adc_bits=2,
        full_scale_rows=4,
    )

    assert torch.allclose(actual, torch.tensor([[4.0 / 3.0]]))
    assert not torch.allclose(actual, F.linear(qx.float(), qw.float()))


@pytest.mark.parametrize("input_bits,weight_bits", [(2, 2), (3, 4), (8, 8)])
def test_bpbs_vectorized_matches_reference(input_bits: int, weight_bits: int):
    torch.manual_seed(7)
    x_qmin, x_qmax = -(1 << (input_bits - 1)), (1 << (input_bits - 1)) - 1
    w_qmin, w_qmax = -(1 << (weight_bits - 1)), (1 << (weight_bits - 1)) - 1
    qx = torch.randint(x_qmin, x_qmax + 1, (2, 3, 7), dtype=torch.int32)
    qw = torch.randint(w_qmin, w_qmax + 1, (5, 7), dtype=torch.int32)

    expected = bpbs_integer_matmul_reference(
        qx,
        qw,
        input_bits=input_bits,
        weight_bits=weight_bits,
        adc_bits=3,
        tile_rows=4,
        full_scale_rows=4,
    )
    actual = bpbs_integer_matmul_vectorized(
        qx,
        qw,
        input_bits=input_bits,
        weight_bits=weight_bits,
        adc_bits=3,
        tile_rows=4,
        full_scale_rows=4,
    )

    assert torch.allclose(actual, expected, atol=1e-2, rtol=1e-6)


def test_bpbs_vectorized_chunk_budget_preserves_result():
    torch.manual_seed(11)
    qx = torch.randint(-8, 8, (2, 9, 7), dtype=torch.int32)
    qw = torch.randint(-8, 8, (5, 7), dtype=torch.int32)

    unchunked = bpbs_integer_matmul_vectorized(
        qx,
        qw,
        input_bits=4,
        weight_bits=4,
        adc_bits=3,
        tile_rows=4,
        full_scale_rows=4,
        max_plane_elements=10_000_000,
    )
    chunked = bpbs_integer_matmul_vectorized(
        qx,
        qw,
        input_bits=4,
        weight_bits=4,
        adc_bits=3,
        tile_rows=4,
        full_scale_rows=4,
        max_plane_elements=160,
    )

    assert torch.equal(chunked, unchunked)


def test_bpbs_vectorized_uses_integer_fast_path_for_exact_adc_counts(monkeypatch):
    qx = torch.tensor([[1, -2, 3, 0, -1, 2, 1]], dtype=torch.int32)
    qw = torch.tensor(
        [[1, 0, -2, 3, 1, -1, 2], [-1, 2, 0, 1, -2, 3, 0]],
        dtype=torch.int32,
    )

    def fail_if_bitplanes_are_expanded(*args, **kwargs):
        raise AssertionError("exact count codebook should bypass bit-plane expansion")

    monkeypatch.setattr(
        bpbs_module, "twos_complement_bitplanes", fail_if_bitplanes_are_expanded
    )
    actual = bpbs_module.bpbs_integer_matmul_vectorized(
        qx,
        qw,
        input_bits=4,
        weight_bits=4,
        adc_bits=6,
        tile_rows=3,
        full_scale_rows=21,
    )

    assert torch.equal(actual, F.linear(qx.float(), qw.float()))


def test_bpbs_digital_shift_add_is_exact_across_implementations():
    torch.manual_seed(19)
    qx = torch.randint(-128, 128, (2, 16, 128), dtype=torch.int32)
    qw = torch.randint(-128, 128, (16, 128), dtype=torch.int32)
    kwargs = {
        "input_bits": 8,
        "weight_bits": 8,
        "adc_bits": 6,
        "tile_rows": 64,
        "full_scale_rows": 64,
    }

    reference = bpbs_integer_matmul_reference(qx, qw, **kwargs)
    vectorized = bpbs_integer_matmul_vectorized(qx, qw, **kwargs)

    assert torch.equal(vectorized, reference)


def test_bpbs_tile_linear_matches_dequantized_codes_without_adc():
    x = torch.tensor([[0.0, 0.5, -0.75]])
    weight = torch.tensor([[1.0, -0.5, 0.25]])
    bias = torch.tensor([0.125])
    cfg = CIMConfig(
        aimc_datapath="jia_bpbs",
        input_bits=4,
        weight_bits=4,
        adc_bits=None,
        tile_rows=2,
    )

    actual = bpbs_tile_linear(x, weight, bias, cfg)
    qx, sx = quantize_symmetric(x, bits=4)
    qw, sw = quantize_symmetric(weight, bits=4, per_channel_axis=0)
    expected = F.linear(qx.float() * sx, qw.float() * sw, bias)

    assert torch.allclose(actual, expected, atol=1e-6, rtol=0.0)


def test_bpbs_tile_linear_supports_per_row_activation_scale():
    x = torch.tensor([[[0.1, -0.1, 0.05], [100.0, 1.0, -2.0]]])
    weight = torch.tensor([[1.0, -0.5, 0.25]])
    cfg = CIMConfig(
        aimc_datapath="jia_bpbs",
        input_bits=8,
        weight_bits=8,
        adc_bits=None,
        tile_rows=3,
        linear_input_granularity="row",
    )

    actual = bpbs_tile_linear(x, weight, None, cfg)
    qx, sx = quantize_symmetric(x, bits=8, per_row=True)
    qw, sw = quantize_symmetric(weight, bits=8, per_channel_axis=0)
    expected = F.linear(qx.float() * sx, qw.float() * sw)

    assert torch.allclose(actual, expected, atol=1e-6, rtol=0.0)


def test_bpbs_tile_linear_uses_ste_surrogate_gradient():
    x = torch.tensor([[0.25, -0.5, 0.75]], requires_grad=True)
    weight = torch.tensor([[1.0, -0.5, 0.25]], requires_grad=True)
    cfg = CIMConfig(
        aimc_datapath="jia_bpbs",
        input_bits=4,
        weight_bits=4,
        adc_bits=2,
        tile_rows=3,
        bpbs_full_scale_rows=3,
    )

    bpbs_tile_linear(x, weight, None, cfg).sum().backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert weight.grad is not None and torch.isfinite(weight.grad).all()
    assert torch.count_nonzero(x.grad) > 0
    assert torch.count_nonzero(weight.grad) > 0


def test_bpbs_no_grad_evaluation_returns_hardware_without_surrogate(monkeypatch):
    x = torch.tensor([[0.25, -0.5, 0.75]])
    weight = torch.tensor([[1.0, -0.5, 0.25]])
    cfg = CIMConfig(
        aimc_datapath="jia_bpbs",
        input_bits=4,
        weight_bits=4,
        adc_bits=2,
        tile_rows=3,
        bpbs_full_scale_rows=3,
    )
    with torch.no_grad():
        expected = bpbs_tile_linear(x, weight, None, cfg)

    def fail_surrogate(*args, **kwargs):
        raise AssertionError("no-grad BPBS evaluation must skip the surrogate matmul")

    monkeypatch.setattr(bpbs_module.F, "linear", fail_surrogate)
    with torch.no_grad():
        actual = bpbs_tile_linear(x, weight, None, cfg)

    assert torch.equal(actual, expected)


def test_bpbs_tile_conv2d_matches_dequantized_grouped_conv_without_adc():
    torch.manual_seed(13)
    x = torch.randn(2, 4, 5, 6)
    weight = torch.randn(6, 2, 3, 2)
    bias = torch.randn(6)
    cfg = CIMConfig(
        aimc_datapath="jia_bpbs",
        input_bits=4,
        weight_bits=4,
        adc_bits=None,
        tile_rows=5,
    )
    kwargs = {"stride": (2, 1), "padding": (1, 1), "dilation": (1, 1), "groups": 2}

    actual = bpbs_tile_conv2d(x, weight, bias, cfg, **kwargs)
    qx, sx = quantize_symmetric(x, bits=4)
    qw, sw = quantize_symmetric(weight, bits=4, per_channel_axis=0)
    expected = F.conv2d(qx.float() * sx, qw.float() * sw, bias, **kwargs)

    assert torch.allclose(actual, expected, atol=2e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_bpbs_vectorized_cuda_matches_cpu_reference():
    torch.manual_seed(17)
    qx = torch.randint(-8, 8, (4, 11), dtype=torch.int32)
    qw = torch.randint(-8, 8, (7, 11), dtype=torch.int32)
    expected = bpbs_integer_matmul_reference(
        qx,
        qw,
        input_bits=4,
        weight_bits=4,
        adc_bits=3,
        tile_rows=6,
        full_scale_rows=6,
    )

    actual = bpbs_integer_matmul_vectorized(
        qx.cuda(),
        qw.cuda(),
        input_bits=4,
        weight_bits=4,
        adc_bits=3,
        tile_rows=6,
        full_scale_rows=6,
    ).cpu()

    assert torch.allclose(actual, expected, atol=1e-3, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_bpbs_exact_adc_integer_fast_path_runs_on_cuda():
    torch.manual_seed(23)
    qx = torch.randint(-128, 128, (32, 128), dtype=torch.int32, device="cuda")
    qw = torch.randint(-128, 128, (64, 128), dtype=torch.int32, device="cuda")

    actual = bpbs_integer_matmul_vectorized(
        qx,
        qw,
        input_bits=8,
        weight_bits=8,
        adc_bits=6,
        tile_rows=63,
        full_scale_rows=63,
    )
    expected = F.linear(qx.float(), qw.float())

    assert torch.equal(actual, expected)


def test_qat_wrapper_routes_jia_datapath_through_bpbs():
    layer = nn.Linear(4, 1, bias=True)
    with torch.no_grad():
        layer.weight.fill_(1.0)
        layer.bias.fill_(0.25)
    config = QATConfig(
        backend="aimc",
        aimc_datapath="jia_bpbs",
        input_bits=2,
        weight_bits=2,
        adc_bits=2,
        tile_rows=4,
        bpbs_full_scale_rows=4,
        fast_ops=False,
    )
    wrapper = QATWrapper(layer, config, "linear").eval()
    x = torch.tensor([[1.0, 0.0, 0.0, 0.0]])

    actual = wrapper(x)
    xq, sx = quantize_symmetric(x, bits=2)
    wq, sw = quantize_symmetric(layer.weight, bits=2, per_channel_axis=0)
    integer_bpbs = bpbs_integer_matmul_reference(
        xq,
        wq,
        input_bits=2,
        weight_bits=2,
        adc_bits=2,
        tile_rows=4,
        full_scale_rows=4,
    )
    expected = integer_bpbs * sx * sw.reshape(1, -1) + layer.bias

    assert torch.allclose(actual, expected, atol=1e-6, rtol=0.0)


def test_jia_datapath_rejects_generic_cubic_injection():
    cfg = CIMConfig(
        aimc_datapath="jia_bpbs",
        input_bits=4,
        weight_bits=4,
        adc_bits=3,
        alpha=0.1,
    )

    with pytest.raises(ValueError, match="Jia BPBS"):
        bpbs_tile_linear(torch.ones(1, 4), torch.ones(1, 4), None, cfg)
