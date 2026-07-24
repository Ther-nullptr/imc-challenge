import pytest
import torch
from torch import nn

import imc_challenge.fast_ops as fast_ops
from imc_challenge.fast_ops import fused_fake_quant, fused_fake_quant_cubic
from imc_challenge.nonlinearity import cubic_nonlinearity
from imc_challenge.qat import QATConfig, QATWrapper
from imc_challenge.quantization import adc_quantize, fake_quantize


def test_fused_fake_quant_cpu_fallback_matches_reference():
    x = torch.linspace(-1.0, 1.0, steps=33)

    y = fused_fake_quant(x, bits=4)

    assert torch.allclose(y, fake_quantize(x, bits=4))


def test_fused_fixed_adc_cpu_fallback_matches_reference_and_ste():
    x = torch.linspace(-3.0, 3.0, steps=24).reshape(2, 3, 4).requires_grad_()
    step = torch.linspace(0.1, 0.4, steps=12).reshape(3, 4)

    actual = fast_ops.fused_fixed_adc_quantize(
        x,
        bits=4,
        step=step,
        gain_shift=1,
    )
    expected = adc_quantize(
        x,
        bits=4,
        mode="fixed",
        step=step,
        gain_shift=1,
    )

    assert torch.equal(actual.codes, expected.codes)
    assert torch.equal(actual.low_saturated, expected.low_saturated)
    assert torch.equal(actual.high_saturated, expected.high_saturated)
    assert torch.equal(actual.saturated, expected.saturated)
    assert torch.allclose(actual.value, expected.value)
    actual.value.sum().backward()
    assert torch.allclose(x.grad, torch.ones_like(x))


@pytest.mark.parametrize("rounding", ("nearest", "floor"))
def test_fused_fixed_adc_cuda_uses_triton_and_matches_reference_when_available(
    monkeypatch,
    rounding,
):
    if not torch.cuda.is_available() or not fast_ops.has_triton_fast_ops():
        return
    x = torch.linspace(-5.0, 5.0, steps=210, device="cuda")
    x = x.reshape(2, 5, 3, 7).requires_grad_()
    step = torch.linspace(0.05, 0.4, steps=21, device="cuda").reshape(3, 7)
    expected = adc_quantize(
        x,
        bits=6,
        mode="fixed",
        step=step,
        gain_shift=1,
        rounding=rounding,
    )

    def reject_fallback(*args, **kwargs):
        raise AssertionError("CUDA tensor used the PyTorch ADC fallback")

    monkeypatch.setattr(fast_ops, "adc_quantize", reject_fallback)
    actual = fast_ops.fused_fixed_adc_quantize(
        x,
        bits=6,
        step=step,
        gain_shift=1,
        rounding=rounding,
    )

    assert torch.equal(actual.codes, expected.codes)
    assert torch.equal(actual.low_saturated, expected.low_saturated)
    assert torch.equal(actual.high_saturated, expected.high_saturated)
    assert torch.equal(actual.saturated, expected.saturated)
    assert torch.allclose(actual.value, expected.value)
    actual.value.sum().backward()
    assert torch.allclose(x.grad, torch.ones_like(x))


def test_fused_fake_quant_cubic_cpu_fallback_matches_reference():
    x = torch.linspace(-2.0, 2.0, steps=33)
    alpha = 0.2

    y = fused_fake_quant_cubic(x, bits=4, alpha=alpha)
    expected = cubic_nonlinearity(fake_quantize(x, bits=4), alpha=alpha)

    assert torch.allclose(y, expected)


def test_fused_fake_quant_cubic_channel_matches_reference():
    x = torch.randn(2, 3, 4, 5)
    alpha = 0.2

    y = fused_fake_quant_cubic(
        x, bits=4, alpha=alpha, cubic_granularity="channel", channel_axis=1
    )
    expected = cubic_nonlinearity(
        fake_quantize(x, bits=4), alpha=alpha, granularity="channel", channel_axis=1
    )

    assert torch.allclose(y, expected, atol=1e-6, rtol=1e-6)


def test_qat_conv_fast_path_matches_reference_channel_nonlinearity():
    x = torch.randn(2, 3, 8, 8)
    conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
    cfg = QATConfig(
        input_bits=4, weight_bits=4, backend="aimc", alpha=0.35, fast_ops=False
    )
    slow = QATWrapper(conv, cfg, "conv")
    fast = QATWrapper(
        conv,
        QATConfig(
            input_bits=4, weight_bits=4, backend="aimc", alpha=0.35, fast_ops=True
        ),
        "conv",
    )

    assert torch.allclose(fast(x), slow(x), atol=1e-6, rtol=1e-6)


def test_perturb_twos_complement_codes_without_faults_preserves_signed_codes():
    q = torch.tensor([[-8, -3, 0, 7]], dtype=torch.int32)

    y = fast_ops.perturb_twos_complement_codes(q, bits=4)

    assert torch.equal(y, q)


def test_perturb_twos_complement_codes_is_deterministic_with_seeded_faults():
    q = torch.tensor([[-8, -3, 0, 7]], dtype=torch.int32)
    gen1 = torch.Generator().manual_seed(123)
    gen2 = torch.Generator().manual_seed(123)

    y1 = fast_ops.perturb_twos_complement_codes(
        q, bits=4, bit_flip_prob=0.5, generator=gen1
    )
    y2 = fast_ops.perturb_twos_complement_codes(
        q, bits=4, bit_flip_prob=0.5, generator=gen2
    )

    assert torch.equal(y1, y2)


def test_perturb_twos_complement_codes_cuda_seeded_faults_when_available():
    if not torch.cuda.is_available():
        return
    q = torch.tensor([[-8, -3, 0, 7]], device="cuda", dtype=torch.int32)
    gen1 = torch.Generator(device="cuda").manual_seed(123)
    gen2 = torch.Generator(device="cuda").manual_seed(123)

    y1 = fast_ops.perturb_twos_complement_codes(
        q,
        bits=4,
        bit_flip_prob=0.5,
        stuck_at_prob=0.25,
        generator=gen1,
    )
    y2 = fast_ops.perturb_twos_complement_codes(
        q,
        bits=4,
        bit_flip_prob=0.5,
        stuck_at_prob=0.25,
        generator=gen2,
    )

    assert torch.equal(y1, y2)
    assert y1.dtype == torch.int32
    assert y1.min() >= -8
    assert y1.max() <= 7


def test_fused_fake_quant_cubic_ste_gradient():
    x = torch.randn(16, requires_grad=True)

    y = fused_fake_quant_cubic(x, bits=4, alpha=0.25)
    y.sum().backward()

    assert torch.allclose(x.grad, torch.ones_like(x))


def test_fused_fake_quant_cubic_cuda_matches_reference_when_available():
    if not torch.cuda.is_available():
        return
    x = torch.linspace(-2.0, 2.0, steps=1024, device="cuda")
    alpha = 0.2

    y = fused_fake_quant_cubic(x, bits=4, alpha=alpha)
    expected = cubic_nonlinearity(fake_quantize(x, bits=4), alpha=alpha)

    assert torch.allclose(y.cpu(), expected.cpu(), atol=1e-5, rtol=1e-5)


def test_fused_fake_quant_cubic_cuda_channel_matches_reference_when_available():
    if not torch.cuda.is_available():
        return
    x = torch.randn(2, 3, 4, 5, device="cuda")
    alpha = 0.2

    y = fused_fake_quant_cubic(
        x, bits=4, alpha=alpha, cubic_granularity="channel", channel_axis=1
    )
    expected = cubic_nonlinearity(
        fake_quantize(x, bits=4), alpha=alpha, granularity="channel", channel_axis=1
    )

    assert torch.allclose(y.cpu(), expected.cpu(), atol=1e-5, rtol=1e-5)
