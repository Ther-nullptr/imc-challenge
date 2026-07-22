import torch

from imc_challenge.quantization import adc_quantize


def test_fixed_adc_exposes_twos_complement_codebook_and_saturation():
    x = torch.tensor([-5.0, -2.0, -0.49, 0.49, 1.0, 2.0, 4.0])

    result = adc_quantize(x, bits=3, mode="fixed", step=1.0, ste=False)

    assert torch.equal(result.codes, torch.tensor([-4, -2, 0, 0, 1, 2, 3], dtype=torch.int32))
    assert torch.equal(result.value, result.codes.float())
    assert torch.equal(
        result.saturated,
        torch.tensor([True, False, False, False, False, False, True]),
    )
    assert result.qmin == -4
    assert result.qmax == 3


def test_power_of_two_gain_changes_effective_step_without_changing_bits():
    x = torch.tensor([0.24, 0.51, 1.4])

    base = adc_quantize(x, bits=4, mode="fixed", step=0.25, gain_shift=0, ste=False)
    fine = adc_quantize(x, bits=4, mode="fixed", step=0.25, gain_shift=1, ste=False)

    assert base.qmin == fine.qmin == -8
    assert base.qmax == fine.qmax == 7
    assert torch.allclose(fine.effective_step, torch.tensor(0.125))
    assert not torch.equal(base.codes, fine.codes)
    assert fine.saturated[-1]


def test_adc_quantize_uses_straight_through_gradient():
    x = torch.tensor([-1.2, -0.1, 0.4, 1.2], requires_grad=True)

    result = adc_quantize(x, bits=3, mode="fixed", step=0.25)
    result.value.sum().backward()

    assert torch.equal(x.grad, torch.ones_like(x))
