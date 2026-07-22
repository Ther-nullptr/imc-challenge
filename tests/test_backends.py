import torch

from imc_challenge.backends import AIMCConfig, AIMCBackend, DIMCConfig, DIMCBackend


def test_aimc_backend_applies_cubic_and_adc_quantization():
    x = torch.linspace(-1.0, 1.0, steps=17)
    backend = AIMCBackend(AIMCConfig(alpha=0.25, adc_bits=4, noise_std=0.0))

    y = backend.apply_input(x, layer_name="linear")

    assert y.shape == x.shape
    assert y.min() >= -1.0
    assert y.max() <= 1.0
    assert torch.unique(y).numel() <= 16


def test_aimc_backend_fixed_adc_uses_configured_clip():
    x = torch.tensor([-4.0, -1.0, 0.0, 1.0, 4.0])
    backend = AIMCBackend(AIMCConfig(alpha=0.0, adc_bits=3, adc_mode="fixed", adc_clip=1.0))

    y = backend.apply_input(x)

    assert y.max() == torch.tensor(1.0)
    assert torch.allclose(y.min(), torch.tensor(-4.0 / 3.0))


def test_aimc_inverse_compensation_reduces_cubic_error():
    x = torch.linspace(-1.0, 1.0, steps=101)
    distorted = AIMCBackend(AIMCConfig(alpha=0.45, adc_bits=None, compensate=False)).apply_input(x)
    compensated = AIMCBackend(AIMCConfig(alpha=0.45, adc_bits=None, compensate=True)).apply_input(x)

    distorted_mse = torch.mean((distorted - x).pow(2))
    compensated_mse = torch.mean((compensated - x).pow(2))

    assert compensated_mse < distorted_mse * 1e-4


def test_dimc_backend_bit_flip_is_deterministic_with_seed():
    x = torch.tensor([-1.0, -0.2, 0.2, 1.0])
    cfg = DIMCConfig(activation_bits=4, bit_flip_prob=0.5, seed=123)

    y1 = DIMCBackend(cfg).apply_input(x)
    y2 = DIMCBackend(cfg).apply_input(x)

    assert torch.equal(y1, y2)
    assert y1.shape == x.shape


def test_dimc_backend_without_bit_errors_matches_quantization_levels():
    x = torch.tensor([-1.0, -0.1, 0.1, 1.0])
    backend = DIMCBackend(DIMCConfig(activation_bits=3, bit_flip_prob=0.0, seed=1))

    y = backend.apply_input(x)

    assert y.min() >= -1.0
    assert y.max() <= 1.0
    assert torch.unique(y).numel() <= 8
