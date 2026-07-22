import torch

from imc_challenge.nonlinearity import (
    cubic_nonlinearity,
    inverse_cubic_nonlinearity,
    tensor_absmax,
)


def test_cubic_nonlinearity_preserves_zero_tensor():
    x = torch.zeros(2, 3)

    y = cubic_nonlinearity(x, alpha=0.35)

    assert torch.equal(y, x)
    assert torch.isfinite(y).all()


def test_cubic_nonlinearity_matches_reference_formula():
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    alpha = 0.25
    normalized = x / x.abs().max()
    expected = (alpha * normalized.pow(3) + (1.0 - alpha) * normalized) * x.abs().max()

    y = cubic_nonlinearity(x, alpha=alpha)

    assert torch.allclose(y, expected)


def test_inverse_cubic_nonlinearity_recovers_activation():
    x = torch.linspace(-3.0, 3.0, steps=41)
    alpha = 0.4

    precompensated = inverse_cubic_nonlinearity(x, alpha=alpha)
    recovered = cubic_nonlinearity(precompensated, alpha=alpha)

    assert torch.allclose(recovered, x, atol=1e-5, rtol=1e-5)


def test_channel_granularity_uses_independent_absmax():
    x = torch.tensor(
        [
            [
                [[1.0, 2.0], [3.0, 4.0]],
                [[10.0, 20.0], [30.0, 40.0]],
            ]
        ]
    )

    scale = tensor_absmax(x, granularity="channel", channel_axis=1)

    assert scale.shape == (1, 2, 1, 1)
    assert torch.allclose(scale.flatten(), torch.tensor([4.0, 40.0]))
