import pytest
import torch

from imc_challenge.robust_loss import empirical_cvar, hardware_excess


def test_empirical_cvar_averages_the_worst_tail():
    losses = torch.tensor([0.0, 1.0, 2.0, 9.0], requires_grad=True)

    value = empirical_cvar(losses, tau=0.5)
    value.backward()

    assert torch.allclose(value, torch.tensor(5.5))
    assert torch.equal(losses.grad, torch.tensor([0.0, 0.0, 0.5, 0.5]))


def test_empirical_cvar_uses_ceiling_for_noninteger_tail_size():
    losses = torch.tensor([0.0, 1.0, 2.0, 3.0, 10.0])

    value = empirical_cvar(losses, tau=0.7)

    assert torch.allclose(value, torch.tensor(6.5))


def test_hardware_excess_subtracts_detached_matched_clean_loss():
    hardware = torch.tensor([2.0, 4.0], requires_grad=True)
    clean = torch.tensor([1.5, 3.5], requires_grad=True)

    excess = hardware_excess(hardware, clean)
    excess.sum().backward()

    assert torch.equal(hardware.grad, torch.ones(2))
    assert clean.grad is None


@pytest.mark.parametrize("tau", [-0.1, 1.0, 1.1])
def test_empirical_cvar_rejects_invalid_tau(tau: float):
    with pytest.raises(ValueError, match="tau"):
        empirical_cvar(torch.ones(4), tau=tau)
