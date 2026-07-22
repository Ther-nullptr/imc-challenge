from __future__ import annotations

import math

import torch


def hardware_excess(
    hardware_losses: torch.Tensor, clean_losses: torch.Tensor
) -> torch.Tensor:
    """Matched hardware-minus-clean loss without a clean-path gradient."""

    if hardware_losses.shape != clean_losses.shape:
        raise ValueError("hardware and clean losses must have the same shape")
    return hardware_losses - clean_losses.detach()


def empirical_cvar(losses: torch.Tensor, tau: float) -> torch.Tensor:
    """Mean of the worst empirical ``1 - tau`` loss tail."""

    if tau < 0.0 or tau >= 1.0:
        raise ValueError("tau must satisfy 0 <= tau < 1")
    flat = losses.reshape(-1)
    if flat.numel() == 0:
        raise ValueError("CVaR requires at least one loss value")
    tail_size = max(1, math.ceil((1.0 - tau) * flat.numel()))
    return torch.topk(flat, k=tail_size, largest=True, sorted=False).values.mean()
