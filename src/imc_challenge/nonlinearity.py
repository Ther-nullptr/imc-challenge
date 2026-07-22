from __future__ import annotations

from typing import Literal

import torch

Granularity = Literal["tensor", "channel"]


def tensor_absmax(
    x: torch.Tensor,
    granularity: Granularity = "tensor",
    channel_axis: int = 1,
) -> torch.Tensor:
    """Return an absolute maximum scale with broadcasting dimensions preserved."""
    if granularity == "tensor":
        return x.detach().abs().amax()
    if granularity != "channel":
        raise ValueError(f"Unsupported granularity: {granularity}")
    if x.ndim == 0:
        return x.detach().abs()
    axis = channel_axis if channel_axis >= 0 else x.ndim + channel_axis
    if axis < 0 or axis >= x.ndim:
        raise ValueError(f"channel_axis={channel_axis} is invalid for shape {tuple(x.shape)}")
    reduce_dims = tuple(dim for dim in range(x.ndim) if dim != axis)
    return x.detach().abs().amax(dim=reduce_dims, keepdim=True)


def cubic_nonlinearity(
    x: torch.Tensor,
    alpha: float | torch.Tensor = 0.0,
    granularity: Granularity = "tensor",
    channel_axis: int = 1,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Apply the AIMC cubic input-response model from the challenge statement.

    The function implements y = scale * (alpha * z^3 + (1 - alpha) * z),
    where z = x / scale.  Per-channel scaling is supported because real
    mixed-signal front-ends are normally calibrated per column/group rather than
    by one global tensor maximum.
    """
    if not torch.is_tensor(x):
        raise TypeError("x must be a torch.Tensor")
    scale = tensor_absmax(x, granularity=granularity, channel_axis=channel_axis)
    safe_scale = scale.clamp_min(eps)
    a = torch.as_tensor(alpha, device=x.device, dtype=x.dtype)
    z = x / safe_scale
    return (a * z.pow(3) + (1.0 - a) * z) * safe_scale


def inverse_cubic_nonlinearity(
    y: torch.Tensor,
    alpha: float | torch.Tensor = 0.0,
    granularity: Granularity = "tensor",
    channel_axis: int = 1,
    iterations: int = 16,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Numerically invert the normalized cubic AIMC response.

    This gives a calibration/pre-emphasis primitive: send the returned tensor to
    the analog path and the cubic response recovers ``y`` up to Newton tolerance.
    """
    if not torch.is_tensor(y):
        raise TypeError("y must be a torch.Tensor")
    a = torch.as_tensor(alpha, device=y.device, dtype=y.dtype)
    if float(a.detach().abs().amax().cpu()) < eps:
        return y.clone()
    scale = tensor_absmax(y, granularity=granularity, channel_axis=channel_axis)
    safe_scale = scale.clamp_min(eps)
    target = (y / safe_scale).clamp(-1.0, 1.0)
    u = target.clone()
    for _ in range(iterations):
        f = a * u.pow(3) + (1.0 - a) * u - target
        df = 3.0 * a * u.pow(2) + (1.0 - a)
        u = (u - f / df.clamp_min(eps)).clamp(-1.0, 1.0)
    return u * safe_scale
