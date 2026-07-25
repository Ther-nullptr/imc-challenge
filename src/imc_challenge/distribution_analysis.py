from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class DistributionSummary:
    num_values: int
    mean: float
    std: float
    absmax: float
    kurtosis: float
    zero_fraction: float
    tail_mass_3sigma: float
    q99_9_over_q50: float | None
    top_1pct_energy_share: float
    group_range_cv: float | None


def deterministic_sample(values: Tensor, max_values: int) -> Tensor:
    if max_values <= 0:
        raise ValueError("max_values must be positive")
    flattened = values.detach().reshape(-1)
    if flattened.numel() <= max_values:
        return flattened

    boundaries = (
        torch.arange(max_values, device=flattened.device, dtype=torch.float64) + 0.5
    )
    indices = torch.floor(boundaries * flattened.numel() / max_values).long()
    indices.clamp_(max=flattened.numel() - 1)
    return flattened.index_select(0, indices)


def _group_range_statistics(
    values: Tensor, group_axis: int | None
) -> tuple[float | None, bool]:
    if group_axis is None:
        return None, False
    if group_axis < -values.ndim or group_axis >= values.ndim:
        raise IndexError(
            f"group_axis={group_axis} is invalid for a rank-{values.ndim} tensor"
        )

    normalized_axis = group_axis % values.ndim
    grouped = values.movedim(normalized_axis, 0).reshape(
        values.shape[normalized_axis], -1
    )
    ranges = grouped.abs().amax(dim=1)
    mean_range = ranges.mean()
    if mean_range.item() == 0.0:
        return None, True
    range_std = (ranges - mean_range).square().mean().sqrt()
    return (range_std / mean_range).item(), False


def summarize_tensor(
    values: Tensor, group_axis: int | None = None
) -> dict[str, int | float | bool | None]:
    detached = values.detach()
    if detached.numel() == 0:
        raise ValueError("Cannot summarize an empty tensor")

    analysis_values = detached.to(dtype=torch.float64)
    if not torch.isfinite(analysis_values).all().item():
        raise ValueError("Distribution statistics require finite tensor values")

    flattened = analysis_values.reshape(-1)
    num_values = flattened.numel()
    mean = flattened.mean()
    centered = flattened - mean
    variance = centered.square().mean()
    std = variance.sqrt()

    if variance.item() == 0.0:
        kurtosis = 0.0
        tail_mass = 0.0
    else:
        kurtosis = (centered.pow(4).mean() / variance.square()).item()
        tail_mass = (centered.abs() > 3.0 * std).double().mean().item()

    absolute = flattened.abs()
    q50_abs = torch.quantile(absolute, 0.5).item()
    q99_9_abs = torch.quantile(absolute, 0.999).item()
    q50_is_zero = q50_abs == 0.0
    quantile_ratio = None if q50_is_zero else q99_9_abs / q50_abs

    energy = flattened.square()
    total_energy = energy.sum()
    energy_is_zero = total_energy.item() == 0.0
    if energy_is_zero:
        top_energy_share = 0.0
    else:
        top_count = max(1, math.ceil(0.01 * num_values))
        top_energy_share = (
            torch.topk(energy, k=top_count, sorted=False).values.sum() / total_energy
        ).item()

    group_range_cv, group_range_mean_zero = _group_range_statistics(
        analysis_values, group_axis
    )
    summary = DistributionSummary(
        num_values=num_values,
        mean=mean.item(),
        std=std.item(),
        absmax=absolute.max().item(),
        kurtosis=kurtosis,
        zero_fraction=(flattened == 0.0).double().mean().item(),
        tail_mass_3sigma=tail_mass,
        q99_9_over_q50=quantile_ratio,
        top_1pct_energy_share=top_energy_share,
        group_range_cv=group_range_cv,
    )
    return {
        **asdict(summary),
        "q50_abs": q50_abs,
        "q99_9_abs": q99_9_abs,
        "q50_is_zero": q50_is_zero,
        "energy_is_zero": energy_is_zero,
        "group_range_mean_zero": group_range_mean_zero,
    }
