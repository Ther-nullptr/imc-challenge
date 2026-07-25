from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field

import torch
from torch import Tensor, nn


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


def group_absmax_cv(values: Tensor, group_axis: int) -> float | None:
    analysis_values = values.detach().to(dtype=torch.float64)
    if analysis_values.numel() == 0:
        raise ValueError("Cannot summarize an empty tensor")
    if not torch.isfinite(analysis_values).all().item():
        raise ValueError("Distribution statistics require finite tensor values")
    return _group_range_statistics(analysis_values, group_axis)[0]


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


@dataclass
class _ActivationState:
    module_type: str
    sample: Tensor = field(default_factory=lambda: torch.empty(0))
    num_values_seen: int = 0
    num_observations: int = 0
    channel_axis: int | None = None
    token_axis: int | None = None
    channel_cv_weighted_sum: float = 0.0
    channel_cv_weight: int = 0
    token_cv_weighted_sum: float = 0.0
    token_cv_weight: int = 0


class ActivationDistributionAccumulator:
    def __init__(self, max_values_per_layer: int = 65_536):
        if max_values_per_layer <= 0:
            raise ValueError("max_values_per_layer must be positive")
        self.max_values_per_layer = max_values_per_layer
        self._states: dict[str, _ActivationState] = {}

    def observe(
        self,
        layer_name: str,
        module_type: str,
        output: Tensor,
    ) -> None:
        if not isinstance(output, Tensor):
            return
        detached = output.detach()
        if detached.numel() == 0:
            return
        if not torch.isfinite(detached).all().item():
            raise ValueError(f"Non-finite activation observed at layer {layer_name}")

        state = self._states.setdefault(
            layer_name, _ActivationState(module_type=module_type)
        )
        if state.module_type != module_type:
            raise ValueError(f"Layer {layer_name} changed module type during profiling")

        sample = deterministic_sample(detached, self.max_values_per_layer).to(
            device="cpu", dtype=torch.float32
        )
        if state.sample.numel():
            sample = deterministic_sample(
                torch.cat((state.sample, sample)),
                self.max_values_per_layer,
            )
        state.sample = sample
        state.num_values_seen += detached.numel()
        state.num_observations += 1

        channel_axis, token_axis = _activation_group_axes(module_type, detached.ndim)
        state.channel_axis = channel_axis
        state.token_axis = token_axis
        weight = detached.numel()
        if channel_axis is not None:
            channel_cv = group_absmax_cv(detached, channel_axis)
            if channel_cv is not None:
                state.channel_cv_weighted_sum += channel_cv * weight
                state.channel_cv_weight += weight
        if token_axis is not None:
            token_cv = group_absmax_cv(detached, token_axis)
            if token_cv is not None:
                state.token_cv_weighted_sum += token_cv * weight
                state.token_cv_weight += weight

    def rows(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for layer_name, state in self._states.items():
            summary = summarize_tensor(state.sample)
            channel_cv = (
                state.channel_cv_weighted_sum / state.channel_cv_weight
                if state.channel_cv_weight
                else None
            )
            token_cv = (
                state.token_cv_weighted_sum / state.token_cv_weight
                if state.token_cv_weight
                else None
            )
            rows.append(
                {
                    "layer_name": layer_name,
                    "module_type": state.module_type,
                    "tensor_kind": "activation",
                    "num_values_seen": state.num_values_seen,
                    "num_observations": state.num_observations,
                    "sample_fraction": (state.sample.numel() / state.num_values_seen),
                    "channel_axis": state.channel_axis,
                    "token_axis": state.token_axis,
                    "channel_range_cv": channel_cv,
                    "token_range_cv": token_cv,
                    **summary,
                    "group_range_cv": channel_cv,
                }
            )
        return rows


def _activation_group_axes(
    module_type: str, tensor_rank: int
) -> tuple[int | None, int | None]:
    if module_type == "Conv2d" and tensor_rank >= 2:
        return 1, None
    if module_type == "Linear" and tensor_rank >= 3:
        return tensor_rank - 1, 1
    if module_type == "Linear" and tensor_rank == 2:
        return 1, None
    return None, None


def profile_weight_distributions(
    model: nn.Module,
    eligible_types: tuple[type[nn.Module], ...] = (nn.Linear, nn.Conv2d),
    max_values_per_layer: int = 262_144,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for layer_name, module in model.named_modules():
        if not isinstance(module, eligible_types):
            continue
        weight = getattr(module, "weight", None)
        if not isinstance(weight, Tensor):
            continue
        sample = deterministic_sample(weight, max_values_per_layer)
        summary = summarize_tensor(sample)
        channel_cv = group_absmax_cv(weight, 0)
        rows.append(
            {
                "layer_name": layer_name,
                "module_type": type(module).__name__,
                "tensor_kind": "weight",
                "tensor_shape": list(weight.shape),
                "num_values_seen": weight.numel(),
                "sample_fraction": sample.numel() / weight.numel(),
                "group_axis": 0,
                "group_semantics": "output_channel",
                **summary,
                "group_range_cv": channel_cv,
            }
        )
    return rows


@contextmanager
def activation_distribution_hooks(
    model: nn.Module,
    accumulator: ActivationDistributionAccumulator,
    eligible_types: tuple[type[nn.Module], ...] = (nn.Linear, nn.Conv2d),
) -> Iterator[ActivationDistributionAccumulator]:
    handles: list[torch.utils.hooks.RemovableHandle] = []
    try:
        for layer_name, module in model.named_modules():
            if not isinstance(module, eligible_types):
                continue

            def record_activation(
                current_module: nn.Module,
                _inputs: tuple[object, ...],
                output: Tensor,
                *,
                name: str = layer_name,
            ) -> None:
                accumulator.observe(
                    name,
                    type(current_module).__name__,
                    output,
                )

            handles.append(module.register_forward_hook(record_activation))
        yield accumulator
    finally:
        for handle in handles:
            handle.remove()
