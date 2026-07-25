from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
import json
import math
import time
from typing import Any

import torch

from .qat import QATConfig, QATWrapper


@dataclass(frozen=True)
class RangeScore:
    gain_shift: int
    projected_error: float
    local_mse: float
    local_nmse: float
    saturation_ratio: float
    hardware_cost: float
    objective: float
    feasible: bool = True
    constraint_violation: float = 0.0


@dataclass(frozen=True)
class GlobalReplayResult:
    selected_shifts: dict[str, int]
    history: tuple[dict[str, Any], ...]
    initial_loss: float
    final_loss: float
    evaluations: int
    sweeps: int = 1
    converged: bool = False
    initial_guard_loss: float | None = None
    final_guard_loss: float | None = None
    guard_evaluations: int = 0


def greedy_global_replay(
    baseline_shifts: Mapping[str, int],
    proposal_shifts: Mapping[str, int],
    *,
    apply_shift: Callable[[str, int], None],
    evaluate_loss: Callable[[], float],
    evaluate_guard_loss: Callable[[], float] | None = None,
    min_improvement: float = 0.0,
) -> GlobalReplayResult:
    if not baseline_shifts:
        raise ValueError("global replay requires at least one layer")
    if set(baseline_shifts) != set(proposal_shifts):
        raise ValueError("baseline and proposal layer keys must match")
    if min_improvement < 0.0:
        raise ValueError("global replay minimum improvement must be nonnegative")

    selected = {name: int(shift) for name, shift in baseline_shifts.items()}
    for name, shift in selected.items():
        apply_shift(name, shift)

    current_loss = float(evaluate_loss())
    if not math.isfinite(current_loss):
        raise ValueError("global replay loss must be finite")
    initial_loss = current_loss
    evaluations = 1
    current_guard_loss = (
        float(evaluate_guard_loss()) if evaluate_guard_loss is not None else None
    )
    if current_guard_loss is not None and not math.isfinite(current_guard_loss):
        raise ValueError("global replay guard loss must be finite")
    initial_guard_loss = current_guard_loss
    guard_evaluations = int(evaluate_guard_loss is not None)
    history = []

    for name, proposal in proposal_shifts.items():
        proposal = int(proposal)
        previous = selected[name]
        loss_before = current_loss
        guard_loss_before = current_guard_loss
        trial_evaluated = proposal != previous
        accepted = False
        search_improved = False
        guard_evaluated = False
        guard_accepted = evaluate_guard_loss is None
        trial_loss = current_loss
        trial_guard_loss = current_guard_loss
        if trial_evaluated:
            apply_shift(name, proposal)
            try:
                trial_loss = float(evaluate_loss())
                evaluations += 1
                if not math.isfinite(trial_loss):
                    raise ValueError("global replay loss must be finite")
                search_improved = trial_loss < current_loss - min_improvement
                if search_improved and evaluate_guard_loss is not None:
                    trial_guard_loss = float(evaluate_guard_loss())
                    guard_evaluations += 1
                    guard_evaluated = True
                    if not math.isfinite(trial_guard_loss):
                        raise ValueError("global replay guard loss must be finite")
                    if current_guard_loss is None:
                        raise RuntimeError("global replay guard state is unavailable")
                    guard_accepted = (
                        trial_guard_loss < current_guard_loss - min_improvement
                    )
            except Exception:
                apply_shift(name, previous)
                raise
            accepted = search_improved and guard_accepted
            if accepted:
                selected[name] = proposal
                current_loss = trial_loss
                current_guard_loss = trial_guard_loss
            else:
                apply_shift(name, previous)
        history.append(
            {
                "layer_name": name,
                "baseline_shift": int(baseline_shifts[name]),
                "previous_shift": previous,
                "proposal_shift": proposal,
                "selected_shift": selected[name],
                "trial_evaluated": trial_evaluated,
                "search_improved": search_improved,
                "guard_evaluated": guard_evaluated,
                "guard_accepted": guard_accepted,
                "accepted": accepted,
                "loss_before": loss_before,
                "trial_loss": trial_loss,
                "loss_after": current_loss,
                "guard_loss_before": guard_loss_before,
                "guard_trial_loss": trial_guard_loss,
                "guard_loss_after": current_guard_loss,
            }
        )

    return GlobalReplayResult(
        selected_shifts=selected,
        history=tuple(history),
        initial_loss=initial_loss,
        final_loss=current_loss,
        evaluations=evaluations,
        initial_guard_loss=initial_guard_loss,
        final_guard_loss=current_guard_loss,
        guard_evaluations=guard_evaluations,
    )


def coordinate_global_replay(
    baseline_shifts: Mapping[str, int],
    candidate_shifts: Mapping[str, Iterable[int]],
    *,
    apply_shift: Callable[[str, int], None],
    evaluate_loss: Callable[[], float],
    evaluate_guard_loss: Callable[[], float] | None = None,
    min_improvement: float = 0.0,
    max_sweeps: int = 1,
) -> GlobalReplayResult:
    """Run candidate-complete coordinate descent on a deterministic full graph."""
    if not baseline_shifts:
        raise ValueError("coordinate global replay requires at least one layer")
    if set(baseline_shifts) != set(candidate_shifts):
        raise ValueError("baseline and candidate layer keys must match")
    if min_improvement < 0.0:
        raise ValueError("global replay minimum improvement must be nonnegative")
    if not isinstance(max_sweeps, int) or max_sweeps <= 0:
        raise ValueError("max_sweeps must be a positive integer")

    candidates_by_layer: dict[str, tuple[int, ...]] = {}
    for name, values in candidate_shifts.items():
        candidates = tuple(values)
        if not candidates or any(not isinstance(value, int) for value in candidates):
            raise ValueError("candidate shifts must be nonempty integer sequences")
        if len(set(candidates)) != len(candidates):
            raise ValueError("candidate shifts must be unique within each layer")
        if int(baseline_shifts[name]) not in candidates:
            raise ValueError("each layer's baseline shift must be a candidate")
        candidates_by_layer[name] = candidates

    selected = {name: int(shift) for name, shift in baseline_shifts.items()}
    for name, shift in selected.items():
        apply_shift(name, shift)

    current_loss = float(evaluate_loss())
    if not math.isfinite(current_loss):
        raise ValueError("global replay loss must be finite")
    initial_loss = current_loss
    evaluations = 1
    current_guard_loss = (
        float(evaluate_guard_loss()) if evaluate_guard_loss is not None else None
    )
    if current_guard_loss is not None and not math.isfinite(current_guard_loss):
        raise ValueError("global replay guard loss must be finite")
    initial_guard_loss = current_guard_loss
    guard_evaluations = int(evaluate_guard_loss is not None)
    history: list[dict[str, Any]] = []
    converged = False
    sweeps = 0

    for sweep in range(max_sweeps):
        sweeps += 1
        accepted_in_sweep = 0
        for name, candidates in candidates_by_layer.items():
            previous = selected[name]
            loss_before = current_loss
            guard_loss_before = current_guard_loss
            best_shift = previous
            best_loss = current_loss
            candidate_losses: list[tuple[int, float]] = []

            for candidate in candidates:
                if candidate == previous:
                    trial_loss = current_loss
                else:
                    apply_shift(name, candidate)
                    try:
                        trial_loss = float(evaluate_loss())
                        evaluations += 1
                        if not math.isfinite(trial_loss):
                            raise ValueError("global replay loss must be finite")
                    finally:
                        apply_shift(name, previous)
                candidate_losses.append((candidate, trial_loss))
                if trial_loss < best_loss:
                    best_shift = candidate
                    best_loss = trial_loss

            search_improved = (
                best_shift != previous and best_loss < current_loss - min_improvement
            )
            guard_evaluated = False
            guard_accepted = evaluate_guard_loss is None
            trial_guard_loss = current_guard_loss
            if search_improved and evaluate_guard_loss is not None:
                apply_shift(name, best_shift)
                try:
                    trial_guard_loss = float(evaluate_guard_loss())
                    guard_evaluations += 1
                    guard_evaluated = True
                    if not math.isfinite(trial_guard_loss):
                        raise ValueError("global replay guard loss must be finite")
                    if current_guard_loss is None:
                        raise RuntimeError("global replay guard state is unavailable")
                    guard_accepted = (
                        trial_guard_loss < current_guard_loss - min_improvement
                    )
                finally:
                    apply_shift(name, previous)
            accepted = search_improved and guard_accepted
            if accepted:
                apply_shift(name, best_shift)
                selected[name] = best_shift
                current_loss = best_loss
                current_guard_loss = trial_guard_loss
                accepted_in_sweep += 1

            history.append(
                {
                    "sweep": sweep,
                    "layer_name": name,
                    "baseline_shift": int(baseline_shifts[name]),
                    "previous_shift": previous,
                    "proposal_shift": best_shift,
                    "selected_shift": selected[name],
                    "trial_evaluated": len(candidates) > 1,
                    "candidate_count": len(candidates),
                    "candidate_losses": tuple(candidate_losses),
                    "search_improved": search_improved,
                    "guard_evaluated": guard_evaluated,
                    "guard_accepted": guard_accepted,
                    "accepted": accepted,
                    "loss_before": loss_before,
                    "trial_loss": best_loss,
                    "loss_after": current_loss,
                    "guard_loss_before": guard_loss_before,
                    "guard_trial_loss": trial_guard_loss,
                    "guard_loss_after": current_guard_loss,
                }
            )

        if accepted_in_sweep == 0:
            converged = True
            break

    return GlobalReplayResult(
        selected_shifts=selected,
        history=tuple(history),
        initial_loss=initial_loss,
        final_loss=current_loss,
        evaluations=evaluations,
        sweeps=sweeps,
        converged=converged,
        initial_guard_loss=initial_guard_loss,
        final_guard_loss=current_guard_loss,
        guard_evaluations=guard_evaluations,
    )


def _range_score_key(
    score: RangeScore,
) -> tuple[bool, float, float, float, int, int]:
    return (
        not score.feasible,
        score.constraint_violation,
        score.objective,
        score.local_mse,
        abs(score.gain_shift),
        score.gain_shift,
    )


def _candidate_span(values: list[float]) -> list[float]:
    lower = min(values)
    span = max(values) - lower
    tolerance = max(1e-24, max(abs(value) for value in values) * 1e-12)
    if span <= tolerance:
        return [0.0] * len(values)
    return [(value - lower) / span for value in values]


def _apply_range_objective(
    scores: list[RangeScore],
    *,
    projected_weight: float,
    saturation_weight: float,
    reconstruction_weight: float,
    cost_weight: float,
    score_normalization: str,
    selection_mode: str,
    local_nmse_budget: float | None,
    saturation_budget: float | None,
) -> list[RangeScore]:
    if selection_mode == "feasible_projected":
        if local_nmse_budget is None or local_nmse_budget <= 0.0:
            raise ValueError("local NMSE budget must be positive")
        if saturation_budget is None or saturation_budget <= 0.0:
            raise ValueError("saturation budget must be positive")
        constrained = []
        for score in scores:
            violation = max(
                max(score.local_nmse / local_nmse_budget - 1.0, 0.0),
                max(score.saturation_ratio / saturation_budget - 1.0, 0.0),
            )
            constrained.append(
                replace(
                    score,
                    objective=score.projected_error,
                    feasible=violation == 0.0,
                    constraint_violation=violation,
                )
            )
        return constrained
    if selection_mode != "weighted":
        raise ValueError(f"unsupported range selection mode: {selection_mode}")
    weights = (
        projected_weight,
        saturation_weight,
        reconstruction_weight,
        cost_weight,
    )
    if any(weight < 0.0 for weight in weights):
        raise ValueError("range score weights must be nonnegative")
    if score_normalization == "none":
        projected = [score.projected_error for score in scores]
        reconstruction = [score.local_nmse for score in scores]
        saturation = [score.saturation_ratio for score in scores]
        cost = [score.hardware_cost for score in scores]
    elif score_normalization == "candidate_span":
        projected = _candidate_span([score.projected_error for score in scores])
        reconstruction = _candidate_span([score.local_nmse for score in scores])
        saturation = _candidate_span([score.saturation_ratio for score in scores])
        cost = _candidate_span([score.hardware_cost for score in scores])
    else:
        raise ValueError(
            f"unsupported range score normalization: {score_normalization}"
        )
    return [
        replace(
            score,
            objective=(
                projected_weight * projected[index]
                + reconstruction_weight * reconstruction[index]
                + saturation_weight * saturation[index]
                + cost_weight * cost[index]
            ),
            feasible=True,
            constraint_violation=0.0,
        )
        for index, score in enumerate(scores)
    ]


def choose_gain_shift(
    clean: torch.Tensor,
    candidates: Mapping[int, torch.Tensor],
    grad: torch.Tensor,
    saturation: Mapping[int, float],
    saturation_weight: float = 1.0,
    reconstruction_weight: float = 0.0,
    hardware_cost: Mapping[int, float] | None = None,
    cost_weight: float = 0.0,
    *,
    projected_weight: float = 1.0,
    score_normalization: str = "none",
    selection_mode: str = "weighted",
    local_nmse_budget: float | None = None,
    saturation_budget: float | None = None,
) -> RangeScore:
    """Select a discrete ADC gain using downstream projected error."""

    if clean.shape != grad.shape:
        raise ValueError("clean output and downstream gradient must have equal shapes")
    if not candidates:
        raise ValueError("at least one gain-shift candidate is required")
    if set(candidates) != set(saturation):
        raise ValueError("candidate and saturation keys must match")
    if hardware_cost is not None and set(candidates) != set(hardware_cost):
        raise ValueError("candidate and hardware-cost keys must match")

    sample_count = clean.shape[0] if clean.ndim else 1
    clean_flat = clean.detach().to(torch.float64).reshape(sample_count, -1)
    grad_flat = grad.detach().to(torch.float64).reshape(sample_count, -1)
    clean_power = float(clean_flat.square().mean().clamp_min(1e-24).item())
    scores = []
    for gain_shift, candidate in candidates.items():
        if candidate.shape != clean.shape:
            raise ValueError("every candidate must match the clean output shape")
        error = candidate.detach().to(torch.float64).reshape(sample_count, -1)
        error = error - clean_flat
        projected_error = float((error * grad_flat).square().sum(dim=1).mean().item())
        local_mse = float(error.square().mean().item())
        local_nmse = local_mse / clean_power
        saturation_ratio = float(saturation[gain_shift])
        cost = float((hardware_cost or {}).get(gain_shift, 0.0))
        scores.append(
            RangeScore(
                gain_shift=int(gain_shift),
                projected_error=projected_error,
                local_mse=local_mse,
                local_nmse=local_nmse,
                saturation_ratio=saturation_ratio,
                hardware_cost=cost,
                objective=0.0,
            )
        )
    scores = _apply_range_objective(
        scores,
        projected_weight=projected_weight,
        saturation_weight=saturation_weight,
        reconstruction_weight=reconstruction_weight,
        cost_weight=cost_weight,
        score_normalization=score_normalization,
        selection_mode=selection_mode,
        local_nmse_budget=local_nmse_budget,
        saturation_budget=saturation_budget,
    )
    return min(scores, key=_range_score_key)


@dataclass
class _StreamingRangeStats:
    projected_error_sum: float = 0.0
    num_examples: int = 0
    local_squared_error_sum: float = 0.0
    clean_squared_sum: float = 0.0
    num_output_values: int = 0
    num_saturated: int = 0
    num_adc_values: int = 0

    def update(
        self,
        clean: torch.Tensor,
        candidate: torch.Tensor,
        grad: torch.Tensor,
        *,
        num_saturated: int,
        num_adc_values: int,
    ) -> None:
        if clean.shape != candidate.shape or clean.shape != grad.shape:
            raise ValueError("clean, candidate and gradient shapes must match")
        examples = clean.shape[0] if clean.ndim else 1
        error = candidate.detach().to(torch.float64) - clean.detach().to(torch.float64)
        gradient = grad.detach().to(torch.float64)
        diagonal_fisher_error = (
            (error * gradient).square().reshape(examples, -1).sum(dim=1)
        )
        self.projected_error_sum += float(diagonal_fisher_error.sum().item())
        self.num_examples += int(examples)
        self.local_squared_error_sum += float(error.square().sum().item())
        self.clean_squared_sum += float(
            clean.detach().to(torch.float64).square().sum().item()
        )
        self.num_output_values += int(error.numel())
        self.num_saturated += int(num_saturated)
        self.num_adc_values += int(num_adc_values)

    def score(
        self,
        gain_shift: int,
        *,
        hardware_cost: float,
    ) -> RangeScore:
        if (
            not self.num_examples
            or not self.num_output_values
            or not self.num_adc_values
        ):
            raise ValueError("range candidate did not observe any values")
        projected_error = self.projected_error_sum / self.num_examples
        local_mse = self.local_squared_error_sum / self.num_output_values
        clean_power = max(self.clean_squared_sum / self.num_output_values, 1e-24)
        local_nmse = local_mse / clean_power
        saturation_ratio = self.num_saturated / self.num_adc_values
        return RangeScore(
            gain_shift=gain_shift,
            projected_error=projected_error,
            local_mse=local_mse,
            local_nmse=local_nmse,
            saturation_ratio=saturation_ratio,
            hardware_cost=hardware_cost,
            objective=0.0,
        )


def calibrate_model_gain_shifts(
    model: torch.nn.Module,
    batches: Iterable[Any],
    *,
    loss_closure: Callable[[torch.nn.Module, Any], torch.Tensor],
    global_loss_closure: Callable[[torch.nn.Module, Any], torch.Tensor] | None = None,
    clean_config: QATConfig,
    hardware_config: QATConfig,
    gain_shifts: Iterable[int],
    projected_weight: float = 1.0,
    saturation_weight: float = 1.0,
    reconstruction_weight: float = 0.0,
    hardware_cost: Mapping[int, float] | None = None,
    cost_weight: float = 0.0,
    observer_max_samples: int = 4096,
    score_normalization: str = "none",
    selection_mode: str = "weighted",
    local_nmse_budget: float | None = None,
    saturation_budget: float | None = None,
    global_min_improvement: float = 0.0,
    global_search: str = "single_proposal",
    global_baseline: str = "local_nmse",
    global_guard_batches: int = 0,
    global_max_sweeps: int = 1,
) -> list[dict[str, int | float | str | bool]]:
    """Calibrate per-layer power-of-two ADC gain with streaming local replay.

    One clean-quantized model forward supplies each wrapped operator's input,
    output and downstream gradient. Candidate hardware outputs are replayed
    locally from that clean input. The score uses a diagonal-Fisher surrogate,
    so opposite element errors cannot cancel. Upstream candidate error cannot
    leak into a layer's score, and only scalar statistics persist across batches.
    """

    if hardware_config.backend != "aimc":
        raise ValueError("range calibration requires an AIMC hardware config")
    if hardware_config.aimc_datapath != "generic_tile":
        raise ValueError("gain-shift calibration supports only generic AIMC tiles")
    if hardware_config.adc_bits is None or hardware_config.adc_mode != "fixed":
        raise ValueError("range calibration requires a fixed low-bit ADC")
    if (
        hardware_config.adc_clip is None
        and hardware_config.adc_step is None
        and hardware_config.adc_hardware_k is None
    ):
        raise ValueError("fixed ADC calibration requires clip, step, or hardware k")
    if clean_config.backend != "fake" or clean_config.adc_bits is not None:
        raise ValueError("clean calibration config must be ADC-free fake quantization")
    if observer_max_samples <= 0:
        raise ValueError("observer_max_samples must be positive")
    if selection_mode == "global_replay" and any(
        (
            hardware_config.noise_std,
            hardware_config.weight_programming_noise_std,
            hardware_config.bit_flip_prob,
            hardware_config.stuck_at_prob,
            hardware_config.adc_gain_mismatch_std,
            hardware_config.adc_offset_mismatch_std_lsb,
            hardware_config.adc_inl_std_lsb,
            hardware_config.adc_read_noise_std_lsb,
        )
    ):
        raise ValueError("global replay requires a deterministic hardware config")
    if selection_mode == "global_replay":
        if global_search not in {"single_proposal", "coordinate"}:
            raise ValueError(f"unsupported global replay search: {global_search}")
        if global_baseline not in {"local_nmse", "checkpoint"}:
            raise ValueError(f"unsupported global replay baseline: {global_baseline}")
        if global_guard_batches < 0:
            raise ValueError("global replay guard batches must be nonnegative")
        if global_max_sweeps <= 0:
            raise ValueError("global replay max sweeps must be positive")

    candidate_shifts = tuple(gain_shifts)
    if not candidate_shifts or any(
        not isinstance(shift, int) for shift in candidate_shifts
    ):
        raise ValueError("gain shifts must be a nonempty sequence of integers")
    if len(set(candidate_shifts)) != len(candidate_shifts):
        raise ValueError("gain shifts must be unique")
    candidate_costs = hardware_cost or {shift: 0.0 for shift in candidate_shifts}
    if set(candidate_costs) != set(candidate_shifts):
        raise ValueError("hardware-cost and gain-shift keys must match")
    calibration_batches = list(batches)
    if not calibration_batches:
        raise ValueError("range calibration requires at least one batch")
    if selection_mode == "global_replay" and global_guard_batches >= len(
        calibration_batches
    ):
        raise ValueError(
            "global replay guard batches must leave at least one search batch"
        )

    wrappers = [module for module in model.modules() if isinstance(module, QATWrapper)]
    if not wrappers:
        raise ValueError("model has no QAT-wrapped operators to calibrate")
    original_configs = {wrapper: wrapper.config for wrapper in wrappers}
    original_shifts = {wrapper: wrapper.get_adc_gain_shift() for wrapper in wrappers}
    training_states = {module: module.training for module in model.modules()}
    captures: dict[QATWrapper, list[tuple[torch.Tensor, torch.Tensor]]] = {
        wrapper: [] for wrapper in wrappers
    }
    capture_enabled = False

    def capture_hook(
        wrapper: QATWrapper,
        args: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        if not capture_enabled:
            return
        if not args or not torch.is_tensor(args[0]) or not torch.is_tensor(output):
            raise TypeError("range calibration expects tensor inputs and outputs")
        captures[wrapper].append((args[0].detach(), output))

    handles = [wrapper.register_forward_hook(capture_hook) for wrapper in wrappers]
    statistics = {
        wrapper: {shift: _StreamingRangeStats() for shift in candidate_shifts}
        for wrapper in wrappers
    }
    completed = False
    try:
        model.eval()
        for batch in calibration_batches:
            for wrapper in wrappers:
                wrapper.config = clean_config
            for values in captures.values():
                values.clear()

            capture_enabled = True
            with torch.enable_grad():
                loss = loss_closure(model, batch)
            capture_enabled = False
            if not torch.is_tensor(loss) or loss.ndim != 0 or not loss.requires_grad:
                raise ValueError("loss_closure must return a differentiable scalar")

            captured_outputs = [
                output
                for wrapper in wrappers
                for _, output in captures[wrapper]
                if output.requires_grad
            ]
            if not captured_outputs:
                raise ValueError(
                    "clean forward produced no differentiable wrapped output"
                )
            gradients = torch.autograd.grad(
                loss,
                captured_outputs,
                allow_unused=True,
            )
            gradient_iter = iter(gradients)
            for wrapper in wrappers:
                for clean_input, clean_output in captures[wrapper]:
                    if not clean_output.requires_grad:
                        continue
                    grad = next(gradient_iter)
                    if grad is None:
                        continue
                    previous_observer = wrapper._adc_observer
                    try:
                        wrapper.config = hardware_config
                        for shift in candidate_shifts:
                            wrapper.set_adc_gain_shift(shift)
                            wrapper.reset_hardware_random_state()
                            wrapper.enable_adc_observer(
                                max_samples=observer_max_samples
                            )
                            with torch.no_grad():
                                candidate_output = wrapper(clean_input)
                            summary = wrapper.adc_summary()
                            if summary is None:
                                raise RuntimeError(
                                    "ADC observer did not record calibration"
                                )
                            statistics[wrapper][shift].update(
                                clean_output,
                                candidate_output,
                                grad,
                                num_saturated=int(summary["num_saturated"]),
                                num_adc_values=int(summary["num_values"]),
                            )
                    finally:
                        wrapper._adc_observer = previous_observer
                        wrapper.config = clean_config

        scores_by_wrapper: dict[QATWrapper, list[RangeScore]] = {}
        selected_shifts: dict[str, int] = {}
        baseline_shifts: dict[str, int] = {}
        proposal_shifts: dict[str, int] = {}
        for wrapper in wrappers:
            raw_scores = [
                statistics[wrapper][shift].score(
                    shift,
                    hardware_cost=float(candidate_costs[shift]),
                )
                for shift in candidate_shifts
            ]
            applied_selection_mode = (
                "weighted" if selection_mode == "global_replay" else selection_mode
            )
            scores = _apply_range_objective(
                raw_scores,
                projected_weight=projected_weight,
                saturation_weight=saturation_weight,
                reconstruction_weight=reconstruction_weight,
                cost_weight=cost_weight,
                score_normalization=score_normalization,
                selection_mode=applied_selection_mode,
                local_nmse_budget=local_nmse_budget,
                saturation_budget=saturation_budget,
            )
            scores_by_wrapper[wrapper] = scores
            if selection_mode == "global_replay":
                baseline_scores = _apply_range_objective(
                    raw_scores,
                    projected_weight=0.0,
                    saturation_weight=0.0,
                    reconstruction_weight=1.0,
                    cost_weight=0.0,
                    score_normalization="none",
                    selection_mode="weighted",
                    local_nmse_budget=None,
                    saturation_budget=None,
                )
                if global_baseline == "checkpoint":
                    checkpoint_shift = original_shifts[wrapper]
                    if checkpoint_shift not in candidate_shifts:
                        raise ValueError(
                            "checkpoint gain shift must be present in the hardware candidate set"
                        )
                    baseline_shifts[wrapper.layer_name] = checkpoint_shift
                else:
                    baseline_shifts[wrapper.layer_name] = min(
                        baseline_scores, key=_range_score_key
                    ).gain_shift
                proposal_shifts[wrapper.layer_name] = min(
                    scores, key=_range_score_key
                ).gain_shift
            else:
                selected = min(scores, key=_range_score_key)
                selected_shifts[wrapper.layer_name] = selected.gain_shift
                wrapper.set_adc_gain_shift(selected.gain_shift)

        global_result: GlobalReplayResult | None = None
        global_history: dict[str, dict[str, Any]] = {}
        global_any_acceptance: dict[str, bool] = {}
        global_layer_history: dict[str, list[dict[str, Any]]] = {}
        global_replay_seconds = 0.0
        if selection_mode == "global_replay":
            wrappers_by_name = {wrapper.layer_name: wrapper for wrapper in wrappers}
            if len(wrappers_by_name) != len(wrappers):
                raise ValueError("global replay requires unique layer names")

            def apply_global_shift(layer_name: str, gain_shift: int) -> None:
                wrappers_by_name[layer_name].set_adc_gain_shift(gain_shift)

            search_batches = (
                calibration_batches[:-global_guard_batches]
                if global_guard_batches
                else calibration_batches
            )
            guard_batches = (
                calibration_batches[-global_guard_batches:]
                if global_guard_batches
                else []
            )

            def evaluate_global_batches(active_batches: list[Any]) -> float:
                for active_wrapper in wrappers:
                    active_wrapper.config = hardware_config
                    active_wrapper.reset_hardware_random_state()
                losses = []
                replay_loss_closure = global_loss_closure or loss_closure
                with torch.no_grad():
                    for active_batch in active_batches:
                        active_loss = replay_loss_closure(model, active_batch)
                        if not torch.is_tensor(active_loss) or active_loss.ndim != 0:
                            raise ValueError(
                                "global replay loss closure must return a scalar"
                            )
                        losses.append(float(active_loss.item()))
                return sum(losses) / len(losses)

            def evaluate_global_loss() -> float:
                return evaluate_global_batches(search_batches)

            def evaluate_global_guard_loss() -> float:
                return evaluate_global_batches(guard_batches)

            guard_loss_closure = (
                evaluate_global_guard_loss if global_guard_batches else None
            )

            replay_started = time.perf_counter()
            if global_search == "single_proposal":
                global_result = greedy_global_replay(
                    baseline_shifts,
                    proposal_shifts,
                    apply_shift=apply_global_shift,
                    evaluate_loss=evaluate_global_loss,
                    evaluate_guard_loss=guard_loss_closure,
                    min_improvement=global_min_improvement,
                )
            else:
                global_result = coordinate_global_replay(
                    baseline_shifts,
                    {layer_name: candidate_shifts for layer_name in baseline_shifts},
                    apply_shift=apply_global_shift,
                    evaluate_loss=evaluate_global_loss,
                    evaluate_guard_loss=guard_loss_closure,
                    min_improvement=global_min_improvement,
                    max_sweeps=global_max_sweeps,
                )
            global_replay_seconds = time.perf_counter() - replay_started
            selected_shifts = global_result.selected_shifts
            global_history = {
                str(row["layer_name"]): row for row in global_result.history
            }
            global_any_acceptance = {
                layer_name: any(
                    bool(row["accepted"])
                    for row in global_result.history
                    if row["layer_name"] == layer_name
                )
                for layer_name in baseline_shifts
            }
            global_layer_history = {
                layer_name: [
                    row
                    for row in global_result.history
                    if row["layer_name"] == layer_name
                ]
                for layer_name in baseline_shifts
            }

        rows: list[dict[str, int | float | str | bool]] = []
        for wrapper in wrappers:
            scores = scores_by_wrapper[wrapper]
            selected_shift = selected_shifts[wrapper.layer_name]
            history = global_history.get(wrapper.layer_name)
            for score in scores:
                stats = statistics[wrapper][score.gain_shift]
                row: dict[str, int | float | str | bool] = {
                    "layer_name": wrapper.layer_name,
                    "gain_shift": score.gain_shift,
                    "selected": score.gain_shift == selected_shift,
                    "projected_error": score.projected_error,
                    "local_mse": score.local_mse,
                    "local_nmse": score.local_nmse,
                    "saturation_ratio": score.saturation_ratio,
                    "hardware_cost": score.hardware_cost,
                    "objective": score.objective,
                    "feasible": score.feasible,
                    "constraint_violation": score.constraint_violation,
                    "num_examples": stats.num_examples,
                    "num_output_values": stats.num_output_values,
                    "num_saturated": stats.num_saturated,
                    "num_adc_values": stats.num_adc_values,
                }
                if history is not None and global_result is not None:
                    row.update(
                        {
                            "global_baseline_gain_shift": int(
                                history["baseline_shift"]
                            ),
                            "global_proposal_gain_shift": int(
                                history["proposal_shift"]
                            ),
                            "global_selected_gain_shift": int(
                                history["selected_shift"]
                            ),
                            "global_trial_evaluated": bool(history["trial_evaluated"]),
                            "global_search_improved": bool(history["search_improved"]),
                            "global_proposal_accepted": bool(history["accepted"]),
                            "global_loss_before": float(history["loss_before"]),
                            "global_trial_loss": float(history["trial_loss"]),
                            "global_loss_after": float(history["loss_after"]),
                            "global_initial_loss": global_result.initial_loss,
                            "global_final_loss": global_result.final_loss,
                            "global_replay_evaluations": global_result.evaluations,
                            "global_guard_evaluations": global_result.guard_evaluations,
                            "global_replay_seconds": global_replay_seconds,
                            "global_search": global_search,
                            "global_baseline_source": global_baseline,
                            "global_sweeps": global_result.sweeps,
                            "global_converged": global_result.converged,
                            "global_search_batches": len(search_batches),
                            "global_guard_batches": len(guard_batches),
                            "global_any_update_accepted": global_any_acceptance[
                                wrapper.layer_name
                            ],
                            "global_history_json": json.dumps(
                                global_layer_history[wrapper.layer_name],
                                separators=(",", ":"),
                            ),
                        }
                    )
                    if global_result.initial_guard_loss is not None:
                        row.update(
                            {
                                "global_initial_guard_loss": global_result.initial_guard_loss,
                                "global_final_guard_loss": global_result.final_guard_loss,
                                "global_guard_loss_before": history[
                                    "guard_loss_before"
                                ],
                                "global_guard_trial_loss": history["guard_trial_loss"],
                                "global_guard_loss_after": history["guard_loss_after"],
                                "global_guard_evaluated": history["guard_evaluated"],
                                "global_guard_accepted": history["guard_accepted"],
                            }
                        )
                rows.append(row)
        completed = True
        return sorted(
            rows, key=lambda row: (str(row["layer_name"]), int(row["gain_shift"]))
        )
    finally:
        capture_enabled = False
        for handle in handles:
            handle.remove()
        for module, training in training_states.items():
            module.training = training
        for wrapper in wrappers:
            wrapper.config = original_configs[wrapper]
            wrapper.reset_hardware_random_state()
            if not completed:
                wrapper.set_adc_gain_shift(original_shifts[wrapper])
