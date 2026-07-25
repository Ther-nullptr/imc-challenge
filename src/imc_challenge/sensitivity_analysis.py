from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import fmean


_DISTRIBUTION_DOMAINS = {"weight", "activation"}
_SENSITIVITY_DOMAINS = {"conversion", "task"}
_JOIN_KEYS = ("model_id", "layer_name", "run_key", "noise_unit")


def _average_ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        for position in range(start, end):
            ranks[order[position]] = average_rank
        start = end
    return ranks


def spearman_correlation(
    x_values: Sequence[float], y_values: Sequence[float]
) -> float | None:
    if len(x_values) != len(y_values):
        raise ValueError("Spearman inputs must have equal lengths")
    if len(x_values) < 2:
        return None
    x_ranks = _average_ranks(x_values)
    y_ranks = _average_ranks(y_values)
    x_mean = fmean(x_ranks)
    y_mean = fmean(y_ranks)
    x_centered = [value - x_mean for value in x_ranks]
    y_centered = [value - y_mean for value in y_ranks]
    x_energy = sum(value * value for value in x_centered)
    y_energy = sum(value * value for value in y_centered)
    if x_energy == 0.0 or y_energy == 0.0:
        return None
    covariance = sum(
        x_value * y_value
        for x_value, y_value in zip(x_centered, y_centered, strict=True)
    )
    return covariance / math.sqrt(x_energy * y_energy)


def _normalize_adc_bits(value: object) -> int | None:
    if value in (None, ""):
        return None
    return int(value)


def _condition_value(
    rows: Sequence[Mapping[str, object]],
    field: str,
    description: str,
) -> object:
    if field == "adc_bits":
        values = {_normalize_adc_bits(row.get(field)) for row in rows}
    else:
        values = {row.get(field) for row in rows}
    if len(values) != 1:
        raise ValueError(f"Cannot pool different {description}")
    return next(iter(values))


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("Cannot take a percentile of an empty sequence")
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def _bootstrap_difference(
    cnn_values: Sequence[float],
    vit_values: Sequence[float],
    *,
    iterations: int,
    seed: int,
) -> tuple[float, float] | None:
    if iterations <= 0:
        return None
    generator = random.Random(seed)
    draws: list[float] = []
    for _ in range(iterations):
        cnn_draw = [
            cnn_values[generator.randrange(len(cnn_values))] for _ in cnn_values
        ]
        vit_draw = [
            vit_values[generator.randrange(len(vit_values))] for _ in vit_values
        ]
        draws.append(fmean(vit_draw) - fmean(cnn_draw))
    draws.sort()
    return _percentile(draws, 0.025), _percentile(draws, 0.975)


def _model_summaries(
    rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    by_model: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        by_model[str(row["model_id"])].append(row)

    summaries: list[dict[str, object]] = []
    for model_id in sorted(by_model):
        model_rows = by_model[model_id]
        families = {str(row["architecture_family"]) for row in model_rows}
        if len(families) != 1:
            raise ValueError(f"Model {model_id} has inconsistent family labels")
        by_replicate: dict[str, list[Mapping[str, object]]] = defaultdict(list)
        for row in model_rows:
            by_replicate[str(row.get("replicate_id", "aggregate"))].append(row)

        replicate_correlations: list[float] = []
        replicate_sensitivities: list[float] = []
        layer_counts: list[int] = []
        for replicate_id, replicate_rows in sorted(by_replicate.items()):
            layer_names = [str(row["layer_name"]) for row in replicate_rows]
            if len(layer_names) != len(set(layer_names)):
                raise ValueError(f"Duplicate layer rows for {model_id}/{replicate_id}")
            x_values = [float(row["distribution_value"]) for row in replicate_rows]
            y_values = [float(row["sensitivity_value"]) for row in replicate_rows]
            if not all(math.isfinite(value) for value in x_values + y_values):
                raise ValueError("Sensitivity analysis requires finite values")
            correlation = spearman_correlation(x_values, y_values)
            if correlation is not None:
                replicate_correlations.append(correlation)
            replicate_sensitivities.append(fmean(y_values))
            layer_counts.append(len(replicate_rows))

        summaries.append(
            {
                "model_id": model_id,
                "architecture_family": next(iter(families)),
                "spearman_rho": (
                    fmean(replicate_correlations) if replicate_correlations else None
                ),
                "mean_sensitivity": fmean(replicate_sensitivities),
                "num_replicates": len(by_replicate),
                "num_correlated_replicates": len(replicate_correlations),
                "min_layers_per_replicate": min(layer_counts),
                "max_layers_per_replicate": max(layer_counts),
                "correlation_unit": "within_model_layer_rank",
            }
        )
    return summaries


def _claim_scope(model_counts: Mapping[str, int]) -> str:
    cnn_count = model_counts.get("cnn", 0)
    vit_count = model_counts.get("vit", 0)
    if cnn_count >= 2 and vit_count >= 2:
        return "cross_family_supported"
    if cnn_count == 1 and vit_count == 1:
        return "model_pair_only"
    if (cnn_count >= 2 and vit_count == 0) or (vit_count >= 2 and cnn_count == 0):
        return "within_family_multi_model"
    return "insufficient_evidence"


def _summarize_analysis(
    rows: Sequence[Mapping[str, object]],
    *,
    bootstrap_iterations: int,
    bootstrap_seed: int,
) -> dict[str, object]:
    model_summaries = _model_summaries(rows)
    by_family: dict[str, list[dict[str, object]]] = defaultdict(list)
    for summary in model_summaries:
        by_family[str(summary["architecture_family"])].append(summary)

    family_summaries: list[dict[str, object]] = []
    model_counts: dict[str, int] = {}
    for family in sorted(by_family):
        models = by_family[family]
        model_counts[family] = len(models)
        correlations = [
            float(model["spearman_rho"])
            for model in models
            if model["spearman_rho"] is not None
        ]
        family_summaries.append(
            {
                "architecture_family": family,
                "num_models": len(models),
                "num_models_with_correlation": len(correlations),
                "mean_within_model_spearman": (
                    fmean(correlations) if correlations else None
                ),
                "mean_model_sensitivity": fmean(
                    float(model["mean_sensitivity"]) for model in models
                ),
                "replication_unit": "model",
            }
        )

    scope = _claim_scope(model_counts)
    interaction: dict[str, object] | None = None
    if scope == "cross_family_supported":
        cnn_correlations = [
            float(model["spearman_rho"])
            for model in by_family["cnn"]
            if model["spearman_rho"] is not None
        ]
        vit_correlations = [
            float(model["spearman_rho"])
            for model in by_family["vit"]
            if model["spearman_rho"] is not None
        ]
        if len(cnn_correlations) >= 2 and len(vit_correlations) >= 2:
            confidence_interval = _bootstrap_difference(
                cnn_correlations,
                vit_correlations,
                iterations=bootstrap_iterations,
                seed=bootstrap_seed,
            )
            interaction = {
                "estimate_vit_minus_cnn": (
                    fmean(vit_correlations) - fmean(cnn_correlations)
                ),
                "confidence_interval_95": (
                    list(confidence_interval)
                    if confidence_interval is not None
                    else None
                ),
                "bootstrap_iterations": bootstrap_iterations,
                "replication_unit": "model",
                "cnn_model_count": len(cnn_correlations),
                "vit_model_count": len(vit_correlations),
            }

    if interaction is not None:
        interaction_reason = None
    elif scope == "model_pair_only":
        interaction_reason = (
            "A cross-family interaction requires at least two audited "
            "models per family."
        )
    elif scope == "cross_family_supported":
        interaction_reason = (
            "At least two models per family lack finite within-model correlations."
        )
    else:
        interaction_reason = "The model set does not support a cross-family claim."

    return {
        "claim_scope": scope,
        "model_summaries": model_summaries,
        "family_summaries": family_summaries,
        "family_interaction": interaction,
        "interaction_reason": interaction_reason,
    }


def summarize_sensitivity(
    rows: Sequence[Mapping[str, object]],
    *,
    bootstrap_iterations: int = 2000,
    bootstrap_seed: int = 0,
) -> dict[str, object]:
    if not rows:
        raise ValueError("Sensitivity analysis requires at least one row")
    condition = {
        "run_keys": sorted({str(row["run_key"]) for row in rows}),
        "noise_unit": _condition_value(rows, "noise_unit", "noise units"),
        "adc_bits": _condition_value(rows, "adc_bits", "ADC widths"),
        "range_contract": _condition_value(rows, "range_contract", "range contracts"),
    }

    grouped: dict[tuple[str, str], list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        distribution_domain = str(row.get("distribution_domain", ""))
        sensitivity_domain = str(row.get("sensitivity_domain", ""))
        if distribution_domain not in _DISTRIBUTION_DOMAINS:
            raise ValueError(f"Unknown distribution domain: {distribution_domain!r}")
        if sensitivity_domain not in _SENSITIVITY_DOMAINS:
            raise ValueError(f"Unknown sensitivity domain: {sensitivity_domain!r}")
        grouped[(distribution_domain, sensitivity_domain)].append(row)

    analyses: dict[str, dict[str, object]] = {}
    for index, ((distribution_domain, sensitivity_domain), group) in enumerate(
        sorted(grouped.items())
    ):
        analysis = _summarize_analysis(
            group,
            bootstrap_iterations=bootstrap_iterations,
            bootstrap_seed=bootstrap_seed + index,
        )
        analyses[f"{distribution_domain}__{sensitivity_domain}"] = {
            "distribution_domain": distribution_domain,
            "sensitivity_domain": sensitivity_domain,
            **analysis,
        }
    return {
        "schema_version": 1,
        "condition": condition,
        "analyses": analyses,
    }


def _join_key(row: Mapping[str, object]) -> tuple[str, str, str, str]:
    try:
        return tuple(str(row[field]) for field in _JOIN_KEYS)  # type: ignore[return-value]
    except KeyError as exc:
        raise ValueError(f"Join row is missing identity field {exc.args[0]}") from exc


def _unique_index(
    rows: Sequence[Mapping[str, object]], source_name: str
) -> dict[tuple[str, str, str, str], Mapping[str, object]]:
    index: dict[tuple[str, str, str, str], Mapping[str, object]] = {}
    for row in rows:
        key = _join_key(row)
        if key in index:
            raise ValueError(f"Duplicate {source_name} row for key {key}")
        index[key] = row
    return index


def join_distribution_and_sensitivity(
    distribution_rows: Sequence[Mapping[str, object]],
    sensitivity_rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    distributions = _unique_index(distribution_rows, "distribution")
    sensitivities = _unique_index(sensitivity_rows, "sensitivity")
    if distributions.keys() != sensitivities.keys():
        missing_sensitivity = sorted(distributions.keys() - sensitivities.keys())
        missing_distribution = sorted(sensitivities.keys() - distributions.keys())
        raise ValueError(
            "Distribution/sensitivity join keys differ: "
            f"missing sensitivity={missing_sensitivity}, "
            f"missing distribution={missing_distribution}"
        )

    joined: list[dict[str, object]] = []
    for key in sorted(distributions):
        distribution = distributions[key]
        sensitivity = sensitivities[key]
        distribution_bits = _normalize_adc_bits(distribution.get("adc_bits"))
        sensitivity_bits = _normalize_adc_bits(sensitivity.get("adc_bits"))
        if distribution_bits != sensitivity_bits:
            raise ValueError(f"ADC width mismatch for key {key}")
        if distribution.get("range_contract") != sensitivity.get("range_contract"):
            raise ValueError(f"Range contract mismatch for key {key}")
        joined.append(
            {
                **distribution,
                **sensitivity,
                "adc_bits": distribution_bits,
                "distribution_value": float(distribution["distribution_value"]),
                "sensitivity_value": float(sensitivity["sensitivity_value"]),
            }
        )
    return joined
