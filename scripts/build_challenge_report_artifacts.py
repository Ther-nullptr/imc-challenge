#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
FORMAL_TRAIN_SAMPLES = 1_281_167
FORMAL_VALIDATION_SAMPLES = 50_000
SOFTWARE_SEED = 0
HARDWARE_SEED = 101
ACCURACY_MODELS = (
    ("ResNet-18", "CNN"),
    ("DeiT-Small", "ViT"),
)
METHODS = (
    "layer_output_qat",
    "vanilla_graph_qat",
    "raoq_g",
    "gec_qat",
)
DISTRIBUTION_MODELS = (
    ("ResNet-18", "CNN", ("resnet-18", "resnet18")),
    ("ResNet-50", "CNN", ("resnet-50", "resnet50")),
    ("DeiT-Small", "ViT", ("deit-small",)),
    ("Swin-Tiny", "ViT", ("swin-tiny",)),
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build audited full-data artifacts for the challenge report."
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "results/paper/formal/vision_summary.json",
    )
    parser.add_argument(
        "--distribution-runs",
        type=Path,
        default=ROOT / "results/challenge/runs",
    )
    parser.add_argument(
        "--evidence-output",
        type=Path,
        default=ROOT / "challenge/report_evidence.json",
    )
    parser.add_argument(
        "--tex-output",
        type=Path,
        default=ROOT / "report/challenge_results.tex",
    )
    return parser


def _read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT.resolve()))
    except ValueError:
        return str(resolved)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _accuracy_cell_key(row: dict) -> tuple[str, str]:
    return str(row.get("model", "")), str(row.get("method_id", ""))


def _validate_accuracy_rows(payload: dict) -> list[dict]:
    aggregates = payload.get("aggregates")
    _require(isinstance(aggregates, list), "accuracy summary has no aggregate rows")
    gates = payload.get("claim_gates")
    _require(isinstance(gates, dict), "accuracy summary has no claim gates")
    _require(
        gates.get("formal_matrix_complete") is True,
        "focused full-data accuracy matrix is incomplete",
    )

    expected = {
        (model, method) for model, _family in ACCURACY_MODELS for method in METHODS
    }
    by_cell: dict[tuple[str, str], dict] = {}
    for row in aggregates:
        _require(isinstance(row, dict), "accuracy aggregate row is not an object")
        key = _accuracy_cell_key(row)
        if key not in expected:
            raise ValueError(f"unexpected accuracy cell: {key[0]}::{key[1]}")
        if key in by_cell:
            raise ValueError(f"duplicate accuracy cell: {key[0]}::{key[1]}")
        by_cell[key] = row
    missing = expected - set(by_cell)
    _require(
        not missing,
        "missing accuracy cells: "
        + ", ".join(f"{model}::{method}" for model, method in sorted(missing)),
    )

    normalized = []
    for model, expected_family in ACCURACY_MODELS:
        for method in METHODS:
            row = by_cell[(model, method)]
            _require(
                row.get("family") == expected_family,
                f"{model}/{method} has the wrong architecture family",
            )
            _require(
                row.get("all_runs_full_validation") is True,
                f"{model}/{method} did not use full validation",
            )
            _require(
                row.get("all_runs_direct_hardware_evaluation") is True,
                f"{model}/{method} is not a direct hardware replay",
            )
            _require(
                row.get("all_runs_clean_git_provenance") is True,
                f"{model}/{method} has dirty or missing Git provenance",
            )
            _require(
                int(row.get("software_seed_count", -1)) == 1
                and str(row.get("software_seed_set", "")) == str(SOFTWARE_SEED),
                f"{model}/{method} does not use the locked single software seed",
            )
            _require(
                int(row.get("hardware_evaluation_count", -1)) == 1
                and str(row.get("hardware_seed_set", "")) == str(HARDWARE_SEED),
                f"{model}/{method} does not use one deterministic hardware replay",
            )
            _require(
                row.get("seed_requirement_met") is True
                and row.get("canonical_run_selection_ambiguous") is False,
                f"{model}/{method} has ambiguous run selection",
            )
            _require(
                row.get("aimc_datapath") == "generic_tile"
                and int(row.get("input_bits", -1)) == 8
                and int(row.get("weight_bits", -1)) == 8
                and int(row.get("adc_bits", -1)) == 6
                and int(row.get("tile_rows", -1)) == 128,
                f"{model}/{method} has a mismatched hardware contract",
            )
            coverage = (
                float(row.get("wrapped_module_ratio_min", -1.0)),
                float(row.get("wrapped_parameter_ratio_min", -1.0)),
                float(row.get("wrapped_mac_ratio_min", -1.0)),
            )
            _require(
                min(coverage) >= 1.0 - 1.0e-12,
                f"{model}/{method} is below complete mapped coverage",
            )
            _require(
                row.get("adc_telemetry_complete") is True,
                f"{model}/{method} has incomplete ADC telemetry",
            )
            top_layers = str(row.get("adc_top_saturated_layers", ""))
            _require(
                "__aggregate__" not in top_layers,
                f"{model}/{method} contains the aggregate ADC pseudo-layer",
            )
            _require(top_layers, f"{model}/{method} has no ADC layer telemetry")

            normalized.append(
                {
                    "model": model,
                    "family": expected_family,
                    "method_id": method,
                    "software_seed": SOFTWARE_SEED,
                    "hardware_seed": HARDWARE_SEED,
                    "full_precision_top1": float(row["base_full_precision_top1_mean"]),
                    "adapted_full_precision_top1": float(
                        row["adapted_full_precision_top1_mean"]
                    ),
                    "clean_quant_top1": float(row["adapted_clean_quant_top1_mean"]),
                    "hardware_top1": float(row["hardware_top1_mean"]),
                    "gap_to_full_precision_top1": float(
                        row["hardware_top1_gap_to_base_fp"]
                    ),
                    "adc_saturation_ratio": float(row["adc_saturation_ratio"]),
                    "conversion_weighted_layer_sqnr_db": float(
                        row["conversion_weighted_layer_sqnr_db"]
                    ),
                    "top_saturated_layers": top_layers,
                    "mapped_module_coverage": coverage[0],
                    "mapped_parameter_coverage": coverage[1],
                    "mapped_mac_coverage": coverage[2],
                    "source_runs": str(row["selected_run_names"]).split(";"),
                }
            )
    return normalized


def _distribution_model(model_id: str) -> tuple[str, str] | None:
    lower = model_id.lower()
    for model, family, patterns in DISTRIBUTION_MODELS:
        if any(pattern in lower for pattern in patterns):
            return model, family
    return None


def _finite_values(rows: list[dict[str, str]], field: str) -> list[float]:
    values = []
    for row in rows:
        raw = row.get(field, "")
        if raw in ("", None):
            continue
        value = float(raw)
        if math.isfinite(value):
            values.append(value)
    return values


def _median(rows: list[dict[str, str]], field: str) -> float | None:
    values = _finite_values(rows, field)
    return statistics.median(values) if values else None


def _collect_distribution_profiles(root: Path) -> tuple[list[dict], list[dict]]:
    by_model: dict[str, dict] = {}
    source_records = []
    for manifest_path in sorted(root.rglob("distribution_manifest.json")):
        trace_dir = manifest_path.parent
        required_paths = {
            "manifest": manifest_path,
            "environment": trace_dir / "env.json",
            "artifact_manifest": trace_dir / "artifact_manifest.json",
            "weights": trace_dir / "weight_distributions.csv",
            "activations": trace_dir / "activation_distributions.csv",
        }
        if any(not path.is_file() for path in required_paths.values()):
            continue
        manifest = _read_json(manifest_path)
        resolved_model = _distribution_model(str(manifest.get("model_id", "")))
        if resolved_model is None:
            continue
        model, family = resolved_model
        if model in by_model:
            raise ValueError(f"duplicate distribution profile: {model}")
        environment = _read_json(required_paths["environment"])
        _require(
            manifest.get("track") == "challenge"
            and manifest.get("data_protocol") == "formal_full",
            f"{model} distribution profile is not formal challenge evidence",
        )
        _require(
            int(manifest.get("source_training_samples", -1)) == FORMAL_TRAIN_SAMPLES
            and int(manifest.get("num_calibration_samples", -1))
            == FORMAL_TRAIN_SAMPLES,
            f"{model} distribution profile did not use the complete training split",
        )
        _require(
            manifest.get("missing_activation_layers") in ([], ()),
            f"{model} distribution profile has missing activation layers",
        )
        _require(
            bool(environment.get("git_commit"))
            and environment.get("git_dirty") is False,
            f"{model} distribution profile has dirty or missing Git provenance",
        )

        weight_rows = _read_csv(required_paths["weights"])
        activation_rows = _read_csv(required_paths["activations"])
        weight_layers = {row.get("layer_name") for row in weight_rows}
        activation_layers = {row.get("layer_name") for row in activation_rows}
        _require(
            weight_layers
            and weight_layers == activation_layers
            and len(weight_layers)
            == int(manifest.get("weight_layer_count", -1))
            == int(manifest.get("activation_layer_count", -1)),
            f"{model} distribution layer sets do not match",
        )
        _require(
            all(row.get("tensor_kind") == "weight" for row in weight_rows)
            and all(
                row.get("tensor_kind") == "activation_input" for row in activation_rows
            ),
            f"{model} distribution tensor kinds are invalid",
        )

        profile = {
            "model": model,
            "family": family,
            "source_training_samples": FORMAL_TRAIN_SAMPLES,
            "weight_layer_count": len(weight_layers),
            "activation_layer_count": len(activation_layers),
            "weight_kurtosis_median": _median(weight_rows, "kurtosis"),
            "weight_tail_mass_3sigma_median": _median(weight_rows, "tail_mass_3sigma"),
            "activation_zero_fraction_median": _median(
                activation_rows, "zero_fraction"
            ),
            "activation_top_1pct_energy_share_median": _median(
                activation_rows, "top_1pct_energy_share"
            ),
            "activation_channel_range_cv_median": _median(
                activation_rows, "channel_range_cv"
            ),
            "activation_token_range_cv_median": _median(
                activation_rows, "token_range_cv"
            ),
            "source_trace": _display_path(trace_dir),
            "git_commit": str(environment["git_commit"]),
        }
        by_model[model] = profile
        source_records.append(
            {
                "model": model,
                "manifest": _display_path(manifest_path),
                "manifest_sha256": _sha256(manifest_path),
                "weight_csv_sha256": _sha256(required_paths["weights"]),
                "activation_csv_sha256": _sha256(required_paths["activations"]),
            }
        )

    missing = [
        model
        for model, _family, _patterns in DISTRIBUTION_MODELS
        if model not in by_model
    ]
    _require(
        not missing,
        "missing complete distribution profiles: " + ", ".join(missing),
    )
    profiles = [by_model[model] for model, _family, _patterns in DISTRIBUTION_MODELS]
    source_records.sort(
        key=lambda record: next(
            index
            for index, (model, _family, _patterns) in enumerate(DISTRIBUTION_MODELS)
            if model == record["model"]
        )
    )
    return profiles, source_records


def build_evidence(summary_path: Path, distribution_root: Path) -> dict:
    summary_path = summary_path.resolve()
    distribution_root = distribution_root.resolve()
    accuracy = _validate_accuracy_rows(_read_json(summary_path))
    distributions, distribution_sources = _collect_distribution_profiles(
        distribution_root
    )
    indexed = {(row["model"], row["method_id"]): row for row in accuracy}
    graph_gain = {
        model: (
            indexed[(model, "vanilla_graph_qat")]["hardware_top1"]
            - indexed[(model, "layer_output_qat")]["hardware_top1"]
        )
        for model, _family in ACCURACY_MODELS
    }
    gec_gain = {
        model: (
            indexed[(model, "gec_qat")]["hardware_top1"]
            - indexed[(model, "vanilla_graph_qat")]["hardware_top1"]
        )
        for model, _family in ACCURACY_MODELS
    }
    graph_gap = {
        model: indexed[(model, "vanilla_graph_qat")]["gap_to_full_precision_top1"]
        for model, _family in ACCURACY_MODELS
    }
    return {
        "schema_version": 1,
        "evidence_scope": "competition_report_full_data_single_seed",
        "sources": {
            "accuracy_summary": {
                "path": _display_path(summary_path),
                "sha256": _sha256(summary_path),
            },
            "distribution_profiles": distribution_sources,
        },
        "hardware_contract": {
            "backend": "AIMC",
            "datapath": "generic_tile",
            "input_bits": 8,
            "weight_bits": 8,
            "adc_precision_label": "low-bit ADCs",
            "evaluated_adc_bits": 6,
            "physical_tile_rows": 128,
            "adc_rounding": "nearest",
            "adc_range": "training-calibrated mapped range",
            "mapped_operator_coverage": 1.0,
            "mapped_mac_coverage": 1.0,
            "protected_layers": False,
            "mixed_adc_precision": False,
            "inverse_compensation": False,
        },
        "data_contract": {
            "training_samples": FORMAL_TRAIN_SAMPLES,
            "validation_samples": FORMAL_VALIDATION_SAMPLES,
            "software_seeds": [SOFTWARE_SEED],
            "hardware_replay_seeds": [HARDWARE_SEED],
            "hardware_graph_is_deterministic": True,
        },
        "accuracy_results": accuracy,
        "distribution_profiles": distributions,
        "derived_results": {
            "graph_gain_over_output_top1": graph_gain,
            "gec_gain_over_graph_top1": gec_gain,
            "graph_gap_to_full_precision_top1": graph_gap,
        },
        "validation": {
            "accuracy_cell_count": len(accuracy),
            "distribution_profile_count": len(distributions),
            "all_full_training": True,
            "all_full_validation": all(
                row["mapped_module_coverage"] == 1.0 for row in accuracy
            ),
            "all_mapped_operator_coverage": all(
                row["mapped_module_coverage"] == 1.0 for row in accuracy
            ),
            "all_mapped_mac_coverage": all(
                row["mapped_mac_coverage"] == 1.0 for row in accuracy
            ),
            "single_software_seed_no_significance_claim": True,
            "aggregate_adc_pseudo_layer_excluded": True,
        },
    }


def _format(value: float | None, digits: int = 3) -> str:
    return "--" if value is None else f"{value:.{digits}f}"


def render_tex(evidence: dict) -> str:
    accuracy = {
        (row["model"], row["method_id"]): row for row in evidence["accuracy_results"]
    }
    distributions = {row["model"]: row for row in evidence["distribution_profiles"]}
    lines = [
        "% Generated by scripts/build_challenge_report_artifacts.py.",
        "% Do not edit numeric values by hand.",
    ]
    model_prefixes = {"ResNet-18": "RN", "DeiT-Small": "DS"}
    method_names = {
        "layer_output_qat": "Output",
        "vanilla_graph_qat": "Graph",
        "raoq_g": "Raoq",
        "gec_qat": "GEC",
    }
    for model, prefix in model_prefixes.items():
        first = accuracy[(model, METHODS[0])]
        lines.append(
            f"\\def\\{prefix}FPTopOne{{{_format(first['full_precision_top1'])}}}"
        )
        for method in METHODS:
            row = accuracy[(model, method)]
            method_name = method_names[method]
            lines.extend(
                (
                    f"\\def\\{prefix}{method_name}TopOne"
                    f"{{{_format(row['hardware_top1'])}}}",
                    f"\\def\\{prefix}{method_name}Gap"
                    f"{{{_format(row['gap_to_full_precision_top1'])}}}",
                    f"\\def\\{prefix}{method_name}SatPct"
                    f"{{{_format(100.0 * row['adc_saturation_ratio'], 5)}}}",
                    f"\\def\\{prefix}{method_name}Sqnr"
                    f"{{{_format(row['conversion_weighted_layer_sqnr_db'], 2)}}}",
                )
            )
        lines.append(
            f"\\def\\{prefix}AccuracyCoordinates"
            f"{{(FP,{_format(first['full_precision_top1'])}) "
            f"(Output-QAT,{_format(accuracy[(model, 'layer_output_qat')]['hardware_top1'])}) "
            f"(Graph-QAT,{_format(accuracy[(model, 'vanilla_graph_qat')]['hardware_top1'])}) "
            f"(GEC-QAT,{_format(accuracy[(model, 'gec_qat')]['hardware_top1'])})}}"
        )
        lines.append(
            f"\\def\\{prefix}SaturationCoordinates"
            f"{{(Output-QAT,{_format(100.0 * accuracy[(model, 'layer_output_qat')]['adc_saturation_ratio'], 5)}) "
            f"(Graph-QAT,{_format(100.0 * accuracy[(model, 'vanilla_graph_qat')]['adc_saturation_ratio'], 5)}) "
            f"(GEC-QAT,{_format(100.0 * accuracy[(model, 'gec_qat')]['adc_saturation_ratio'], 5)}) "
            f"(RAOQ-G,{_format(100.0 * accuracy[(model, 'raoq_g')]['adc_saturation_ratio'], 5)})}}"
        )

    distribution_prefixes = {
        "ResNet-18": "DistRN",
        "ResNet-50": "DistRF",
        "DeiT-Small": "DistDS",
        "Swin-Tiny": "DistSW",
    }
    for model, prefix in distribution_prefixes.items():
        row = distributions[model]
        lines.extend(
            (
                f"\\def\\{prefix}Layers{{{row['weight_layer_count']}}}",
                f"\\def\\{prefix}WeightKurtosis"
                f"{{{_format(row['weight_kurtosis_median'], 2)}}}",
                f"\\def\\{prefix}ActivationSparsityPct"
                f"{{{_format(100.0 * row['activation_zero_fraction_median'], 1)}}}",
                f"\\def\\{prefix}ActivationTopEnergyPct"
                f"{{{_format(100.0 * row['activation_top_1pct_energy_share_median'], 1)}}}",
                f"\\def\\{prefix}ChannelCV"
                f"{{{_format(row['activation_channel_range_cv_median'], 3)}}}",
                f"\\def\\{prefix}TokenCV"
                f"{{{_format(row['activation_token_range_cv_median'], 3)}}}",
            )
        )
    lines.append("")
    return "\n".join(lines)


def write_artifacts(evidence: dict, evidence_path: Path, tex_path: Path) -> None:
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tex_path.write_text(render_tex(evidence), encoding="utf-8")


def main() -> None:
    args = build_argparser().parse_args()
    evidence = build_evidence(args.summary, args.distribution_runs)
    write_artifacts(evidence, args.evidence_output, args.tex_output)
    print(
        {
            "accuracy_cells": len(evidence["accuracy_results"]),
            "distribution_profiles": len(evidence["distribution_profiles"]),
            "evidence_output": str(args.evidence_output),
            "tex_output": str(args.tex_output),
        }
    )


if __name__ == "__main__":
    main()
