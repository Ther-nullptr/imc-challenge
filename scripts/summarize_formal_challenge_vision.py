#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
FORMAL_TRAIN_SAMPLES = 1_281_167
FORMAL_VALIDATION_SAMPLES = 50_000
DIRECT_HARDWARE_EVALUATION_REVISION = "vision_direct_hardware_seed_protocol_v3"
REQUIRED_SOFTWARE_SEEDS = frozenset((0, 1, 2))
REQUIRED_HARDWARE_SEEDS = (101, 102, 103, 104, 105)
DETERMINISTIC_PROFILES = frozenset(("ideal_adc", "cubic_response", "ir_drop"))
MODEL_PATHS = {
    "ResNet-50": ("resnet-50", "resnet50"),
    "DeiT-Small": ("deit-small",),
    "ResNet-18": ("resnet-18", "resnet18"),
    "Swin-Tiny": ("swin-tiny",),
}
MODEL_FAMILIES = {
    "ResNet-50": "CNN",
    "DeiT-Small": "ViT",
    "ResNet-18": "CNN",
    "Swin-Tiny": "ViT",
}
PRIMARY_MODELS = ("ResNet-50", "DeiT-Small")
TRANSFER_MODELS = ("ResNet-18", "Swin-Tiny")
REQUIRED_PROTOCOLS = (
    ("calibrated_ptq", "ideal_adc"),
    ("calibrated_ptq", "adc_code_noise"),
    ("calibrated_ptq", "cubic_response"),
    ("calibrated_ptq", "ir_drop"),
    ("calibrated_ptq", "programming_variation"),
    ("calibrated_ptq", "combined_aimc"),
    ("noise_aware_qat", "combined_aimc"),
)


def _required_hardware_seeds(profile: str) -> tuple[int, ...]:
    return (101,) if profile in DETERMINISTIC_PROFILES else REQUIRED_HARDWARE_SEEDS


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize the complete four-model challenge vision matrix."
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=ROOT / "results/challenge",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/challenge/formal",
    )
    return parser


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _single_row(path: Path) -> dict[str, str]:
    rows = _read_rows(path)
    if len(rows) != 1:
        raise ValueError(f"expected one row in {path}, found {len(rows)}")
    return rows[0]


def _model_label(model_path: str) -> str | None:
    lower = model_path.lower()
    for model, patterns in MODEL_PATHS.items():
        if any(pattern in lower for pattern in patterns):
            return model
    return None


def _resolve_trace_dir(value: object) -> Path:
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (ROOT / path).resolve()


def _collect_case(summary_path: Path) -> dict[str, object] | None:
    summary = _read_json(summary_path)
    if summary.get("track") != "challenge":
        return None
    method_id = str(summary.get("method_id", ""))
    profile = str(summary.get("perturbation_id", ""))
    if (method_id, profile) not in REQUIRED_PROTOCOLS:
        return None
    model_path = str(summary.get("model_path", ""))
    model = _model_label(model_path)
    if model is None:
        return None
    software_seed = int(summary.get("software_seed", -1))
    if software_seed not in REQUIRED_SOFTWARE_SEEDS:
        return None
    learned = method_id == "noise_aware_qat"
    expected_train_samples = FORMAL_TRAIN_SAMPLES if learned else None
    if summary.get("formal_train_samples") != expected_train_samples:
        return None
    if int(summary.get("formal_validation_samples", -1)) != FORMAL_VALIDATION_SAMPLES:
        return None
    required_hardware_seeds = _required_hardware_seeds(profile)
    if tuple(summary.get("hardware_evaluation_seeds", ())) != required_hardware_seeds:
        return None

    source = summary.get("source")
    reevaluation = summary.get("reevaluation")
    if not isinstance(source, dict) or not isinstance(reevaluation, dict):
        return None
    if source.get("learned") is not learned:
        return None
    if learned and int(source.get("train_samples", -1)) != FORMAL_TRAIN_SAMPLES:
        return None
    if int(source.get("validation_samples", -1)) != FORMAL_VALIDATION_SAMPLES:
        return None
    if float(source.get("mapped_mac_coverage", -1.0)) < 1.0 - 1.0e-12:
        return None

    trace_dir = _resolve_trace_dir(reevaluation.get("trace_dir", ""))
    required = (
        "config.json",
        "env.json",
        "metrics.csv",
        "hardware_seed_metrics.csv",
    )
    if any(not (trace_dir / name).is_file() for name in required):
        return None
    config = _read_json(trace_dir / "config.json")
    environment = _read_json(trace_dir / "env.json")
    metrics = _single_row(trace_dir / "metrics.csv")
    hardware_rows = _read_rows(trace_dir / "hardware_seed_metrics.csv")
    effective_method = f"challenge_{method_id}__{profile}"
    if (
        config.get("method_id") != effective_method
        or int(config.get("seed", -1)) != software_seed
        or config.get("data_protocol") != "formal_full"
        or config.get("formal_full_data") is not True
        or config.get("evaluation_only") is not True
        or config.get("evaluation_revision") != DIRECT_HARDWARE_EVALUATION_REVISION
        or config.get("reevaluation_scope") != "formal"
    ):
        return None
    if (
        not config.get("source_git_commit")
        or config.get("source_git_dirty") is not False
        or not environment.get("git_commit")
        or environment.get("git_dirty") is not False
    ):
        return None

    hardware = config.get("effective_hardware_config")
    if not isinstance(hardware, dict):
        return None
    expected_hardware = {
        "aimc_datapath": "generic_tile",
        "input_bits": 8,
        "weight_bits": 8,
        "adc_bits": 6,
        "adc_rounding": "nearest",
        "adc_clip": 4.0,
        "tile_rows": 128,
    }
    if any(hardware.get(field) != value for field, value in expected_hardware.items()):
        return None

    observed_hardware_seeds = tuple(int(row["hardware_seed"]) for row in hardware_rows)
    if observed_hardware_seeds != required_hardware_seeds:
        return None
    if int(float(metrics["num_samples"])) != FORMAL_VALIDATION_SAMPLES:
        return None
    if any(
        int(float(row["num_samples"])) != FORMAL_VALIDATION_SAMPLES
        for row in hardware_rows
    ):
        return None
    module_coverage = float(metrics["wrapped_module_ratio"])
    parameter_coverage = float(metrics["wrapped_parameter_ratio"])
    mac_coverage = float(metrics["wrapped_mac_ratio"])
    if min(module_coverage, mac_coverage) < 1.0 - 1.0e-12:
        return None

    hardware_top1 = [float(row["top1"]) for row in hardware_rows]
    return {
        "case_summary": str(summary_path),
        "reevaluation_trace": str(trace_dir),
        "model": model,
        "family": MODEL_FAMILIES[model],
        "model_path": model_path,
        "method_id": method_id,
        "noise_profile": profile,
        "software_seed": software_seed,
        "hardware_seed_set": observed_hardware_seeds,
        "source_git_commit": str(config["source_git_commit"]),
        "evaluation_git_commit": str(environment["git_commit"]),
        "formal_train_samples": expected_train_samples,
        "formal_validation_samples": FORMAL_VALIDATION_SAMPLES,
        "hardware_top1_mean": statistics.fmean(hardware_top1),
        "hardware_top1_worst": min(hardware_top1),
        "wrapped_module_ratio": module_coverage,
        "wrapped_parameter_ratio": parameter_coverage,
        "wrapped_mac_ratio": mac_coverage,
    }


def collect_cases(runs_dir: Path) -> list[dict[str, object]]:
    rows = []
    for summary_path in sorted(runs_dir.rglob("formal_case_summary.json")):
        try:
            row = _collect_case(summary_path)
        except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
            continue
        if row is not None:
            rows.append(row)
    return rows


def collect_distribution_profiles(runs_dir: Path) -> list[dict[str, object]]:
    profiles = []
    for manifest_path in sorted(runs_dir.rglob("distribution_manifest.json")):
        trace_dir = manifest_path.parent
        required = (
            "artifact_manifest.json",
            "env.json",
            "weight_distributions.csv",
            "activation_distributions.csv",
        )
        if any(not (trace_dir / name).is_file() for name in required):
            continue
        try:
            manifest = _read_json(manifest_path)
            environment = _read_json(trace_dir / "env.json")
            weight_rows = _read_rows(trace_dir / "weight_distributions.csv")
            activation_rows = _read_rows(trace_dir / "activation_distributions.csv")
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        model = _model_label(str(manifest.get("model_id", "")))
        if (
            manifest.get("track") != "challenge"
            or model is None
            or manifest.get("data_protocol") != "formal_full"
            or int(manifest.get("source_training_samples", -1)) != FORMAL_TRAIN_SAMPLES
            or int(manifest.get("num_calibration_samples", -1)) != FORMAL_TRAIN_SAMPLES
            or not environment.get("git_commit")
            or environment.get("git_dirty") is not False
            or not weight_rows
            or not activation_rows
            or manifest.get("missing_activation_layers") not in ([], ())
        ):
            continue
        weight_layers = {row.get("layer_name") for row in weight_rows}
        activation_layers = {row.get("layer_name") for row in activation_rows}
        if (
            weight_layers != activation_layers
            or any(row.get("tensor_kind") != "weight" for row in weight_rows)
            or any(
                row.get("tensor_kind") != "activation_input" for row in activation_rows
            )
        ):
            continue
        profiles.append(
            {
                "model": model,
                "family": MODEL_FAMILIES[model],
                "trace_dir": str(trace_dir),
                "source_training_samples": FORMAL_TRAIN_SAMPLES,
                "weight_layer_count": len(weight_layers),
                "activation_layer_count": len(activation_layers),
                "git_commit": str(environment["git_commit"]),
            }
        )
    return profiles


def aggregate_cases(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for row in rows:
        key = (
            str(row["model"]),
            str(row["method_id"]),
            str(row["noise_profile"]),
        )
        grouped.setdefault(key, []).append(row)

    aggregates = []
    for key, group in grouped.items():
        software_seeds = {int(row["software_seed"]) for row in group}
        first = group[0]
        exact_replicates = bool(
            software_seeds == REQUIRED_SOFTWARE_SEEDS
            and len(group) == len(REQUIRED_SOFTWARE_SEEDS)
            and all(
                row["hardware_seed_set"] == first["hardware_seed_set"] for row in group
            )
            and all(
                row["source_git_commit"] == first["source_git_commit"] for row in group
            )
            and all(
                row["evaluation_git_commit"] == first["evaluation_git_commit"]
                for row in group
            )
        )
        aggregates.append(
            {
                "model": key[0],
                "family": first["family"],
                "method_id": key[1],
                "noise_profile": key[2],
                "software_seed_count": len(software_seeds),
                "software_seed_set": ";".join(
                    str(seed) for seed in sorted(software_seeds)
                ),
                "hardware_evaluation_count": sum(
                    len(row["hardware_seed_set"]) for row in group
                ),
                "hardware_top1_mean": statistics.fmean(
                    float(row["hardware_top1_mean"]) for row in group
                ),
                "hardware_top1_worst": min(
                    float(row["hardware_top1_worst"]) for row in group
                ),
                "wrapped_module_ratio_min": min(
                    float(row["wrapped_module_ratio"]) for row in group
                ),
                "wrapped_mac_ratio_min": min(
                    float(row["wrapped_mac_ratio"]) for row in group
                ),
                "formal_replicates_complete": exact_replicates,
            }
        )
    return sorted(
        aggregates,
        key=lambda row: (
            str(row["model"]),
            str(row["method_id"]),
            str(row["noise_profile"]),
        ),
    )


def evaluate_claim_gates(
    aggregates: list[dict[str, object]],
    distribution_profiles: list[dict[str, object]],
) -> dict[str, object]:
    expected = {
        (model, method, profile)
        for model in MODEL_PATHS
        for method, profile in REQUIRED_PROTOCOLS
    }
    indexed: dict[tuple[str, str, str], list[dict[str, object]]] = {}
    for row in aggregates:
        key = (
            str(row["model"]),
            str(row["method_id"]),
            str(row["noise_profile"]),
        )
        if key in expected and row["formal_replicates_complete"]:
            indexed.setdefault(key, []).append(row)
    eligible = {key: rows[0] for key, rows in indexed.items() if len(rows) == 1}
    ambiguous = sorted(
        "::".join(key) for key, rows in indexed.items() if len(rows) != 1
    )
    missing = sorted("::".join(key) for key in expected if key not in eligible)
    matrix_complete = not missing and not ambiguous

    def mitigation_gain(models: tuple[str, ...]) -> bool:
        if not matrix_complete:
            return False
        return all(
            float(
                eligible[(model, "noise_aware_qat", "combined_aimc")][
                    "hardware_top1_mean"
                ]
            )
            > float(
                eligible[(model, "calibrated_ptq", "combined_aimc")][
                    "hardware_top1_mean"
                ]
            )
            for model in models
        )

    primary_gain = mitigation_gain(PRIMARY_MODELS)
    transfer_gain = mitigation_gain(TRANSFER_MODELS)
    distributions_by_model: dict[str, list[dict[str, object]]] = {}
    for profile in distribution_profiles:
        distributions_by_model.setdefault(str(profile["model"]), []).append(profile)
    distributions_complete = all(
        len(distributions_by_model.get(model, ())) == 1 for model in MODEL_PATHS
    )
    return {
        "required_case_rows": len(expected) * len(REQUIRED_SOFTWARE_SEEDS),
        "required_aggregate_rows": len(expected),
        "observed_required_aggregate_rows": len(eligible),
        "missing_cells": missing,
        "ambiguous_cells": ambiguous,
        "formal_matrix_complete": matrix_complete,
        "formal_distribution_profiles_complete": distributions_complete,
        "primary_mitigation_gain_gate": primary_gain,
        "transfer_mitigation_gain_gate": transfer_gain,
        "challenge_claim_ready": bool(
            matrix_complete
            and distributions_complete
            and primary_gain
            and transfer_gain
        ),
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = build_argparser().parse_args()
    rows = collect_cases(args.runs_dir)
    if not rows:
        raise SystemExit(f"no complete formal challenge cases in {args.runs_dir}")
    aggregates = aggregate_cases(rows)
    distribution_profiles = collect_distribution_profiles(args.runs_dir)
    gates = evaluate_claim_gates(aggregates, distribution_profiles)
    _write_csv(args.output_dir / "vision_cases.csv", rows)
    _write_csv(args.output_dir / "vision_summary.csv", aggregates)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "vision_summary.json").write_text(
        json.dumps(
            {
                "cases": rows,
                "aggregates": aggregates,
                "distribution_profiles": distribution_profiles,
                "claim_gates": gates,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        {
            "complete_cases": len(rows),
            "aggregate_rows": len(aggregates),
            "challenge_claim_ready": gates["challenge_claim_ready"],
            "output_dir": str(args.output_dir),
        }
    )


if __name__ == "__main__":
    main()
