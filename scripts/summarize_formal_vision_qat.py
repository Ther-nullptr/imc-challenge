#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics


ROOT = Path(__file__).resolve().parents[1]
DIRECT_HARDWARE_EVALUATION_REVISION = "vision_direct_hardware_seed_protocol_v3"
REQUIRED_MODELS = ("ResNet-18", "DeiT-Small")
PRIMARY_MODELS = REQUIRED_MODELS
REQUIRED_METHODS = (
    "layer_output_qat",
    "vanilla_graph_qat",
    "raoq_g",
    "gec_qat",
)
REQUIRED_SOFTWARE_SEEDS = frozenset((0,))
REQUIRED_HARDWARE_SEEDS = frozenset((101,))
PRIMARY_METHOD_NONINFERIORITY_MARGIN = 0.5
_TRACE_TIMESTAMP = re.compile(r"(?:^|/)(\d{8}-\d{6})-[^/]+")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize complete ImageNet QAT reevaluations and claim gates."
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=ROOT / "results/paper/runs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/paper/formal",
    )
    return parser


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _read_single_metric(path: Path) -> dict[str, str]:
    rows = _read_rows(path)
    if len(rows) != 1:
        raise ValueError(f"expected one metrics row in {path}, found {len(rows)}")
    return rows[0]


def _summarize_adc_telemetry(path: Path) -> dict[str, object]:
    missing = {
        "adc_telemetry_complete": False,
        "adc_total_values": 0,
        "adc_total_saturated": 0,
        "adc_saturation_ratio": None,
        "conversion_weighted_layer_sqnr_db": None,
        "adc_top_saturated_layers": "",
    }
    if not path.is_file():
        return missing
    try:
        rows = _read_rows(path)
        parsed = [
            {
                "layer_name": str(row["layer_name"]),
                "num_values": int(float(row["num_values"])),
                "num_saturated": int(float(row["num_saturated"])),
                "saturation_ratio": float(row["saturation_ratio"]),
                "sqnr_db": float(row["sqnr_db"]),
            }
            for row in rows
            if str(row.get("layer_name", "")) != "__aggregate__"
        ]
    except (KeyError, TypeError, ValueError):
        return missing
    if not parsed or any(
        row["num_values"] <= 0
        or row["num_saturated"] < 0
        or row["num_saturated"] > row["num_values"]
        or not math.isfinite(row["saturation_ratio"])
        or not math.isfinite(row["sqnr_db"])
        for row in parsed
    ):
        return missing

    total_values = sum(int(row["num_values"]) for row in parsed)
    total_saturated = sum(int(row["num_saturated"]) for row in parsed)
    weighted_sqnr = (
        sum(int(row["num_values"]) * float(row["sqnr_db"]) for row in parsed)
        / total_values
    )
    most_saturated = sorted(
        parsed,
        key=lambda row: (-float(row["saturation_ratio"]), str(row["layer_name"])),
    )[:3]
    top_layers = ";".join(
        f"{row['layer_name']}:{float(row['saturation_ratio']):.6g}"
        for row in most_saturated
    )
    return {
        "adc_telemetry_complete": True,
        "adc_total_values": total_values,
        "adc_total_saturated": total_saturated,
        "adc_saturation_ratio": total_saturated / total_values,
        "conversion_weighted_layer_sqnr_db": weighted_sqnr,
        "adc_top_saturated_layers": top_layers,
    }


def _model_label(model_path: str) -> str:
    lower = model_path.lower()
    if "resnet-50" in lower or "resnet50" in lower:
        return "ResNet-50"
    if "resnet-18" in lower or "resnet18" in lower:
        return "ResNet-18"
    if "deit-small" in lower:
        return "DeiT-Small"
    if "deit-tiny" in lower:
        return "DeiT-Tiny"
    if "swin-tiny" in lower:
        return "Swin-Tiny"
    return Path(model_path).name or "unknown"


def _model_family(model_path: str) -> str:
    lower = model_path.lower()
    if "resnet" in lower:
        return "CNN"
    if "deit" in lower or "swin" in lower or "vit" in lower:
        return "ViT"
    return "unknown"


def collect_runs(runs_dir: Path) -> list[dict]:
    rows = []
    for metrics_path in sorted(runs_dir.rglob("metrics.csv")):
        run_dir = metrics_path.parent
        if not (run_dir / "artifact_manifest.json").is_file():
            continue
        hardware_path = run_dir / "hardware_seed_metrics.csv"
        if not hardware_path.is_file():
            continue
        config = _read_json(run_dir / "config.json")
        environment = _read_json(run_dir / "env.json")
        if config.get("data_protocol") != "formal_full":
            continue
        software_seed = int(config["seed"])
        if software_seed not in REQUIRED_SOFTWARE_SEEDS:
            continue
        metrics = _read_single_metric(metrics_path)
        hardware_rows = _read_rows(hardware_path)
        hardware_seeds = [int(row["hardware_seed"]) for row in hardware_rows]
        unique_hardware_seeds = set(hardware_seeds)
        hardware = config.get("effective_hardware_config") or {}
        num_samples = int(float(metrics["num_samples"]))
        full_validation = num_samples == 50_000 and all(
            int(float(row["num_samples"])) == 50_000 for row in hardware_rows
        )
        direct = bool(
            config.get("evaluation_only")
            and config.get("evaluation_revision") == DIRECT_HARDWARE_EVALUATION_REVISION
        )
        clean_git_provenance = bool(
            config.get("source_git_commit")
            and config.get("source_git_dirty") is False
            and environment.get("git_commit")
            and environment.get("git_dirty") is False
        )
        coverage = min(
            float(metrics["wrapped_module_ratio"]),
            float(metrics["wrapped_parameter_ratio"]),
            float(metrics["wrapped_mac_ratio"]),
        )
        adc_telemetry = _summarize_adc_telemetry(
            run_dir / "adc_layer_metrics_seed_101.csv"
        )
        base_top1 = float(metrics["base_full_precision_top1"])
        adapted_top1 = float(metrics["adapted_full_precision_top1"])
        clean_top1 = float(metrics["adapted_clean_quant_top1"])
        hardware_mean = float(metrics["hardware_top1_mean"])
        hardware_worst = float(metrics["hardware_top1_worst"])
        adaptation_top1_gap = base_top1 - adapted_top1
        operand_quant_top1_gap = adapted_top1 - clean_top1
        graph_hardware_top1_gap = clean_top1 - hardware_mean
        model_path = str(config.get("model_path", ""))
        model = _model_label(model_path)
        if model not in REQUIRED_MODELS:
            continue
        candidate = bool(
            config.get("formal_full_data")
            and full_validation
            and direct
            and clean_git_provenance
            and unique_hardware_seeds == REQUIRED_HARDWARE_SEEDS
            and len(unique_hardware_seeds) == len(hardware_seeds)
            and coverage >= 1.0 - 1.0e-12
            and adc_telemetry["adc_telemetry_complete"]
            and adaptation_top1_gap <= 0.5
            and operand_quant_top1_gap <= 0.5
            and graph_hardware_top1_gap <= 0.5
            and hardware_mean >= base_top1 - 0.5
        )
        rows.append(
            {
                "run_name": str(run_dir.relative_to(runs_dir)),
                "run_dir": str(run_dir),
                "source_training_run": config.get("source_training_run", ""),
                "model": model,
                "family": _model_family(model_path),
                "model_path": model_path,
                "method_id": config.get("method_id", "unspecified"),
                "software_seed": software_seed,
                "aimc_datapath": hardware.get("aimc_datapath", ""),
                "input_bits": int(hardware.get("input_bits", 0)),
                "weight_bits": int(hardware.get("weight_bits", 0)),
                "adc_bits": int(hardware["adc_bits"])
                if hardware.get("adc_bits") is not None
                else None,
                "tile_rows": int(hardware.get("tile_rows", 0)),
                "num_samples": num_samples,
                "full_validation": full_validation,
                "direct_hardware_evaluation": direct,
                "source_git_commit": config.get("source_git_commit", ""),
                "evaluation_git_commit": environment.get("git_commit", ""),
                "clean_git_provenance": clean_git_provenance,
                "hardware_seed_count": len(unique_hardware_seeds),
                "hardware_seed_set": tuple(sorted(unique_hardware_seeds)),
                "base_full_precision_top1": base_top1,
                "adapted_full_precision_top1": adapted_top1,
                "adapted_clean_quant_top1": clean_top1,
                "hardware_top1_mean": hardware_mean,
                "hardware_top1_std": float(metrics["hardware_top1_std"]),
                "hardware_top1_worst": hardware_worst,
                "hardware_top5_mean": float(metrics["hardware_top5_mean"]),
                "hardware_loss_mean": float(metrics["hardware_loss_mean"]),
                "adaptation_top1_gap": adaptation_top1_gap,
                "operand_quant_top1_gap": operand_quant_top1_gap,
                "graph_hardware_top1_gap": graph_hardware_top1_gap,
                "total_top1_gap_to_base_fp": base_top1 - hardware_mean,
                "wrapped_module_ratio": float(metrics["wrapped_module_ratio"]),
                "wrapped_parameter_ratio": float(metrics["wrapped_parameter_ratio"]),
                "wrapped_mac_ratio": float(metrics["wrapped_mac_ratio"]),
                "near_baseline_candidate": candidate,
                **adc_telemetry,
                "hardware_rows": hardware_rows,
            }
        )
    return rows


def _select_latest_reruns(
    rows: list[dict],
) -> tuple[list[dict], int, bool]:
    by_seed: dict[int, list[dict]] = {}
    for row in rows:
        by_seed.setdefault(int(row["software_seed"]), []).append(row)

    selected = []
    ambiguous = False
    for seed_rows in by_seed.values():
        if len(seed_rows) == 1:
            selected.append(seed_rows[0])
            continue
        timestamped = [
            (matches[-1], row)
            for row in seed_rows
            if (matches := _TRACE_TIMESTAMP.findall(str(row["run_name"])))
        ]
        if not timestamped:
            ambiguous = True
            selected.append(min(seed_rows, key=lambda row: str(row["run_name"])))
            continue
        newest_timestamp = max(timestamp for timestamp, _row in timestamped)
        newest = [
            row for timestamp, row in timestamped if timestamp == newest_timestamp
        ]
        if len(newest) != 1:
            ambiguous = True
        selected.append(min(newest, key=lambda row: str(row["run_name"])))
    selected.sort(key=lambda row: (int(row["software_seed"]), str(row["run_name"])))
    return selected, len(rows) - len(selected), ambiguous


def aggregate_runs(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (
            row["model_path"],
            row["method_id"],
            row["aimc_datapath"],
            row["input_bits"],
            row["weight_bits"],
            row["adc_bits"],
            row["tile_rows"],
        )
        grouped.setdefault(key, []).append(row)

    aggregates = []
    for all_group_rows in grouped.values():
        group_rows, superseded_run_count, selection_ambiguous = _select_latest_reruns(
            all_group_rows
        )
        software_seeds = {row["software_seed"] for row in group_rows}
        hardware_top1 = [
            float(hardware_row["top1"])
            for row in group_rows
            for hardware_row in row["hardware_rows"]
        ]
        base_top1 = statistics.fmean(
            row["base_full_precision_top1"] for row in group_rows
        )
        hardware_mean = statistics.fmean(hardware_top1)
        hardware_worst = min(hardware_top1)
        candidate = bool(
            all(row["near_baseline_candidate"] for row in group_rows)
            and hardware_mean >= base_top1 - 0.5
        )
        first = group_rows[0]
        unique_software_runs = len(software_seeds) == len(group_rows)
        consistent_hardware_seed_set = all(
            row["hardware_seed_set"] == first["hardware_seed_set"] for row in group_rows
        )
        consistent_source_commit = all(
            row["source_git_commit"] == first["source_git_commit"] for row in group_rows
        )
        consistent_evaluation_commit = all(
            row["evaluation_git_commit"] == first["evaluation_git_commit"]
            for row in group_rows
        )
        adc_telemetry_complete = all(
            row["adc_telemetry_complete"] for row in group_rows
        )
        adc_total_values = sum(int(row["adc_total_values"]) for row in group_rows)
        adc_total_saturated = sum(int(row["adc_total_saturated"]) for row in group_rows)
        conversion_weighted_layer_sqnr_db = (
            sum(
                int(row["adc_total_values"])
                * float(row["conversion_weighted_layer_sqnr_db"])
                for row in group_rows
            )
            / adc_total_values
            if adc_telemetry_complete and adc_total_values
            else None
        )
        seed_requirement = (
            software_seeds == REQUIRED_SOFTWARE_SEEDS
            and unique_software_runs
            and consistent_hardware_seed_set
            and consistent_source_commit
            and consistent_evaluation_commit
            and all(row["hardware_seed_count"] == 1 for row in group_rows)
            and not selection_ambiguous
        )
        aggregates.append(
            {
                "model": first["model"],
                "family": first["family"],
                "model_path": first["model_path"],
                "method_id": first["method_id"],
                "aimc_datapath": first["aimc_datapath"],
                "input_bits": first["input_bits"],
                "weight_bits": first["weight_bits"],
                "adc_bits": first["adc_bits"],
                "tile_rows": first["tile_rows"],
                "software_seed_count": len(software_seeds),
                "software_seed_set": ";".join(
                    str(seed) for seed in sorted(software_seeds)
                ),
                "selected_run_names": ";".join(
                    str(row["run_name"]) for row in group_rows
                ),
                "superseded_run_count": superseded_run_count,
                "canonical_run_selection_ambiguous": selection_ambiguous,
                "hardware_evaluation_count": len(hardware_top1),
                "hardware_seed_set": ";".join(
                    str(seed) for seed in first["hardware_seed_set"]
                ),
                "source_git_commit": first["source_git_commit"],
                "evaluation_git_commit": first["evaluation_git_commit"],
                "base_full_precision_top1_mean": base_top1,
                "adapted_full_precision_top1_mean": statistics.fmean(
                    row["adapted_full_precision_top1"] for row in group_rows
                ),
                "adapted_clean_quant_top1_mean": statistics.fmean(
                    row["adapted_clean_quant_top1"] for row in group_rows
                ),
                "hardware_top1_mean": hardware_mean,
                "hardware_top1_std": statistics.stdev(hardware_top1)
                if len(hardware_top1) > 1
                else 0.0,
                "hardware_top1_worst": hardware_worst,
                "hardware_top1_gap_to_base_fp": base_top1 - hardware_mean,
                "adaptation_top1_gap_mean": statistics.fmean(
                    row["adaptation_top1_gap"] for row in group_rows
                ),
                "operand_quant_top1_gap_mean": statistics.fmean(
                    row["operand_quant_top1_gap"] for row in group_rows
                ),
                "graph_hardware_top1_gap_mean": statistics.fmean(
                    row["graph_hardware_top1_gap"] for row in group_rows
                ),
                "wrapped_module_ratio_min": min(
                    row["wrapped_module_ratio"] for row in group_rows
                ),
                "wrapped_parameter_ratio_min": min(
                    row["wrapped_parameter_ratio"] for row in group_rows
                ),
                "wrapped_mac_ratio_min": min(
                    row["wrapped_mac_ratio"] for row in group_rows
                ),
                "adc_telemetry_complete": adc_telemetry_complete,
                "adc_total_values": adc_total_values,
                "adc_total_saturated": adc_total_saturated,
                "adc_saturation_ratio": (
                    adc_total_saturated / adc_total_values
                    if adc_telemetry_complete and adc_total_values
                    else None
                ),
                "conversion_weighted_layer_sqnr_db": (
                    conversion_weighted_layer_sqnr_db
                ),
                "adc_top_saturated_layers": first["adc_top_saturated_layers"],
                "all_runs_full_validation": all(
                    row["full_validation"] for row in group_rows
                ),
                "all_runs_direct_hardware_evaluation": all(
                    row["direct_hardware_evaluation"] for row in group_rows
                ),
                "all_runs_clean_git_provenance": all(
                    row["clean_git_provenance"] for row in group_rows
                ),
                "near_baseline_candidate": candidate,
                "unique_software_seed_runs": unique_software_runs,
                "consistent_hardware_seed_set": consistent_hardware_seed_set,
                "consistent_source_commit": consistent_source_commit,
                "consistent_evaluation_commit": consistent_evaluation_commit,
                "seed_requirement_met": seed_requirement,
                "formal_claim_ready": bool(candidate and seed_requirement),
            }
        )
    return sorted(
        aggregates,
        key=lambda row: (
            row["aimc_datapath"],
            row["model"],
            row["method_id"],
            row["adc_bits"] or 0,
        ),
    )


def _eligible_formal_aggregate(row: dict) -> bool:
    return bool(
        row["aimc_datapath"] == "generic_tile"
        and row["input_bits"] == 8
        and row["weight_bits"] == 8
        and row["adc_bits"] == 6
        and row["tile_rows"] == 128
        and row["all_runs_full_validation"]
        and row["all_runs_direct_hardware_evaluation"]
        and row["all_runs_clean_git_provenance"]
        and row["wrapped_module_ratio_min"] >= 1.0 - 1.0e-12
        and row["wrapped_mac_ratio_min"] >= 1.0 - 1.0e-12
        and row["adc_telemetry_complete"]
        and row["seed_requirement_met"]
        and not row["canonical_run_selection_ambiguous"]
    )


def evaluate_claim_gates(aggregates: list[dict]) -> dict[str, object]:
    expected_cells = {
        (model, method) for model in REQUIRED_MODELS for method in REQUIRED_METHODS
    }
    indexed: dict[tuple[str, str], list[dict]] = {}
    for row in aggregates:
        key = (str(row["model"]), str(row["method_id"]))
        if key in expected_cells:
            indexed.setdefault(key, []).append(row)

    eligible: dict[tuple[str, str], dict] = {}
    ambiguous_cells = []
    for key, rows in indexed.items():
        valid = [row for row in rows if _eligible_formal_aggregate(row)]
        if len(valid) == 1:
            eligible[key] = valid[0]
        elif len(valid) > 1:
            ambiguous_cells.append(f"{key[0]}::{key[1]}")

    missing_cells = sorted(
        f"{model}::{method}"
        for model, method in expected_cells
        if (model, method) not in eligible
    )
    formal_matrix_complete = not missing_cells and not ambiguous_cells

    primary_method_gain = formal_matrix_complete
    primary_method_noninferiority = formal_matrix_complete
    primary_full_precision = formal_matrix_complete
    if formal_matrix_complete:
        for model in PRIMARY_MODELS:
            proposed = eligible[(model, "gec_qat")]
            proposed_top1 = float(proposed["hardware_top1_mean"])
            baseline_top1 = [
                float(eligible[(model, baseline)]["hardware_top1_mean"])
                for baseline in ("vanilla_graph_qat", "raoq_g")
            ]
            primary_method_gain = primary_method_gain and all(
                proposed_top1 > score for score in baseline_top1
            )
            primary_method_noninferiority = (
                primary_method_noninferiority
                and proposed_top1
                >= max(baseline_top1) - PRIMARY_METHOD_NONINFERIORITY_MARGIN
            )
            primary_full_precision = primary_full_precision and bool(
                proposed["formal_claim_ready"]
            )

    architecture_pair_complete = formal_matrix_complete
    paper_claim_ready = bool(
        formal_matrix_complete
        and primary_method_noninferiority
        and primary_full_precision
        and architecture_pair_complete
    )
    return {
        "required_aggregate_rows": len(expected_cells),
        "observed_required_aggregate_rows": len(eligible),
        "missing_cells": missing_cells,
        "ambiguous_cells": sorted(ambiguous_cells),
        "formal_matrix_complete": formal_matrix_complete,
        "primary_method_gain_gate": primary_method_gain,
        "primary_method_noninferiority_gate": primary_method_noninferiority,
        "primary_full_precision_gate": primary_full_precision,
        "architecture_pair_complete": architecture_pair_complete,
        "paper_claim_ready": paper_claim_ready,
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = build_argparser().parse_args()
    rows = collect_runs(args.runs_dir)
    if not rows:
        raise SystemExit(f"no completed formal vision reevaluations in {args.runs_dir}")
    aggregates = aggregate_runs(rows)
    serializable_rows = [
        {key: value for key, value in row.items() if key != "hardware_rows"}
        for row in rows
    ]
    claim_gates = evaluate_claim_gates(aggregates)
    _write_csv(args.output_dir / "vision_runs.csv", serializable_rows)
    _write_csv(args.output_dir / "vision_summary.csv", aggregates)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "vision_summary.json").write_text(
        json.dumps(
            {
                "runs": serializable_rows,
                "aggregates": aggregates,
                "claim_gates": claim_gates,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        {
            "completed_runs": len(rows),
            "aggregate_rows": len(aggregates),
            "paper_claim_ready": claim_gates["paper_claim_ready"],
            "output_dir": str(args.output_dir),
        }
    )


if __name__ == "__main__":
    main()
