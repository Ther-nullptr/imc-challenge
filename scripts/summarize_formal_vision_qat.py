#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
DIRECT_HARDWARE_EVALUATION_REVISION = "vision_direct_hardware_seed_protocol_v3"
REQUIRED_MODELS = ("ResNet-50", "DeiT-Small", "ResNet-18", "Swin-Tiny")
PRIMARY_MODELS = ("ResNet-50", "DeiT-Small")
TRANSFER_MODELS = ("ResNet-18", "Swin-Tiny")
REQUIRED_METHODS = (
    "layer_output_qat",
    "vanilla_graph_qat",
    "raoq_g",
    "gec_qat",
)
REQUIRED_SOFTWARE_SEEDS = frozenset((0, 1, 2))
REQUIRED_HARDWARE_SEEDS = frozenset((101,))
PRIMARY_METHOD_NONINFERIORITY_MARGIN = 0.5


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize complete ImageNet QAT reevaluations and claim gates."
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=ROOT / "results/runs_formal_vision_reeval",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/formal")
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
        base_top1 = float(metrics["base_full_precision_top1"])
        adapted_top1 = float(metrics["adapted_full_precision_top1"])
        clean_top1 = float(metrics["adapted_clean_quant_top1"])
        hardware_mean = float(metrics["hardware_top1_mean"])
        hardware_worst = float(metrics["hardware_top1_worst"])
        adaptation_top1_gap = base_top1 - adapted_top1
        operand_quant_top1_gap = adapted_top1 - clean_top1
        graph_hardware_top1_gap = clean_top1 - hardware_mean
        candidate = bool(
            config.get("formal_full_data")
            and full_validation
            and direct
            and clean_git_provenance
            and unique_hardware_seeds == REQUIRED_HARDWARE_SEEDS
            and len(unique_hardware_seeds) == len(hardware_seeds)
            and coverage >= 1.0 - 1.0e-12
            and adaptation_top1_gap <= 0.5
            and operand_quant_top1_gap <= 0.5
            and graph_hardware_top1_gap <= 0.5
            and hardware_mean >= base_top1 - 0.5
        )
        model_path = str(config.get("model_path", ""))
        rows.append(
            {
                "run_name": str(run_dir.relative_to(runs_dir)),
                "run_dir": str(run_dir),
                "source_training_run": config.get("source_training_run", ""),
                "model": _model_label(model_path),
                "family": _model_family(model_path),
                "model_path": model_path,
                "method_id": config.get("method_id", "unspecified"),
                "software_seed": int(config["seed"]),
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
                "hardware_rows": hardware_rows,
            }
        )
    return rows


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
    for group_rows in grouped.values():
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
        seed_requirement = (
            software_seeds == REQUIRED_SOFTWARE_SEEDS
            and unique_software_runs
            and consistent_hardware_seed_set
            and consistent_source_commit
            and consistent_evaluation_commit
            and all(row["hardware_seed_count"] == 1 for row in group_rows)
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
        and row["seed_requirement_met"]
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

    transfer_complete = all(
        (model, method) in eligible
        for model in TRANSFER_MODELS
        for method in REQUIRED_METHODS
    )
    paper_claim_ready = bool(
        formal_matrix_complete
        and primary_method_noninferiority
        and primary_full_precision
        and transfer_complete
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
        "transfer_matrix_complete": transfer_complete,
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
