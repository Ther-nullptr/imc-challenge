#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
DIRECT_HARDWARE_EVALUATION_REVISION = "direct_no_grad_hardware_v2"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize completed full-data LLM QAT runs and claim gates."
    )
    parser.add_argument(
        "--runs-dir", type=Path, default=ROOT / "results/runs_formal_reeval"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/formal")
    return parser


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_metric(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f"expected one metrics row in {path}, found {len(rows)}")
    return rows[0]


def _float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _int(row: dict[str, str], key: str) -> int:
    return int(float(row[key]))


def _model_label(model_path: str) -> str:
    lower = model_path.lower()
    if "tinyllama" in lower:
        return "TinyLlama-1.1B"
    if "qwen2.5-3b" in lower:
        return "Qwen2.5-3B-Instruct"
    if "gemma-2b" in lower:
        return "Gemma-2B"
    return Path(model_path).name or "unknown"


def collect_runs(runs_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for metrics_path in sorted(runs_dir.glob("*/metrics.csv")):
        run_dir = metrics_path.parent
        if not (run_dir / "artifact_manifest.json").is_file():
            continue
        config = _read_json(run_dir / "config.json")
        if config.get("data_protocol") != "formal_full":
            continue
        metrics = _read_metric(metrics_path)
        hardware = config.get("effective_hardware_config") or {}
        datapath = hardware.get("aimc_datapath", config.get("aimc_datapath", ""))
        hardware_nll = _float(metrics, "hardware_nll")
        hardware_ppl = _float(metrics, "hardware_ppl")
        adapted_fp_nll = _float(metrics, "adapted_full_precision_nll")
        adapted_fp_ppl = _float(metrics, "adapted_full_precision_ppl")
        base_fp_nll = _float(metrics, "base_full_precision_nll")
        base_fp_ppl = _float(metrics, "base_full_precision_ppl")
        matched_fp_nll_delta = hardware_nll - adapted_fp_nll
        matched_fp_ppl_ratio = hardware_ppl / adapted_fp_ppl
        base_preservation_nll_delta = adapted_fp_nll - base_fp_nll
        base_preservation_ppl_ratio = adapted_fp_ppl / base_fp_ppl
        base_preservation_gate = bool(
            base_preservation_nll_delta <= 0.02
            or base_preservation_ppl_ratio <= 1.02
        )
        module_coverage = _float(metrics, "wrapped_module_ratio")
        parameter_coverage = _float(metrics, "wrapped_parameter_ratio")
        mac_coverage = _float(metrics, "wrapped_mac_ratio")
        full_data_protocol = bool(
            config.get("formal_full_data")
            and int(config.get("max_train_tokens", -1)) == 0
            and int(config.get("max_eval_tokens", -1)) == 0
        )
        direct_hardware_evaluation = bool(
            config.get("evaluation_only")
            and config.get("evaluation_revision")
            == DIRECT_HARDWARE_EVALUATION_REVISION
        )
        eval_ok = all(
            metrics.get(key) == "ok"
            for key in (
                "hardware_eval_status",
                "adapted_clean_quant_eval_status",
                "adapted_full_precision_eval_status",
                "base_full_precision_eval_status",
            )
        )
        near_baseline_candidate = bool(
            full_data_protocol
            and direct_hardware_evaluation
            and base_preservation_gate
            and eval_ok
            and module_coverage >= 0.99
            and parameter_coverage >= 0.99
            and mac_coverage >= 0.99
            and (matched_fp_nll_delta <= 0.02 or matched_fp_ppl_ratio <= 1.02)
        )
        adc_bits = hardware.get("adc_bits", config.get("adc_bits"))
        rows.append(
            {
                "run_name": run_dir.name,
                "run_dir": str(run_dir),
                "model": _model_label(str(config.get("model_path", ""))),
                "model_path": config.get("model_path", ""),
                "seed": int(config["seed"]),
                "data_protocol": config["data_protocol"],
                "full_data_protocol": full_data_protocol,
                "evaluation_revision": config.get("evaluation_revision", ""),
                "direct_hardware_evaluation": direct_hardware_evaluation,
                "source_training_run": config.get("source_training_run", ""),
                "aimc_datapath": datapath,
                "adc_semantics": config.get("adc_semantics", ""),
                "input_bits": int(
                    hardware.get("input_bits", config.get("activation_bits", 0))
                ),
                "weight_bits": int(
                    hardware.get("weight_bits", config.get("weight_bits", 0))
                ),
                "adc_bits": int(adc_bits) if adc_bits is not None else None,
                "tile_rows": int(hardware.get("tile_rows", config.get("tile_rows", 0))),
                "bpbs_full_scale_rows": hardware.get(
                    "bpbs_full_scale_rows", config.get("bpbs_full_scale_rows")
                ),
                "counterfactual_low_bit_adc": bool(
                    datapath == "jia_bpbs" and adc_bits is not None and adc_bits != 8
                ),
                "prototype_physical_adc_bits": 8 if datapath == "jia_bpbs" else None,
                "train_tokens": _int(metrics, "train_tokens"),
                "validation_tokens": _int(metrics, "validation_tokens"),
                "test_tokens": _int(metrics, "test_tokens_loaded"),
                "hardware_eval_status": metrics.get("hardware_eval_status", ""),
                "hardware_nll": hardware_nll,
                "hardware_ppl": hardware_ppl,
                "adapted_clean_quant_nll": _float(metrics, "adapted_clean_quant_nll"),
                "adapted_clean_quant_ppl": _float(metrics, "adapted_clean_quant_ppl"),
                "adapted_full_precision_nll": adapted_fp_nll,
                "adapted_full_precision_ppl": adapted_fp_ppl,
                "base_full_precision_nll": _float(metrics, "base_full_precision_nll"),
                "base_full_precision_ppl": _float(metrics, "base_full_precision_ppl"),
                "matched_fp_nll_delta": matched_fp_nll_delta,
                "matched_fp_ppl_ratio": matched_fp_ppl_ratio,
                "base_preservation_nll_delta": base_preservation_nll_delta,
                "base_preservation_ppl_ratio": base_preservation_ppl_ratio,
                "base_preservation_gate": base_preservation_gate,
                "adc_off_nll_delta": hardware_nll
                - _float(metrics, "adapted_clean_quant_nll"),
                "wrapped_module_ratio": module_coverage,
                "wrapped_parameter_ratio": parameter_coverage,
                "wrapped_mac_ratio": mac_coverage,
                "near_baseline_candidate": near_baseline_candidate,
            }
        )
    return rows


def _mean(rows: list[dict], key: str) -> float:
    return statistics.mean(float(row[key]) for row in rows)


def _stdev(rows: list[dict], key: str) -> float:
    values = [float(row[key]) for row in rows]
    return statistics.stdev(values) if len(values) > 1 else 0.0


def aggregate_runs(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    keys = (
        "model",
        "model_path",
        "aimc_datapath",
        "adc_semantics",
        "input_bits",
        "weight_bits",
        "adc_bits",
        "tile_rows",
        "bpbs_full_scale_rows",
    )
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)

    aggregates = []
    ordered_groups = sorted(
        groups.items(),
        key=lambda item: tuple(
            "" if value is None else str(value) for value in item[0]
        ),
    )
    for group_key, group_rows in ordered_groups:
        identity = dict(zip(keys, group_key, strict=True))
        seed_count = len({int(row["seed"]) for row in group_rows})
        all_pass = all(bool(row["near_baseline_candidate"]) for row in group_rows)
        aggregates.append(
            {
                **identity,
                "run_count": len(group_rows),
                "seed_count": seed_count,
                "seeds": ";".join(str(row["seed"]) for row in group_rows),
                "train_tokens_min": min(row["train_tokens"] for row in group_rows),
                "validation_tokens_min": min(
                    row["validation_tokens"] for row in group_rows
                ),
                "test_tokens_min": min(row["test_tokens"] for row in group_rows),
                "hardware_ppl_mean": _mean(group_rows, "hardware_ppl"),
                "hardware_ppl_std": _stdev(group_rows, "hardware_ppl"),
                "adapted_full_precision_ppl_mean": _mean(
                    group_rows, "adapted_full_precision_ppl"
                ),
                "adapted_clean_quant_ppl_mean": _mean(
                    group_rows, "adapted_clean_quant_ppl"
                ),
                "base_full_precision_ppl_mean": _mean(
                    group_rows, "base_full_precision_ppl"
                ),
                "matched_fp_nll_delta_mean": _mean(group_rows, "matched_fp_nll_delta"),
                "matched_fp_nll_delta_worst": max(
                    row["matched_fp_nll_delta"] for row in group_rows
                ),
                "matched_fp_ppl_ratio_mean": _mean(group_rows, "matched_fp_ppl_ratio"),
                "matched_fp_ppl_ratio_worst": max(
                    row["matched_fp_ppl_ratio"] for row in group_rows
                ),
                "base_preservation_nll_delta_worst": max(
                    row["base_preservation_nll_delta"] for row in group_rows
                ),
                "base_preservation_ppl_ratio_worst": max(
                    row["base_preservation_ppl_ratio"] for row in group_rows
                ),
                "all_runs_pass_base_preservation_gate": all(
                    row["base_preservation_gate"] for row in group_rows
                ),
                "wrapped_mac_ratio_min": min(
                    row["wrapped_mac_ratio"] for row in group_rows
                ),
                "wrapped_module_ratio_min": min(
                    row["wrapped_module_ratio"] for row in group_rows
                ),
                "wrapped_parameter_ratio_min": min(
                    row["wrapped_parameter_ratio"] for row in group_rows
                ),
                "all_runs_pass_candidate_gate": all_pass,
                "all_runs_use_direct_hardware_evaluation": all(
                    row["direct_hardware_evaluation"] for row in group_rows
                ),
                "three_seed_requirement_met": seed_count >= 3,
                "formal_claim_ready": bool(seed_count >= 3 and all_pass),
                "counterfactual_low_bit_adc": all(
                    row["counterfactual_low_bit_adc"] for row in group_rows
                ),
                "prototype_physical_adc_bits": group_rows[0][
                    "prototype_physical_adc_bits"
                ],
            }
        )
    return aggregates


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
        raise SystemExit(f"no completed formal LLM QAT runs in {args.runs_dir}")
    aggregates = aggregate_runs(rows)
    _write_csv(args.output_dir / "llm_runs.csv", rows)
    _write_csv(args.output_dir / "llm_summary.csv", aggregates)
    (args.output_dir / "llm_summary.json").write_text(
        json.dumps({"runs": rows, "aggregates": aggregates}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        {
            "completed_runs": len(rows),
            "aggregate_rows": len(aggregates),
            "output_dir": str(args.output_dir),
        }
    )


if __name__ == "__main__":
    main()
