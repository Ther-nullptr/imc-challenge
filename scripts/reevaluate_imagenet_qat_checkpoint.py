#!/usr/bin/env python
# ruff: noqa: E402
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, fields, replace
import gc
import json
from pathlib import Path
import statistics
import sys

import torch
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import run_imagenet_qat

from imc_challenge.datasets import ImageNetTxtDataset, sample_records, select_subset
from imc_challenge.evaluation import evaluate_classifier
from imc_challenge.instrumentation import coverage_profile
from imc_challenge.model_utils import resolve_device, resolve_path
from imc_challenge.qat import (
    DEFAULT_QAT_TARGET_TYPES,
    QATConfig,
    QATWrapper,
    adc_observer_summaries,
    disable_adc_observers,
    enable_adc_observers,
    reset_hardware_random_states,
    set_qat_config,
    wrap_qat_model,
)
from imc_challenge.trace import RunTrace, sha256_file


EVALUATION_REVISION = "vision_direct_hardware_seed_protocol_v3"


@dataclass(frozen=True)
class SourceRun:
    run_dir: Path
    config: dict
    metrics: dict[str, str]
    checkpoint_path: Path
    git_commit: str
    git_dirty: bool


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reevaluate a finalized full-data ImageNet QAT/PTQ checkpoint."
    )
    parser.add_argument("source_run", type=Path)
    parser.add_argument("--hardware-seeds", default="11,17,23,29,31")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "results/runs_formal_vision_reeval",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--deployment-adc-placement",
        choices=["physical_partial_sum"],
        default="physical_partial_sum",
        help="Formal reevaluation always executes the physical tile-level ADC graph.",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--record-adc-metrics", action="store_true")
    parser.add_argument("--adc-observer-max-samples", type=int, default=65_536)
    parser.add_argument(
        "--allow-pilot",
        action="store_true",
        help="Explicitly reevaluate the source subset; such output cannot pass formal aggregation.",
    )
    parser.add_argument(
        "--allow-dirty-source",
        action="store_true",
        help="Allow dirty source provenance only for an explicitly enabled pilot diagnostic.",
    )
    return parser


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_last_metric(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"no metrics rows in {path}")
    return rows[-1]


def load_source_run(
    path: str | Path,
    *,
    require_formal: bool = True,
    allow_dirty_pilot: bool = False,
) -> SourceRun:
    if require_formal and allow_dirty_pilot:
        raise ValueError("dirty source provenance is forbidden for formal reevaluation")
    run_dir = Path(path).expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"source run directory not found: {run_dir}")
    if not (run_dir / "artifact_manifest.json").is_file():
        raise ValueError(f"source run is not finalized: {run_dir}")
    required = ("config.json", "metrics.csv", "model_state.pt", "env.json")
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"source run is missing required files: {missing}")

    config = _read_json(run_dir / "config.json")
    source_env = _read_json(run_dir / "env.json")
    source_git_dirty = source_env.get("git_dirty") is not False
    if not source_env.get("git_commit") or (source_git_dirty and not allow_dirty_pilot):
        raise ValueError("formal checkpoint must come from a clean Git commit")
    if require_formal:
        if config.get("data_protocol") != "formal_full" or not config.get(
            "formal_full_data"
        ):
            raise ValueError("checkpoint reevaluation requires a formal full-data run")
        if config.get("train_limit") is not None or config.get("val_limit") is not None:
            raise ValueError(
                "formal checkpoint must use the complete train and validation sets"
            )
    elif config.get("data_protocol") not in {"formal_full", "pilot_or_diagnostic"}:
        raise ValueError("source checkpoint has an unknown data protocol")
    if config.get("mode") not in {"qat_finetune", "ptq_eval"}:
        raise ValueError("checkpoint reevaluation requires a QAT or PTQ vision run")
    if "effective_hardware_config" not in config:
        raise ValueError("source config has no effective_hardware_config")
    return SourceRun(
        run_dir=run_dir,
        config=config,
        metrics=_read_last_metric(run_dir / "metrics.csv"),
        checkpoint_path=run_dir / "model_state.pt",
        git_commit=str(source_env["git_commit"]),
        git_dirty=source_git_dirty,
    )


def reconstruct_qat_config(source_config: dict) -> QATConfig:
    payload = dict(source_config["effective_hardware_config"])
    known_fields = {field.name for field in fields(QATConfig)}
    unexpected = sorted(payload.keys() - known_fields)
    if unexpected:
        raise ValueError(f"unsupported QAT configuration fields: {unexpected}")
    if "raoq_a_shift_patterns" in payload:
        payload["raoq_a_shift_patterns"] = tuple(payload["raoq_a_shift_patterns"])
    config = QATConfig(**payload)
    if config.backend != "aimc":
        raise ValueError("source checkpoint is not an AIMC QAT run")
    return config


def deployment_qat_config(
    source_config: dict,
    *,
    adc_placement: str,
) -> QATConfig:
    if adc_placement != "physical_partial_sum":
        raise ValueError("formal deployment requires physical_partial_sum placement")
    return replace(
        reconstruct_qat_config(source_config),
        adc_placement="physical_partial_sum",
    )


def summarize_hardware_rows(rows: list[dict]) -> dict[str, float | int]:
    if not rows:
        raise ValueError("at least one hardware-seed row is required")

    def values(key: str) -> list[float]:
        return [float(row[key]) for row in rows]

    result: dict[str, float | int] = {"hardware_seed_count": len(rows)}
    for key in ("loss", "top1", "top5"):
        metric_values = values(key)
        result[f"hardware_{key}_mean"] = statistics.fmean(metric_values)
        result[f"hardware_{key}_std"] = (
            statistics.stdev(metric_values) if len(metric_values) > 1 else 0.0
        )
    result["hardware_loss_worst"] = max(values("loss"))
    result["hardware_top1_worst"] = min(values("top1"))
    result["hardware_top5_worst"] = min(values("top5"))
    return result


def control_gap_decomposition(
    *,
    base_full_precision: dict,
    adapted_full_precision: dict,
    adapted_clean_quant: dict,
    hardware_summary: dict,
) -> dict[str, float]:
    base_loss = float(base_full_precision["loss"])
    adapted_loss = float(adapted_full_precision["loss"])
    clean_loss = float(adapted_clean_quant["loss"])
    hardware_loss = float(hardware_summary["hardware_loss_mean"])
    adaptation_loss_delta = adapted_loss - base_loss
    operand_quant_loss_delta = clean_loss - adapted_loss
    graph_hardware_loss_delta = hardware_loss - clean_loss
    total_loss_delta = hardware_loss - base_loss

    base_top1 = float(base_full_precision["top1"])
    adapted_top1 = float(adapted_full_precision["top1"])
    clean_top1 = float(adapted_clean_quant["top1"])
    hardware_top1 = float(hardware_summary["hardware_top1_mean"])
    adaptation_top1_gap = base_top1 - adapted_top1
    operand_quant_top1_gap = adapted_top1 - clean_top1
    graph_hardware_top1_gap = clean_top1 - hardware_top1
    total_top1_gap = base_top1 - hardware_top1

    return {
        "adaptation_loss_delta": adaptation_loss_delta,
        "operand_quant_loss_delta": operand_quant_loss_delta,
        "graph_hardware_loss_delta": graph_hardware_loss_delta,
        "total_loss_delta_vs_base_fp": total_loss_delta,
        "loss_decomposition_residual": total_loss_delta
        - adaptation_loss_delta
        - operand_quant_loss_delta
        - graph_hardware_loss_delta,
        "adaptation_top1_gap": adaptation_top1_gap,
        "operand_quant_top1_gap": operand_quant_top1_gap,
        "graph_hardware_top1_gap": graph_hardware_top1_gap,
        "total_top1_gap_to_base_fp": total_top1_gap,
        "top1_decomposition_residual": total_top1_gap
        - adaptation_top1_gap
        - operand_quant_top1_gap
        - graph_hardware_top1_gap,
        "hardware_top1_gap_to_base_fp": total_top1_gap,
        "hardware_top1_gap_to_adapted_fp": adapted_top1 - hardware_top1,
    }


def main() -> None:
    args = build_argparser().parse_args()
    if args.allow_dirty_source and not args.allow_pilot:
        raise ValueError("--allow-dirty-source requires --allow-pilot")
    source = load_source_run(
        args.source_run,
        require_formal=not args.allow_pilot,
        allow_dirty_pilot=args.allow_dirty_source,
    )
    training_config = reconstruct_qat_config(source.config)
    primary_config = deployment_qat_config(
        source.config,
        adc_placement=args.deployment_adc_placement,
    )
    hardware_seeds = run_imagenet_qat.parse_int_list(args.hardware_seeds)
    if not hardware_seeds:
        raise ValueError("at least one hardware seed is required")
    if len(set(hardware_seeds)) != len(hardware_seeds):
        raise ValueError("hardware seeds must be unique")

    software_seed = int(source.config["seed"])
    torch.manual_seed(software_seed)
    device = resolve_device(args.device)
    model_path = resolve_path(source.config["model_path"])
    val_root = resolve_path(source.config["val_root"])
    val_label_file = resolve_path(source.config["val_label_file"])
    batch_size = args.batch_size or int(source.config["batch_size"])
    num_workers = (
        args.num_workers
        if args.num_workers is not None
        else int(source.config["num_workers"])
    )
    processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)

    def collate(raw_batch):
        images, labels, paths = zip(*raw_batch)
        inputs = processor(images=list(images), return_tensors="pt")
        return (
            inputs,
            torch.tensor(labels, dtype=torch.long),
            [str(path) for path in paths],
        )

    val_dataset = select_subset(
        ImageNetTxtDataset(val_root, val_label_file),
        source.config.get("val_limit") if args.allow_pilot else None,
        software_seed,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=lambda batch: batch,
        pin_memory=device.type == "cuda",
    )

    base_model = run_imagenet_qat.make_model(model_path, "pretrained").to(device)
    base_full_precision = evaluate_classifier(base_model, val_loader, device, collate)
    del base_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model = run_imagenet_qat.make_model(model_path, source.config["init"]).to(device)
    protected_patterns = run_imagenet_qat.parse_patterns(
        source.config.get("protect_layer_patterns", "")
    )
    wrap_qat_model(
        model,
        primary_config,
        exclude_name_patterns=protected_patterns,
    )
    state = torch.load(source.checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    for parameter in model.parameters():
        parameter.requires_grad = False

    profile_raw_batch = next(iter(val_loader))[:1]
    profile_inputs, _, _ = collate(profile_raw_batch)
    profile_inputs = {
        key: value.to(device, non_blocking=True)
        for key, value in profile_inputs.items()
    }
    coverage_details = coverage_profile(
        model,
        example_kwargs=profile_inputs,
        wrapper_types=(QATWrapper,),
        target_types=DEFAULT_QAT_TARGET_TYPES,
    )
    coverage = {
        key: value for key, value in coverage_details.items() if key != "layers"
    }

    set_qat_config(model, run_imagenet_qat.full_precision_qat_config(primary_config))
    adapted_full_precision = evaluate_classifier(model, val_loader, device, collate)
    set_qat_config(model, run_imagenet_qat.clean_qat_config(primary_config))
    adapted_clean_quant = evaluate_classifier(model, val_loader, device, collate)

    hardware_rows = []
    telemetry_rows = []
    for index, hardware_seed in enumerate(hardware_seeds):
        hardware_config = replace(primary_config, seed=hardware_seed)
        set_qat_config(model, hardware_config)
        reset_hardware_random_states(model)
        if args.record_adc_metrics and index == 0:
            enable_adc_observers(model, max_samples=args.adc_observer_max_samples)
        metrics = evaluate_classifier(model, val_loader, device, collate)
        hardware_rows.append({"hardware_seed": hardware_seed, **metrics})
        if args.record_adc_metrics and index == 0:
            telemetry_rows = adc_observer_summaries(model)
            disable_adc_observers(model)

    expected_samples = len(val_dataset)
    controls = (base_full_precision, adapted_full_precision, adapted_clean_quant)
    if any(int(metrics["num_samples"]) != expected_samples for metrics in controls):
        raise RuntimeError("a control did not evaluate the complete validation set")
    if any(int(row["num_samples"]) != expected_samples for row in hardware_rows):
        raise RuntimeError(
            "a hardware seed did not evaluate the complete validation set"
        )

    for row in hardware_rows:
        row["top1_delta_vs_base_fp"] = float(row["top1"]) - float(
            base_full_precision["top1"]
        )
        row["top1_delta_vs_adapted_fp"] = float(row["top1"]) - float(
            adapted_full_precision["top1"]
        )
        row["top1_delta_vs_clean_quant"] = float(row["top1"]) - float(
            adapted_clean_quant["top1"]
        )
    hardware_summary = summarize_hardware_rows(hardware_rows)
    gap_decomposition = control_gap_decomposition(
        base_full_precision=base_full_precision,
        adapted_full_precision=adapted_full_precision,
        adapted_clean_quant=adapted_clean_quant,
        hardware_summary=hardware_summary,
    )

    trace_config = dict(source.config)
    trace_config.update(
        {
            "results_dir": str(args.results_dir),
            "device": args.device,
            "device_resolved": str(device),
            "evaluation_only": True,
            "evaluation_revision": EVALUATION_REVISION,
            "reevaluation_scope": "pilot" if args.allow_pilot else "formal",
            "source_training_run": str(source.run_dir),
            "source_checkpoint_sha256": sha256_file(source.checkpoint_path),
            "source_git_commit": source.git_commit,
            "source_git_dirty": source.git_dirty,
            "training_adc_placement": training_config.adc_placement,
            "deployment_adc_placement": primary_config.adc_placement,
            "hardware_evaluation_seeds": list(hardware_seeds),
            "effective_hardware_config": asdict(primary_config),
            "record_adc_metrics": args.record_adc_metrics,
        }
    )
    trace = RunTrace.create(args.results_dir, "imagenet-qat-reeval", trace_config)
    trace.write_dataset_manifest(
        "imagenet-val-reevaluation",
        val_root,
        sample_records(val_dataset, max_samples=int(source.config["manifest_limit"])),
        total_samples=len(val_dataset),
    )
    trace.write_json(
        "source_provenance.json",
        {
            "source_training_run": str(source.run_dir),
            "source_checkpoint": str(source.checkpoint_path),
            "source_checkpoint_sha256": sha256_file(source.checkpoint_path),
            "source_git_commit": source.git_commit,
            "source_git_dirty": source.git_dirty,
            "evaluation_revision": EVALUATION_REVISION,
        },
    )
    trace.write_csv("coverage_layers.csv", coverage_details["layers"])
    trace.write_json("coverage_summary.json", coverage)
    trace.write_csv("hardware_seed_metrics.csv", hardware_rows)
    trace.write_json(
        "control_metrics.json",
        {
            "base_full_precision": base_full_precision,
            "adapted_full_precision": adapted_full_precision,
            "adapted_clean_quant": adapted_clean_quant,
        },
    )
    trace.write_json("gap_decomposition.json", gap_decomposition)
    if telemetry_rows:
        trace.write_csv(
            f"adc_layer_metrics_seed_{hardware_seeds[0]}.csv", telemetry_rows
        )

    trace.append_metric(
        {
            "source_epoch": int(float(source.metrics["epoch"])),
            "num_samples": len(val_dataset),
            **hardware_summary,
            **{
                f"base_full_precision_{key}": value
                for key, value in base_full_precision.items()
            },
            **{
                f"adapted_full_precision_{key}": value
                for key, value in adapted_full_precision.items()
            },
            **{
                f"adapted_clean_quant_{key}": value
                for key, value in adapted_clean_quant.items()
            },
            **gap_decomposition,
            **coverage,
        }
    )
    trace.finalize()
    print(
        {
            "run_dir": str(trace.run_dir),
            "hardware_seed_count": len(hardware_seeds),
            "hardware_top1_mean": hardware_summary["hardware_top1_mean"],
            "hardware_top1_worst": hardware_summary["hardware_top1_worst"],
            "base_full_precision_top1": base_full_precision["top1"],
        }
    )


if __name__ == "__main__":
    main()
