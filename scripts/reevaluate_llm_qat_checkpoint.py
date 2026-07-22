#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, fields
import gc
import json
from pathlib import Path
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import run_llm_ppl
import run_llm_qat

from imc_challenge.instrumentation import coverage_profile
from imc_challenge.model_utils import resolve_device, resolve_path
from imc_challenge.qat import (
    DEFAULT_QAT_TARGET_TYPES,
    QATConfig,
    QATLoRALinear,
    QATWrapper,
    adc_observer_summaries,
    enable_adc_observers,
    merge_qat_lora_adapters,
    reset_hardware_random_states,
    set_qat_config,
    unwrap_qat_model,
    wrap_qat_lora_adapters,
    wrap_qat_model,
)
from imc_challenge.trace import RunTrace, sha256_file


EVALUATION_REVISION = "direct_no_grad_hardware_v2"


@dataclass(frozen=True)
class SourceRun:
    run_dir: Path
    config: dict
    metrics: dict[str, str]
    adapter_path: Path
    gain_shifts: dict[str, int]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reevaluate a finalized full-data LLM QAT adapter checkpoint."
    )
    parser.add_argument("source_run", type=Path)
    parser.add_argument(
        "--results-dir", type=Path, default=ROOT / "results/runs_formal_reeval"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--record-adc-metrics", action="store_true")
    parser.add_argument("--adc-observer-max-samples", type=int, default=65_536)
    return parser


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_single_metric(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f"expected one metrics row in {path}, found {len(rows)}")
    return rows[0]


def load_source_run(path: str | Path) -> SourceRun:
    run_dir = Path(path).expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"source run directory not found: {run_dir}")
    if not (run_dir / "artifact_manifest.json").is_file():
        raise ValueError(f"source run is not finalized: {run_dir}")
    required = ("config.json", "metrics.csv", "adapter_state.pt")
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"source run is missing required files: {missing}")

    config = _read_json(run_dir / "config.json")
    if config.get("data_protocol") != "formal_full":
        raise ValueError("checkpoint reevaluation requires data_protocol=formal_full")
    if not config.get("formal_full_data"):
        raise ValueError("checkpoint reevaluation requires formal_full_data=true")
    if int(config.get("max_train_tokens", -1)) != 0 or int(
        config.get("max_eval_tokens", -1)
    ) != 0:
        raise ValueError("formal checkpoint must use the complete train/eval corpora")
    if "effective_hardware_config" not in config:
        raise ValueError("source config has no effective_hardware_config")

    gain_shift_path = run_dir / "adc_gain_shifts.json"
    gain_shifts = _read_json(gain_shift_path) if gain_shift_path.is_file() else {}
    return SourceRun(
        run_dir=run_dir,
        config=config,
        metrics=_read_single_metric(run_dir / "metrics.csv"),
        adapter_path=run_dir / "adapter_state.pt",
        gain_shifts={str(name): int(value) for name, value in gain_shifts.items()},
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
    if config.aimc_datapath == "jia_bpbs" and (
        config.adc_clip is not None or config.adc_step is not None
    ):
        raise ValueError("Jia BPBS must use unsigned count ADC semantics")
    return config


def apply_adc_gain_shifts(model: torch.nn.Module, shifts: dict[str, int]) -> int:
    wrappers = {
        module.layer_name: module
        for module in model.modules()
        if isinstance(module, QATWrapper)
    }
    unknown = sorted(shifts.keys() - wrappers.keys())
    if unknown:
        raise ValueError(f"ADC gain-shift layers not found in replay model: {unknown}")
    for layer_name, gain_shift in shifts.items():
        wrappers[layer_name].set_adc_gain_shift(gain_shift)
    return len(shifts)


def _int_metric(metrics: dict[str, str], key: str) -> int:
    return int(float(metrics[key]))


def _evaluate(
    model: torch.nn.Module,
    test_tensor: torch.Tensor,
    source_config: dict,
) -> tuple[dict[str, float | int | str], list[dict[str, float | int | bool]]]:
    return run_llm_ppl.perplexity(
        model,
        test_tensor,
        int(source_config["chunk_size"]),
        trim_fraction=float(source_config["trim_fraction"]),
        outlier_iqr_multiplier=float(source_config["outlier_iqr_multiplier"]),
    )


def main() -> None:
    args = build_argparser().parse_args()
    source = load_source_run(args.source_run)
    primary_config = reconstruct_qat_config(source.config)
    torch.manual_seed(int(source.config["seed"]))
    device = resolve_device(args.device)
    model_dtype = run_llm_qat.resolve_dtype(source.config["model_dtype"], device)
    model_path = resolve_path(source.config["model_path"])
    test_path = resolve_path(source.config["test_text_file"])
    if not test_path.is_file():
        raise FileNotFoundError(f"test text file not found: {test_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    test_ids = run_llm_qat.tokenize_file(tokenizer, test_path, max_tokens=0)
    source_test_tokens = _int_metric(source.metrics, "test_tokens_loaded")
    if len(test_ids) - 1 != source_test_tokens:
        raise ValueError(
            "test-token count changed since training: "
            f"source={source_test_tokens}, replay={len(test_ids) - 1}"
        )
    test_tensor = torch.tensor(test_ids, dtype=torch.long, device=device).unsqueeze(0)

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=model_dtype,
    ).to(device)
    model.config.use_cache = False
    include_patterns = run_llm_qat.parse_patterns(
        source.config.get("include_layer_patterns", "")
    )
    exclude_patterns = run_llm_qat.parse_patterns(
        source.config.get("exclude_layer_patterns", "")
    )
    wrap_qat_model(
        model,
        primary_config,
        include_name_patterns=include_patterns,
        exclude_name_patterns=exclude_patterns,
    )
    apply_adc_gain_shifts(model, source.gain_shifts)
    for parameter in model.parameters():
        parameter.requires_grad = False
    adapter_count = wrap_qat_lora_adapters(
        model,
        rank=int(source.config["lora_rank"]),
        alpha=float(source.config["lora_alpha"]),
        include_name_patterns=include_patterns,
        exclude_name_patterns=exclude_patterns,
    )
    expected_adapter_count = int(source.config["adapter_count"])
    if adapter_count != expected_adapter_count:
        raise ValueError(
            f"adapter count changed: source={expected_adapter_count}, replay={adapter_count}"
        )
    adapter_state = torch.load(
        source.adapter_path, map_location="cpu", weights_only=True
    )
    run_llm_qat.load_qat_lora_state_dict(model, adapter_state)
    merged_count = merge_qat_lora_adapters(model)
    if merged_count != adapter_count or any(
        isinstance(module, QATLoRALinear) for module in model.modules()
    ):
        raise RuntimeError("not all replayed QAT LoRA adapters were merged")

    trace_config = dict(source.config)
    trace_config.update(
        {
            "results_dir": str(args.results_dir),
            "device": args.device,
            "device_resolved": str(device),
            "evaluation_only": True,
            "evaluation_revision": EVALUATION_REVISION,
            "source_training_run": str(source.run_dir),
            "source_adapter_sha256": sha256_file(source.adapter_path),
            "effective_hardware_config": asdict(primary_config),
            "hardware_evaluation_semantics": "direct_no_grad_hardware_output",
            "record_adc_metrics": args.record_adc_metrics,
            "adc_observer_max_samples": args.adc_observer_max_samples,
        }
    )
    trace = RunTrace.create(
        args.results_dir, "llm-qat-reeval", trace_config
    )
    trace.write_dataset_manifest(
        "llm-test-reevaluation",
        test_path.parent,
        [{"path": str(test_path), "label": 0}],
    )
    trace.write_json(
        "source_provenance.json",
        {
            "source_training_run": str(source.run_dir),
            "source_adapter": str(source.adapter_path),
            "source_adapter_sha256": sha256_file(source.adapter_path),
            "evaluation_revision": EVALUATION_REVISION,
            "restored_adc_gain_shift_count": len(source.gain_shifts),
        },
    )

    profile_length = min(test_tensor.shape[1], 8)
    coverage_details = coverage_profile(
        model,
        example_args=(test_tensor[:, :profile_length],),
        wrapper_types=(QATWrapper,),
        target_types=DEFAULT_QAT_TARGET_TYPES,
    )
    coverage = {
        key: value for key, value in coverage_details.items() if key != "layers"
    }
    trace.write_csv("coverage_layers.csv", coverage_details["layers"])
    trace.write_json("coverage_summary.json", coverage)

    set_qat_config(model, primary_config)
    reset_hardware_random_states(model)
    if args.record_adc_metrics:
        enable_adc_observers(model, max_samples=args.adc_observer_max_samples)
    hardware_metrics, hardware_chunks = _evaluate(
        model, test_tensor, source.config
    )
    run_llm_ppl.write_chunk_metrics(
        trace.run_dir, hardware_chunks, filename="hardware_chunk_metrics.csv"
    )
    if args.record_adc_metrics:
        trace.write_csv("adc_layer_metrics.csv", adc_observer_summaries(model))

    set_qat_config(model, run_llm_qat.clean_qat_config(primary_config))
    reset_hardware_random_states(model)
    adapted_clean_quant_metrics, adapted_clean_quant_chunks = _evaluate(
        model, test_tensor, source.config
    )
    run_llm_ppl.write_chunk_metrics(
        trace.run_dir,
        adapted_clean_quant_chunks,
        filename="adapted_clean_quant_chunk_metrics.csv",
    )

    unwrap_qat_model(model)
    adapted_full_precision_metrics, adapted_full_precision_chunks = _evaluate(
        model, test_tensor, source.config
    )
    run_llm_ppl.write_chunk_metrics(
        trace.run_dir,
        adapted_full_precision_chunks,
        filename="adapted_full_precision_chunk_metrics.csv",
    )

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=model_dtype,
    ).to(device)
    base_full_precision_metrics, base_full_precision_chunks = _evaluate(
        base_model, test_tensor, source.config
    )
    run_llm_ppl.write_chunk_metrics(
        trace.run_dir,
        base_full_precision_chunks,
        filename="base_full_precision_chunk_metrics.csv",
    )
    run_llm_ppl.write_chunk_metrics(
        trace.run_dir,
        base_full_precision_chunks,
        filename="clean_chunk_metrics.csv",
    )

    control_deltas = run_llm_qat.ppl_control_deltas(
        hardware=hardware_metrics,
        adapted_clean_quant=adapted_clean_quant_metrics,
        adapted_full_precision=adapted_full_precision_metrics,
        base_full_precision=base_full_precision_metrics,
    )
    trace.append_metric(
        {
            "epoch": _int_metric(source.metrics, "selected_epoch"),
            "train_tokens": _int_metric(source.metrics, "train_tokens"),
            "validation_tokens": _int_metric(source.metrics, "validation_tokens"),
            "test_tokens_loaded": len(test_ids) - 1,
            "adapter_count": adapter_count,
            "adapters_merged": True,
            "ppl_protocol": run_llm_ppl.PPL_PROTOCOL,
            "selected_epoch": _int_metric(source.metrics, "selected_epoch"),
            "selection_status": source.metrics["selection_status"],
            "selected_validation_nll": float(
                source.metrics["selected_validation_nll"]
            ),
            "evaluation_only": True,
            "evaluation_revision": EVALUATION_REVISION,
            **coverage,
            **{f"hardware_{key}": value for key, value in hardware_metrics.items()},
            **{
                f"adapted_clean_quant_{key}": value
                for key, value in adapted_clean_quant_metrics.items()
            },
            **{
                f"adapted_full_precision_{key}": value
                for key, value in adapted_full_precision_metrics.items()
            },
            **{
                f"base_full_precision_{key}": value
                for key, value in base_full_precision_metrics.items()
            },
            **{f"clean_{key}": value for key, value in base_full_precision_metrics.items()},
            **control_deltas,
        }
    )
    trace.finalize()
    print(
        {
            "run_dir": str(trace.run_dir),
            "source_training_run": str(source.run_dir),
            "hardware_ppl": hardware_metrics["ppl"],
            "adapted_clean_quant_ppl": adapted_clean_quant_metrics["ppl"],
            "adapted_full_precision_ppl": adapted_full_precision_metrics["ppl"],
            "base_full_precision_ppl": base_full_precision_metrics["ppl"],
            **control_deltas,
            "wrapped_mac_ratio": coverage["wrapped_mac_ratio"],
        }
    )


if __name__ == "__main__":
    main()
