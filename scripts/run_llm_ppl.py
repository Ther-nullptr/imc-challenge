#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from imc_challenge.backends import AIMCBackend, AIMCConfig, DIMCBackend, DIMCConfig
from imc_challenge.instrumentation import (
    coverage_metric_fields,
    coverage_profile,
    wrap_model,
)
from imc_challenge.model_utils import resolve_device, resolve_path
from imc_challenge.qat import (
    DEFAULT_QAT_TARGET_TYPES,
    QATConfig,
    QATWrapper,
    adc_observer_summaries,
    enable_adc_observers,
    reset_hardware_random_states,
    wrap_qat_model,
)
from imc_challenge.trace import RunTrace

PPL_PROTOCOL = "one_token_overlap_v2"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LLM perplexity under AIMC/DIMC non-idealities."
    )
    parser.add_argument("--model-path", default="~/models/TinyLlama_v1.1")
    parser.add_argument("--text-file", default="README2.md")
    parser.add_argument("--backend", choices=["clean", "aimc", "dimc"], default="aimc")
    parser.add_argument(
        "--aimc-datapath",
        choices=["legacy_input", "generic_tile", "jia_bpbs"],
        default="legacy_input",
        help="Legacy activation injection or an operator-level ADC execution graph.",
    )
    parser.add_argument(
        "--generic-implementation",
        choices=["reference", "vectorized", "auto"],
        default="auto",
    )
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--gain-std", type=float, default=0.0)
    parser.add_argument("--offset-std", type=float, default=0.0)
    parser.add_argument("--drift-std", type=float, default=0.0)
    parser.add_argument(
        "--cubic-granularity",
        choices=["tensor", "channel"],
        default="tensor",
        help="AIMC cubic calibration scale. For LLM hidden states, channel with --channel-axis -1 keeps trunk quantized while using per-hidden-channel calibration.",
    )
    parser.add_argument("--channel-axis", type=int, default=1)
    parser.add_argument("--adc-bits", type=int, default=None)
    parser.add_argument("--adc-mode", choices=["dynamic", "fixed"], default="dynamic")
    parser.add_argument("--adc-clip", type=float, default=None)
    parser.add_argument("--adc-step", type=float, default=None)
    parser.add_argument("--compensate", action="store_true")
    parser.add_argument("--activation-bits", type=int, default=8)
    parser.add_argument("--weight-bits", type=int, default=8)
    parser.add_argument(
        "--linear-input-granularity",
        choices=["tensor", "row"],
        default="row",
        help="Use one activation scale per tensor or per Linear input row/token.",
    )
    parser.add_argument(
        "--raoq-a-shift",
        action="store_true",
        help="Use the RAOQ unsigned activation shift with post-ADC correction.",
    )
    parser.add_argument(
        "--raoq-a-shift-layer-patterns",
        default="",
        help="Comma-separated regexes selecting Linear inputs for RAOQ A-shift.",
    )
    parser.add_argument("--tile-rows", type=int, default=128)
    parser.add_argument(
        "--bpbs-implementation",
        choices=["reference", "vectorized"],
        default="vectorized",
    )
    parser.add_argument("--bpbs-full-scale-rows", type=int, default=None)
    parser.add_argument("--bpbs-max-plane-elements", type=int, default=33_554_432)
    parser.add_argument("--adc-gain-mismatch-std", type=float, default=0.0)
    parser.add_argument("--adc-offset-mismatch-std-lsb", type=float, default=0.0)
    parser.add_argument("--adc-inl-std-lsb", type=float, default=0.0)
    parser.add_argument(
        "--adc-mismatch-sharing",
        choices=["layer", "row_tile"],
        default="layer",
    )
    parser.add_argument("--adc-read-noise-std-lsb", type=float, default=0.0)
    parser.add_argument(
        "--record-adc-metrics",
        action="store_true",
        help="Record per-layer statistics at physical ADC conversion nodes.",
    )
    parser.add_argument("--adc-observer-max-samples", type=int, default=65_536)
    parser.add_argument("--no-fast-ops", action="store_true")
    parser.add_argument("--bit-flip-prob", type=float, default=0.0)
    parser.add_argument("--stuck-at-prob", type=float, default=0.0)
    parser.add_argument("--stuck-at-value", type=int, choices=[0, 1], default=0)
    parser.add_argument("--dimc-clip", type=float, default=None)
    parser.add_argument(
        "--include-layer-patterns",
        default="",
        help="Comma-separated regexes. If set, only matching matrix modules are perturbed.",
    )
    parser.add_argument(
        "--exclude-layer-patterns",
        default="",
        help="Comma-separated regexes for matrix modules kept clean, e.g. lm_head or model.layers.(0|1).",
    )
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--formal-full-data", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument(
        "--trim-fraction",
        type=float,
        default=0.01,
        help="Diagnostic only: fraction of highest finite-loss chunks excluded from trimmed_ppl.",
    )
    parser.add_argument(
        "--outlier-iqr-multiplier",
        type=float,
        default=3.0,
        help="Mark finite chunks with avg NLL above Q3 + multiplier*IQR as high-loss outliers.",
    )
    parser.add_argument(
        "--model-dtype",
        choices=["bfloat16", "float16", "float32"],
        default="bfloat16",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", default="results/runs")
    return parser


def parse_patterns(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def validate_data_protocol(args: argparse.Namespace) -> str:
    if args.formal_full_data and args.max_tokens > 0:
        raise ValueError("--formal-full-data requires --max-tokens 0")
    return "formal_full" if args.formal_full_data else "pilot_or_diagnostic"


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def build_aimc_config(args: argparse.Namespace) -> AIMCConfig:
    return AIMCConfig(
        alpha=args.alpha,
        granularity=args.cubic_granularity,
        channel_axis=args.channel_axis,
        noise_std=args.noise_std,
        gain_std=args.gain_std,
        offset_std=args.offset_std,
        drift_std=args.drift_std,
        adc_bits=args.adc_bits,
        adc_mode=args.adc_mode,
        adc_clip=args.adc_clip,
        adc_step=args.adc_step,
        compensate=args.compensate,
        seed=args.seed,
    )


def build_qat_config(args: argparse.Namespace) -> QATConfig:
    config = QATConfig(
        input_bits=args.activation_bits,
        weight_bits=args.weight_bits,
        linear_input_granularity=args.linear_input_granularity,
        raoq_a_shift=args.raoq_a_shift,
        raoq_a_shift_patterns=tuple(parse_patterns(args.raoq_a_shift_layer_patterns)),
        adc_bits=args.adc_bits,
        adc_mode=args.adc_mode,
        adc_clip=args.adc_clip,
        adc_step=args.adc_step,
        backend="aimc",
        aimc_datapath=args.aimc_datapath,
        generic_implementation=args.generic_implementation,
        tile_rows=args.tile_rows,
        alpha=args.alpha,
        cubic_granularity=args.cubic_granularity,
        channel_axis=args.channel_axis,
        noise_std=args.noise_std,
        bit_flip_prob=args.bit_flip_prob,
        stuck_at_prob=args.stuck_at_prob,
        stuck_at_value=args.stuck_at_value,
        bpbs_implementation=args.bpbs_implementation,
        bpbs_full_scale_rows=args.bpbs_full_scale_rows,
        bpbs_max_plane_elements=args.bpbs_max_plane_elements,
        adc_gain_mismatch_std=args.adc_gain_mismatch_std,
        adc_offset_mismatch_std_lsb=args.adc_offset_mismatch_std_lsb,
        adc_inl_std_lsb=args.adc_inl_std_lsb,
        adc_mismatch_sharing=args.adc_mismatch_sharing,
        adc_read_noise_std_lsb=args.adc_read_noise_std_lsb,
        seed=args.seed,
        fast_ops=not args.no_fast_ops,
        compensate=args.compensate,
    )
    if config.aimc_datapath == "jia_bpbs":
        config = replace(config, adc_mode="fixed", adc_clip=None, adc_step=None)
    return config


def adc_semantics(config: QATConfig) -> str:
    if config.aimc_datapath == "jia_bpbs":
        return "bpbs_unsigned_count"
    return "generic_signed_partial_sum"


def validate_operator_datapath_args(args: argparse.Namespace) -> None:
    if args.raoq_a_shift and args.aimc_datapath != "generic_tile":
        raise ValueError("RAOQ A-shift requires the generic_tile execution graph")
    if args.aimc_datapath == "legacy_input":
        return
    unsupported = {
        "gain_std": args.gain_std,
        "offset_std": args.offset_std,
        "drift_std": args.drift_std,
    }
    enabled = [name for name, value in unsupported.items() if value]
    if enabled:
        raise ValueError(
            f"operator AIMC datapaths do not implement {', '.join(enabled)}; "
            "use hardware-specific ADC-code parameters"
        )
    if args.aimc_datapath == "jia_bpbs" and (
        args.alpha or args.noise_std or args.compensate
    ):
        raise ValueError(
            "jia_bpbs requires alpha=0, noise_std=0 and no inverse compensation; "
            "use --adc-read-noise-std-lsb for JSSC read noise"
        )


def tokenize_text(tokenizer, text: str, max_tokens: int):
    if max_tokens <= 0:
        return tokenizer(text, return_tensors="pt", verbose=False)
    return tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_tokens,
        verbose=False,
    )


def safe_ppl(nll: float) -> float:
    if math.isnan(nll):
        return float("nan")
    return math.exp(min(nll, 50.0))


def percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return float("nan")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    weight = pos - lo
    return sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight


def summarize_chunks(
    chunks: list[dict[str, float | int | bool]],
    trim_fraction: float,
    outlier_iqr_multiplier: float,
) -> dict[str, float | int | str]:
    total_tokens = sum(int(chunk["tokens"]) for chunk in chunks)
    finite_chunks = [chunk for chunk in chunks if bool(chunk["is_finite"])]
    finite_tokens = sum(int(chunk["tokens"]) for chunk in finite_chunks)
    finite_nll_sum = sum(float(chunk["nll_sum"]) for chunk in finite_chunks)
    nonfinite_chunks = len(chunks) - len(finite_chunks)
    status = "ok"
    if total_tokens == 0:
        status = "no_tokens"
    elif nonfinite_chunks:
        status = "diverged"

    raw_nll = finite_nll_sum / total_tokens if total_tokens else float("nan")
    if nonfinite_chunks:
        raw_nll = float("nan")
    finite_nll = finite_nll_sum / finite_tokens if finite_tokens else float("nan")
    finite_avg = sorted(float(chunk["avg_nll"]) for chunk in finite_chunks)
    q1 = percentile(finite_avg, 0.25)
    q3 = percentile(finite_avg, 0.75)
    iqr = q3 - q1 if math.isfinite(q1) and math.isfinite(q3) else float("nan")
    outlier_threshold = (
        q3 + outlier_iqr_multiplier * iqr if math.isfinite(iqr) else float("inf")
    )
    outlier_chunks = [
        chunk for chunk in finite_chunks if float(chunk["avg_nll"]) > outlier_threshold
    ]
    outlier_tokens = sum(int(chunk["tokens"]) for chunk in outlier_chunks)
    for chunk in chunks:
        chunk["is_outlier"] = bool(
            bool(chunk["is_finite"]) and float(chunk["avg_nll"]) > outlier_threshold
        )

    trim_fraction = max(0.0, min(float(trim_fraction), 0.49))
    trim_count = int(math.floor(len(finite_chunks) * trim_fraction))
    trim_sorted = sorted(finite_chunks, key=lambda item: float(item["avg_nll"]))
    kept_chunks = (
        trim_sorted[: len(trim_sorted) - trim_count] if trim_count else trim_sorted
    )
    trimmed_out_ids = {
        int(chunk["chunk_index"]) for chunk in trim_sorted[len(kept_chunks) :]
    }
    for chunk in chunks:
        chunk["is_trimmed_out"] = int(chunk["chunk_index"]) in trimmed_out_ids
    trimmed_tokens = sum(int(chunk["tokens"]) for chunk in kept_chunks)
    trimmed_nll_sum = sum(float(chunk["nll_sum"]) for chunk in kept_chunks)
    trimmed_nll = trimmed_nll_sum / trimmed_tokens if trimmed_tokens else float("nan")
    max_chunk_nll = finite_avg[-1] if finite_avg else float("nan")
    median_chunk_nll = percentile(finite_avg, 0.50)
    p95_chunk_nll = percentile(finite_avg, 0.95)

    return {
        "tokens": total_tokens,
        "nll": raw_nll,
        "ppl": safe_ppl(raw_nll),
        "eval_status": status,
        "chunk_count": len(chunks),
        "finite_chunk_count": len(finite_chunks),
        "nonfinite_chunk_count": nonfinite_chunks,
        "finite_token_count": finite_tokens,
        "finite_nll": finite_nll,
        "finite_ppl": safe_ppl(finite_nll),
        "trim_fraction": trim_fraction,
        "trimmed_chunk_count": len(kept_chunks),
        "trimmed_token_count": trimmed_tokens,
        "trimmed_nll": trimmed_nll,
        "trimmed_ppl": safe_ppl(trimmed_nll),
        "outlier_iqr_multiplier": float(outlier_iqr_multiplier),
        "outlier_threshold_nll": outlier_threshold,
        "outlier_chunk_count": len(outlier_chunks),
        "outlier_token_count": outlier_tokens,
        "outlier_token_fraction": outlier_tokens / total_tokens
        if total_tokens
        else 0.0,
        "median_chunk_nll": median_chunk_nll,
        "p95_chunk_nll": p95_chunk_nll,
        "max_chunk_nll": max_chunk_nll,
    }


@torch.no_grad()
def perplexity(
    model,
    input_ids: torch.Tensor,
    chunk_size: int,
    trim_fraction: float = 0.01,
    outlier_iqr_multiplier: float = 3.0,
) -> tuple[dict[str, float | int | str], list[dict[str, float | int | bool]]]:
    if chunk_size < 2:
        raise ValueError("chunk_size must be at least two")
    model.eval()
    chunks: list[dict[str, float | int | bool]] = []
    prediction_stride = chunk_size - 1
    for chunk_index, start in enumerate(
        range(0, input_ids.shape[1] - 1, prediction_stride)
    ):
        end = min(start + chunk_size, input_ids.shape[1])
        chunk = input_ids[:, start:end]
        if chunk.shape[1] < 2:
            continue
        logits = model(chunk).logits
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = chunk[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]),
            shift_labels.view(-1),
            reduction="sum",
        )
        tokens = int(shift_labels.numel())
        nll_sum = float(loss.item())
        is_finite = math.isfinite(nll_sum)
        avg_nll = nll_sum / tokens if is_finite and tokens else float("nan")
        chunks.append(
            {
                "chunk_index": chunk_index,
                "start": start,
                "end": end,
                "tokens": tokens,
                "nll_sum": nll_sum,
                "avg_nll": avg_nll,
                "chunk_ppl": safe_ppl(avg_nll),
                "is_finite": is_finite,
                "is_outlier": False,
                "is_trimmed_out": False,
            }
        )
    return summarize_chunks(chunks, trim_fraction, outlier_iqr_multiplier), chunks


def write_chunk_metrics(
    run_dir: Path,
    chunks: list[dict[str, float | int | bool]],
    filename: str = "llm_chunk_metrics.csv",
) -> None:
    if not chunks:
        return
    fields = [
        "chunk_index",
        "start",
        "end",
        "tokens",
        "nll_sum",
        "avg_nll",
        "chunk_ppl",
        "is_finite",
        "is_outlier",
        "is_trimmed_out",
    ]
    with (run_dir / filename).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {field: chunk.get(field, "") for field in fields} for chunk in chunks
        )


def main() -> None:
    args = build_argparser().parse_args()
    data_protocol = validate_data_protocol(args)
    device = resolve_device(args.device)
    model_path = resolve_path(args.model_path)
    text_path = resolve_path(args.text_file)
    text = text_path.read_text(encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=resolve_dtype(args.model_dtype, device),
    ).to(device)
    include_patterns = parse_patterns(args.include_layer_patterns)
    exclude_patterns = parse_patterns(args.exclude_layer_patterns)
    qat_wrapped = False
    effective_qat_config = None
    if args.backend == "aimc":
        if args.aimc_datapath == "legacy_input":
            backend = AIMCBackend(build_aimc_config(args))
            wrap_model(
                model,
                backend,
                include_patterns=include_patterns,
                exclude_patterns=exclude_patterns,
            )
        else:
            validate_operator_datapath_args(args)
            effective_qat_config = build_qat_config(args)
            wrap_qat_model(
                model,
                effective_qat_config,
                include_name_patterns=include_patterns,
                exclude_name_patterns=exclude_patterns,
            )
            qat_wrapped = True
    elif args.backend == "dimc":
        backend = DIMCBackend(
            DIMCConfig(
                activation_bits=args.activation_bits,
                bit_flip_prob=args.bit_flip_prob,
                stuck_at_prob=args.stuck_at_prob,
                stuck_at_value=args.stuck_at_value,
                clip=args.dimc_clip,
                seed=args.seed,
            )
        )
        wrap_model(
            model,
            backend,
            include_patterns=include_patterns,
            exclude_patterns=exclude_patterns,
        )
    encoded = tokenize_text(tokenizer, text, args.max_tokens)
    input_ids = encoded["input_ids"].to(device)
    coverage_layers = None
    if qat_wrapped:
        profile_length = min(input_ids.shape[1], 8)
        if profile_length < 2:
            raise ValueError("at least two tokens are required for coverage profiling")
        coverage_details = coverage_profile(
            model,
            example_args=(input_ids[:, :profile_length],),
            wrapper_types=(QATWrapper,),
            target_types=DEFAULT_QAT_TARGET_TYPES,
        )
        reset_hardware_random_states(model)
        coverage_layers = coverage_details["layers"]
        coverage = {
            key: value for key, value in coverage_details.items() if key != "layers"
        }
    else:
        coverage = coverage_metric_fields(model)
    if args.record_adc_metrics and qat_wrapped:
        enable_adc_observers(model, max_samples=args.adc_observer_max_samples)
    metrics, chunks = perplexity(
        model,
        input_ids,
        args.chunk_size,
        trim_fraction=args.trim_fraction,
        outlier_iqr_multiplier=args.outlier_iqr_multiplier,
    )
    effective_adc_semantics = (
        adc_semantics(effective_qat_config)
        if effective_qat_config is not None
        else args.adc_mode
    )
    config = vars(args) | {
        "ppl_protocol": PPL_PROTOCOL,
        "adc_semantics": effective_adc_semantics,
        "effective_hardware_config": asdict(effective_qat_config)
        if effective_qat_config is not None
        else None,
        "device_resolved": str(device),
        "model_path_resolved": str(model_path),
        "text_file_resolved": str(text_path),
        "data_protocol": data_protocol,
        **coverage,
    }
    trace = RunTrace.create(args.results_dir, f"llm-ppl-{args.backend}", config)
    trace.write_dataset_manifest(
        "text-ppl", text_path.parent, [{"path": str(text_path), "label": 0}]
    )
    if coverage_layers is not None:
        trace.write_csv("coverage_layers.csv", coverage_layers)
        trace.write_json("coverage_summary.json", coverage)
    write_chunk_metrics(trace.run_dir, chunks)
    if args.record_adc_metrics and qat_wrapped:
        trace.write_csv("adc_layer_metrics.csv", adc_observer_summaries(model))
    trace.append_metric(
        {
            "backend": args.backend,
            "aimc_datapath": args.aimc_datapath,
            "adc_semantics": effective_adc_semantics,
            "ppl_protocol": PPL_PROTOCOL,
            "alpha": args.alpha,
            "adc_bits": args.adc_bits,
            "adc_mode": effective_qat_config.adc_mode
            if effective_qat_config is not None
            else args.adc_mode,
            "adc_clip": effective_qat_config.adc_clip
            if effective_qat_config is not None
            else args.adc_clip,
            "activation_bits": args.activation_bits,
            "weight_bits": args.weight_bits,
            "tile_rows": args.tile_rows,
            "bit_flip_prob": args.bit_flip_prob,
            "stuck_at_prob": args.stuck_at_prob,
            **coverage,
            **metrics,
        }
    )
    trace.finalize()
    print({"run_dir": str(trace.run_dir), **metrics})


if __name__ == "__main__":
    main()
