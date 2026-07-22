#!/usr/bin/env python
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def latex_escape(value) -> str:
    return str(value).replace("\\", "\\textbackslash{}").replace("_", "\\_")


def model_label(path: str) -> str:
    lower = path.lower()
    if "resnet50" in lower:
        return "ResNet-50"
    if "resnet18" in lower:
        return "ResNet-18"
    if "deit-tiny" in path:
        return "DeiT-Tiny"
    if "deit-small" in path:
        return "DeiT-Small"
    if "deit-base" in path:
        return "DeiT-Base"
    if "swin-tiny" in path:
        return "Swin-Tiny"
    if "tinyllama" in lower:
        return "TinyLlama-1.1B"
    if "qwen2.5-3b" in lower:
        return "Qwen2.5-3B"
    if "qwen2.5-7b" in lower:
        return "Qwen2.5-7B"
    if "llama-2-7b" in lower:
        return "Llama-2-7B"
    if "llama-3-8b" in lower:
        return "Llama-3-8B"
    if "mistral-7b" in lower:
        return "Mistral-7B"
    if "gemma-2b" in lower:
        return "Gemma-2B"
    name = Path(path).name
    return name or "unknown"


def value_is_empty(value) -> bool:
    return pd.isna(value) or value in {"", "None", None}


def numeric_value(row: pd.Series, key: str, default: float = 0.0) -> float:
    value = row.get(key, default)
    if pd.isna(value) or value == "":
        return default
    return float(value)


def is_nominal_aimc_row(row: pd.Series) -> bool:
    return (
        str(row.get("backend", "")) == "aimc"
        and numeric_value(row, "alpha") == 0.1
        and numeric_value(row, "input_bits", 8) == 8
        and numeric_value(row, "weight_bits", 8) == 8
        and value_is_empty(row.get("adc_bits", None))
        and str(row.get("adc_mode", "dynamic")) in {"dynamic", "", "nan", "None"}
        and str(row.get("cubic_granularity", "tensor")) in {"tensor", "", "nan", "None"}
        and numeric_value(row, "noise_std") == 0.0
        and numeric_value(row, "ir_drop") == 0.0
        and bool(row.get("compensate", False)) is False
    )


def result_kind(row: pd.Series) -> str:
    mode = str(row.get("mode", "")) if not pd.isna(row.get("mode", "")) else ""
    protected = bool(
        str(row.get("protect_layer_patterns", "")) not in {"", "nan", "None"}
    )
    distilled = float(row.get("distill_weight", 0.0) or 0.0) > 0.0
    backend = str(row.get("backend", ""))
    alpha = float(row.get("alpha", 0.0) or 0.0)
    if backend == "aimc" and not mode and alpha == 0.0:
        return "clean"
    if is_nominal_aimc_row(row) and mode == "ptq_eval" and not protected:
        return "raw_ptq"
    if is_nominal_aimc_row(row) and mode == "ptq_eval" and protected:
        return "protected_ptq"
    if is_nominal_aimc_row(row) and mode == "qat_finetune" and protected and distilled:
        return "protected_distill_qat"
    return ""


def config_label(row: pd.Series) -> str:
    parts: list[str] = []
    backend = str(row.get("backend", ""))
    mode = str(row.get("mode", "")) if not pd.isna(row.get("mode", "")) else ""
    parts.append(backend)
    if mode:
        parts.append(mode)
    alpha = numeric_value(row, "alpha")
    if alpha:
        parts.append(f"a={alpha:g}")
    input_bits = int(numeric_value(row, "input_bits", 8))
    weight_bits = int(numeric_value(row, "weight_bits", 8))
    parts.append(f"W/A={weight_bits}/{input_bits}")
    if not value_is_empty(row.get("adc_bits", None)):
        parts.append(f"ADC={int(numeric_value(row, 'adc_bits'))}")
    adc_mode = str(row.get("adc_mode", "dynamic"))
    if adc_mode not in {"dynamic", "", "nan", "None"}:
        parts.append(adc_mode)
    if not value_is_empty(row.get("adc_clip", None)):
        parts.append(f"clip={numeric_value(row, 'adc_clip'):g}")
    if numeric_value(row, "noise_std"):
        parts.append(f"noise={numeric_value(row, 'noise_std'):g}")
    if numeric_value(row, "ir_drop"):
        parts.append(f"ir={numeric_value(row, 'ir_drop'):g}")
    granularity = str(row.get("cubic_granularity", "tensor"))
    if granularity not in {"", "nan", "None", "tensor"}:
        parts.append(f"scale={granularity}")
        if not value_is_empty(row.get("channel_axis", None)):
            parts.append(f"axis={int(numeric_value(row, 'channel_axis'))}")
    if numeric_value(row, "bit_flip_prob"):
        parts.append(f"pflip={numeric_value(row, 'bit_flip_prob'):g}")
    if str(row.get("protect_layer_patterns", "")) not in {"", "nan", "None"}:
        parts.append("protected")
    if numeric_value(row, "distill_weight"):
        parts.append("distill")
    return " ".join(parts)


def is_aggressive(row: pd.Series) -> bool:
    return (
        numeric_value(row, "alpha") >= 0.2
        or numeric_value(row, "input_bits", 8) < 8
        or numeric_value(row, "weight_bits", 8) < 8
        or not value_is_empty(row.get("adc_bits", None))
        or str(row.get("adc_mode", "dynamic")) not in {"dynamic", "", "nan", "None"}
        or numeric_value(row, "noise_std") > 0
        or numeric_value(row, "ir_drop") > 0
        or numeric_value(row, "bit_flip_prob") >= 0.0005
    )


def llm_config_label(row: pd.Series) -> str:
    backend = str(row.get("backend", ""))
    parts = [backend]
    alpha = numeric_value(row, "alpha")
    if backend == "aimc":
        parts.append(f"a={alpha:g}")
        if numeric_value(row, "noise_std"):
            parts.append(f"noise={numeric_value(row, 'noise_std'):g}")
        if numeric_value(row, "gain_std"):
            parts.append(f"gain={numeric_value(row, 'gain_std'):g}")
        if numeric_value(row, "offset_std"):
            parts.append(f"offset={numeric_value(row, 'offset_std'):g}")
        if numeric_value(row, "drift_std"):
            parts.append(f"drift={numeric_value(row, 'drift_std'):g}")
        if not value_is_empty(row.get("adc_bits", None)):
            parts.append(f"ADC={int(numeric_value(row, 'adc_bits'))}")
            adc_mode = str(row.get("adc_mode", "dynamic"))
            if adc_mode not in {"", "nan", "None"}:
                parts.append(adc_mode)
            if not value_is_empty(row.get("adc_clip", None)):
                parts.append(f"clip={numeric_value(row, 'adc_clip'):g}")
        granularity = str(
            row.get("cubic_granularity", row.get("granularity", "tensor"))
        )
        if granularity not in {"", "nan", "None", "tensor"}:
            parts.append(f"scale={granularity}")
            if not value_is_empty(row.get("channel_axis", None)):
                parts.append(f"axis={int(numeric_value(row, 'channel_axis'))}")
    elif backend == "dimc":
        parts.append(f"A={int(numeric_value(row, 'activation_bits', 8))}")
        if numeric_value(row, "bit_flip_prob"):
            parts.append(f"pflip={numeric_value(row, 'bit_flip_prob'):g}")
        if numeric_value(row, "stuck_at_prob"):
            parts.append(f"stuck={numeric_value(row, 'stuck_at_prob'):g}")
    excluded = pattern_label(row.get("exclude_layer_patterns", ""))
    if excluded:
        parts.append(f"protect={excluded}")
    included = pattern_label(row.get("include_layer_patterns", ""))
    if included:
        parts.append(f"subset={included}")
    if bool(row.get("compensate", False)):
        parts.append("comp")
    return " ".join(parts)


def pattern_label(value) -> str:
    if value_is_empty(value) or str(value) in {"", "nan", "None"}:
        return ""
    text = str(value)
    if text.strip() in {"model\\.layers\\.", "model.layers."}:
        return "diagnostic-trunk-clean"
    text = text.replace("\\.", ".")
    text = text.replace("model.layers.", "L")
    text = text.replace("model.model.layers.", "L")
    text = text.replace("vit.encoder.layer.", "L")
    text = text.replace("|", ",")
    text = text.replace("^", "").replace("$", "")
    return text if len(text) <= 44 else text[:41] + "..."


def format_ppl(value) -> str:
    if value_is_empty(value) or pd.isna(value):
        return "diverged"
    return f"{float(value):.2f}"


def format_optional_ppl(value) -> str:
    if value_is_empty(value) or pd.isna(value):
        return "--"
    return format_ppl(value)


def main() -> None:
    runs_dir = ROOT / "results" / "runs"
    rows = []
    drift_frames = []
    for metrics_path in sorted(runs_dir.glob("*/metrics.csv")):
        run_dir = metrics_path.parent
        config = load_json(run_dir / "config.json")
        frame = pd.read_csv(metrics_path)
        frame["run_dir"] = str(run_dir.relative_to(ROOT))
        frame["experiment"] = run_dir.name
        frame["compensate"] = bool(config.get("compensate", False))
        frame["protect_layer_patterns"] = config.get("protect_layer_patterns", "")
        frame["distill_weight"] = float(config.get("distill_weight", 0.0) or 0.0)
        frame["model_path"] = config.get("model_path", "")
        frame["init"] = config.get("init", "")
        for key in (
            "input_bits",
            "weight_bits",
            "adc_bits",
            "adc_mode",
            "adc_clip",
            "adc_step",
            "cubic_granularity",
            "channel_axis",
            "noise_std",
            "ir_drop",
            "bit_flip_prob",
            "activation_bits",
            "gain_std",
            "offset_std",
            "drift_std",
            "stuck_at_prob",
            "stuck_at_value",
            "dimc_clip",
            "include_layer_patterns",
            "exclude_layer_patterns",
            "quantizable_modules",
            "wrapped_modules",
            "unwrapped_modules",
            "wrapped_module_ratio",
            "max_tokens",
            "chunk_size",
            "text_file",
            "eval_status",
            "chunk_count",
            "finite_chunk_count",
            "nonfinite_chunk_count",
            "finite_ppl",
            "trimmed_ppl",
            "outlier_chunk_count",
            "outlier_token_fraction",
            "median_chunk_nll",
            "p95_chunk_nll",
            "max_chunk_nll",
            "ppl_protocol",
            "adc_bitaug_weight",
            "adc_clipaug_factors",
            "adc_clipaug_weight",
            "w_reshape_weight",
        ):
            if key not in frame.columns:
                frame[key] = config.get(key, "")
        if "backend" not in frame.columns or frame["backend"].isna().all():
            frame["backend"] = config.get("backend", "")
        else:
            frame["backend"] = frame["backend"].fillna(config.get("backend", ""))
        frame["mode"] = config.get("mode", "")
        frame["ppl_protocol"] = (
            frame["ppl_protocol"]
            .replace({"": "legacy_nonoverlap_v1"})
            .fillna("legacy_nonoverlap_v1")
        )
        rows.append(frame)
        drift_path = run_dir / "layer_drift.csv"
        if drift_path.exists():
            drift = pd.read_csv(drift_path)
            drift["run_dir"] = str(run_dir.relative_to(ROOT))
            drift["experiment"] = run_dir.name
            drift["compensate"] = bool(config.get("compensate", False))
            drift_frames.append(drift)
    if not rows:
        raise SystemExit("no completed runs found")
    summary = pd.concat(rows, ignore_index=True)
    if "backend" not in summary.columns:
        summary["backend"] = ""
    summary["backend"] = summary["backend"].fillna("")
    summary.loc[
        summary["backend"].eq("") & summary["experiment"].str.contains("finetune"),
        "backend",
    ] = "finetune"
    out_dir = ROOT / "results"
    summary_path = out_dir / "summary_metrics.csv"
    summary.to_csv(summary_path, index=False)
    print(f"wrote {summary_path}")

    if drift_frames:
        drift_summary = pd.concat(drift_frames, ignore_index=True)
        drift_path = out_dir / "summary_layer_drift.csv"
        drift_summary.to_csv(drift_path, index=False)
        print(f"wrote {drift_path}")

    report_dir = ROOT / "report"
    report_dir.mkdir(exist_ok=True)
    generated = report_dir / "generated_results.tex"
    imagenet = summary[summary["experiment"].str.contains("imagenet")].copy()
    imagenet_full = imagenet[imagenet["num_samples"].fillna(0) >= 50000].copy()
    llm = summary[summary["experiment"].str.contains("llm-ppl")].copy()
    lines = [
        "% Auto-generated by scripts/summarize_runs.py",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\small",
        "\\caption{Completed full ImageNet validation metrics. Larger top-1/top-5 is better.}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{lllrrrrr}",
        "\\toprule",
        "Model & Task & Backend/Mode & $\\alpha$ & Top-1 & Top-5 & Samples & Wrapped \\\\",
        "\\midrule",
    ]
    for _, row in imagenet_full.iterrows():
        mode = str(row.get("mode", "")) if not pd.isna(row.get("mode", "")) else ""
        if not mode:
            mode = (
                "ideal"
                if float(row["alpha"]) == 0.0 and row["backend"] == "aimc"
                else "raw"
            )
        init = str(row.get("init", "")) if not pd.isna(row.get("init", "")) else ""
        if init and init != "pretrained":
            mode = f"{mode}/{init}"
        if row.get("compensate", False):
            mode = f"{mode}+comp"
        if str(row.get("protect_layer_patterns", "")):
            mode = f"{mode}+protected"
        if float(row.get("distill_weight", 0.0) or 0.0) > 0.0:
            mode = f"{mode}+distill"
        if (
            int(numeric_value(row, "input_bits", 8)) != 8
            or int(numeric_value(row, "weight_bits", 8)) != 8
        ):
            mode = f"{mode}+w{int(numeric_value(row, 'weight_bits', 8))}a{int(numeric_value(row, 'input_bits', 8))}"
        if not value_is_empty(row.get("adc_bits", None)):
            mode = f"{mode}+adc{int(numeric_value(row, 'adc_bits'))}"
        if str(row.get("adc_mode", "dynamic")) not in {"dynamic", "", "nan", "None"}:
            mode = f"{mode}+{row.get('adc_mode')}"
        if numeric_value(row, "adc_clipaug_weight"):
            mode = f"{mode}+clipaug"
        if str(row.get("cubic_granularity", "tensor")) not in {
            "tensor",
            "",
            "nan",
            "None",
        }:
            mode = f"{mode}+scale={row.get('cubic_granularity')}"
        if numeric_value(row, "noise_std") or numeric_value(row, "ir_drop"):
            mode = f"{mode}+noise"
        if numeric_value(row, "bit_flip_prob"):
            mode = f"{mode}+p{numeric_value(row, 'bit_flip_prob'):g}"
        wrapped_label = "--"
        if not value_is_empty(row.get("wrapped_modules", None)) and not value_is_empty(
            row.get("quantizable_modules", None)
        ):
            wrapped_label = f"{int(numeric_value(row, 'wrapped_modules'))}/{int(numeric_value(row, 'quantizable_modules'))}"
        label = latex_escape(f"{row['backend']} {mode}".strip())
        model = latex_escape(model_label(str(row.get("model_path", ""))))
        lines.append(
            f"{model} & ImageNet & {label} & {float(row['alpha']):.2f} & "
            f"{float(row['top1']):.2f} & {float(row['top5']):.2f} & {int(row['num_samples'])} & {wrapped_label} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}", ""])
    if "tokens" in llm.columns:
        llm_tokens = pd.to_numeric(llm["tokens"], errors="coerce").fillna(0)
        llm_max_tokens = pd.to_numeric(llm["max_tokens"], errors="coerce").fillna(0)
        llm_full = llm[(llm_tokens >= 10000) & (llm_max_tokens <= 0)].copy()
    else:
        llm_full = llm.iloc[0:0].copy()
    if not llm_full.empty:
        llm_full["model_label"] = llm_full["model_path"].fillna("").map(model_label)
        llm_full["config_label"] = llm_full.apply(llm_config_label, axis=1)
        llm_full = (
            llm_full.sort_values("experiment")
            .groupby(["model_label", "config_label"], as_index=False)
            .tail(1)
        )
        lines.extend(
            [
                "\\begin{table}[htbp]",
                "\\centering",
                "\\caption{Archived and current WikiText-2 test perplexity. Legacy non-overlap runs omit chunk-boundary targets and are diagnostic only; raw PPL is primary and diverged flags take precedence.}",
                "\\resizebox{\\linewidth}{!}{%",
                "\\begin{tabular}{lllllrrrr}",
                "\\toprule",
                "Model & Backend/Config & Protocol & Raw PPL & Trimmed PPL & Tokens & Chunks & Wrapped & Flags \\\\",
                "\\midrule",
            ]
        )
        for _, row in llm_full.iterrows():
            model = latex_escape(str(row.get("model_label", "")))
            config = latex_escape(str(row.get("config_label", "")))
            protocol = latex_escape(
                str(row.get("ppl_protocol", "legacy_nonoverlap_v1"))
            )
            chunk_count = (
                "--"
                if value_is_empty(row.get("chunk_count", None))
                else str(int(row["chunk_count"]))
            )
            wrapped_modules = (
                "--"
                if value_is_empty(row.get("wrapped_modules", None))
                else str(int(row["wrapped_modules"]))
            )
            status = str(row.get("eval_status", "ok"))
            if status in {"", "nan", "None"}:
                status = "ok"
            if pd.isna(row.get("ppl", float("nan"))):
                status = "diverged"
            flags = [status]
            if numeric_value(row, "nonfinite_chunk_count"):
                flags.append(
                    f"nonfinite={int(numeric_value(row, 'nonfinite_chunk_count'))}"
                )
            if numeric_value(row, "outlier_chunk_count"):
                flags.append(
                    f"outliers={int(numeric_value(row, 'outlier_chunk_count'))}"
                )
            flags_label = latex_escape(",".join(flags))
            lines.append(
                f"{model} & {config} & {protocol} & {format_ppl(row['ppl'])} & {format_optional_ppl(row.get('trimmed_ppl', ''))} & "
                f"{int(row['tokens'])} & {chunk_count} & {wrapped_modules} & {flags_label} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}", ""])
    generated.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {generated}")

    multimodel = report_dir / "multimodel_results.tex"
    multi = imagenet_full.copy()
    if not multi.empty:
        multi["model"] = multi["model_path"].fillna("").map(model_label)
        multi["kind"] = multi.apply(result_kind, axis=1)
        multi = multi[multi["kind"].ne("")]
        multi = (
            multi.sort_values("experiment")
            .groupby(["model", "kind"], as_index=False)
            .tail(1)
        )
        order = ["DeiT-Tiny", "DeiT-Small", "DeiT-Base", "Swin-Tiny"]
        rows = []
        for model in order:
            sub = multi[multi["model"].eq(model)]
            if sub.empty:
                continue
            values = {row["kind"]: row for _, row in sub.iterrows()}
            clean = values.get("clean")
            raw = values.get("raw_ptq")
            protected = values.get("protected_ptq")
            distilled = values.get("protected_distill_qat")
            if clean is None or raw is None or protected is None:
                continue
            best = distilled if distilled is not None else protected
            rows.append((model, clean, raw, protected, best))
        multi_lines = [
            "% Auto-generated by scripts/summarize_runs.py",
            "\\begin{table}[htbp]",
            "\\centering",
            "\\small",
            "\\caption{Multi-model full ImageNet validation results for no-compensation AIMC. Larger top-1 is better.}",
            "\\begin{tabular}{lrrrrr}",
            "\\toprule",
            "Model & Clean & Raw PTQ & Protected PTQ & Best & Best-Clean \\\\",
            "\\midrule",
        ]
        for model, clean, raw, protected, best in rows:
            best_label = (
                "Distill QAT"
                if str(best["kind"]) == "protected_distill_qat"
                else "Protected PTQ"
            )
            best_gap = float(best["top1"]) - float(clean["top1"])
            multi_lines.append(
                f"{latex_escape(model)} & {float(clean['top1']):.2f} & {float(raw['top1']):.2f} & "
                f"{float(protected['top1']):.2f} & {float(best['top1']):.2f} ({best_label}) & {best_gap:+.2f} \\\\"
            )
        multi_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
        multimodel.write_text("\n".join(multi_lines), encoding="utf-8")
        print(f"wrote {multimodel}")

    aggressive = report_dir / "aggressive_results.tex"
    aggressive_full = imagenet_full[imagenet_full.apply(is_aggressive, axis=1)].copy()
    if not aggressive_full.empty:
        aggressive_full["model"] = (
            aggressive_full["model_path"].fillna("").map(model_label)
        )
        clean_top1 = {
            model_label(str(row.get("model_path", ""))): float(row["top1"])
            for _, row in imagenet_full.iterrows()
            if str(row.get("backend", "")) == "aimc"
            and (str(row.get("mode", "")) in {"", "nan", "None"})
            and float(row.get("alpha", 0.0) or 0.0) == 0.0
        }
        aggressive_full = aggressive_full.sort_values(["model", "experiment"])
        aggressive_lines = [
            "% Auto-generated by scripts/summarize_runs.py",
            "\\begin{table}[htbp]",
            "\\centering",
            "\\small",
            "\\caption{Aggressive full ImageNet validation results. Dynamic ADC rows use tensor-adaptive range; fixed ADC rows use configured hardware range.}",
            "\\resizebox{\\linewidth}{!}{%",
            "\\begin{tabular}{llrrr}",
            "\\toprule",
            "Model & Config & Top-1 & Top-5 & Top-1-Clean \\\\",
            "\\midrule",
        ]
        for _, row in aggressive_full.iterrows():
            model = model_label(str(row.get("model_path", "")))
            clean = clean_top1.get(model)
            gap = float("nan") if clean is None else float(row["top1"]) - clean
            aggressive_lines.append(
                f"{latex_escape(model)} & {latex_escape(config_label(row))} & "
                f"{float(row['top1']):.2f} & {float(row['top5']):.2f} & {gap:+.2f} \\\\"
            )
        aggressive_lines.extend(
            ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}", ""]
        )
        aggressive.write_text("\n".join(aggressive_lines), encoding="utf-8")
        print(f"wrote {aggressive}")


if __name__ == "__main__":
    main()
