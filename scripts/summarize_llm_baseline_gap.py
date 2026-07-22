#!/usr/bin/env python
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from summarize_runs import llm_config_label, model_label


OUTPUT_COLUMNS = [
    "model_label",
    "experiment",
    "backend",
    "config_label",
    "clean_ppl",
    "ppl",
    "ppl_delta",
    "ppl_ratio",
    "ppl_gap_percent",
    "wrapped_modules",
    "max_wrapped_modules",
    "wrapped_fraction",
    "near_baseline",
    "eval_status",
    "tokens",
]


def _numeric(frame: pd.DataFrame, key: str, default: float = math.nan) -> pd.Series:
    if key not in frame.columns:
        return pd.Series([default] * len(frame), index=frame.index, dtype="float64")
    return pd.to_numeric(frame[key], errors="coerce")


def _string(frame: pd.DataFrame, key: str) -> pd.Series:
    if key not in frame.columns:
        return pd.Series([""] * len(frame), index=frame.index, dtype="object")
    return frame[key].fillna("").astype(str)


def _round(value: float) -> float:
    return round(float(value), 6) if math.isfinite(float(value)) else float("nan")


def build_gap_summary(
    summary: pd.DataFrame,
    *,
    min_tokens: int = 10_000,
    near_baseline_ratio: float = 1.25,
    min_wrapped_fraction: float = 0.95,
) -> pd.DataFrame:
    full = summary.copy()
    full["tokens_num"] = _numeric(full, "tokens", 0).fillna(0)
    full["max_tokens_num"] = _numeric(full, "max_tokens", 0).fillna(0)
    full["ppl_num"] = _numeric(full, "ppl")
    full["wrapped_num"] = _numeric(full, "wrapped_modules")
    full["quantizable_num"] = _numeric(full, "quantizable_modules")
    full["backend_str"] = _string(full, "backend")
    full["experiment_str"] = _string(full, "experiment")
    full["eval_status_str"] = _string(full, "eval_status").replace({"": "ok", "nan": "ok", "None": "ok"})
    full["model_label"] = _string(full, "model_path").map(model_label)
    full = full[
        full["experiment_str"].str.contains("llm-ppl", na=False)
        & full["tokens_num"].ge(min_tokens)
        & full["max_tokens_num"].le(0)
        & full["ppl_num"].notna()
    ].copy()
    if full.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    clean = full[full["backend_str"].eq("clean")].sort_values("experiment_str")
    clean = clean.groupby("model_label", as_index=False).tail(1)
    clean_ppl = clean.set_index("model_label")["ppl_num"].to_dict()
    max_wrapped = (
        full[full["wrapped_num"].notna()]
        .groupby("model_label")["wrapped_num"]
        .max()
        .to_dict()
    )
    max_quantizable = (
        full[full["quantizable_num"].notna()]
        .groupby("model_label")["quantizable_num"]
        .max()
        .to_dict()
    )

    candidates = full[~full["backend_str"].eq("clean")].copy()
    if candidates.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    candidates["config_label"] = candidates.apply(llm_config_label, axis=1)
    candidates = (
        candidates.sort_values("experiment_str")
        .groupby(["model_label", "config_label"], as_index=False)
        .tail(1)
    )

    rows = []
    for _, row in candidates.iterrows():
        model = str(row["model_label"])
        base = clean_ppl.get(model)
        if base is None or not math.isfinite(float(base)) or float(base) <= 0:
            continue
        ppl = float(row["ppl_num"])
        wrapped = float(row["wrapped_num"]) if not pd.isna(row["wrapped_num"]) else float("nan")
        row_quantizable = float(row["quantizable_num"]) if not pd.isna(row["quantizable_num"]) else float("nan")
        max_wrapped_modules = row_quantizable
        if not math.isfinite(max_wrapped_modules) or max_wrapped_modules <= 0:
            max_wrapped_modules = float(max_quantizable.get(model, float("nan")))
        if not math.isfinite(max_wrapped_modules) or max_wrapped_modules <= 0:
            max_wrapped_modules = float(max_wrapped.get(model, float("nan")))
        wrapped_fraction = (
            wrapped / max_wrapped_modules
            if math.isfinite(wrapped) and math.isfinite(max_wrapped_modules) and max_wrapped_modules > 0
            else float("nan")
        )
        ratio = ppl / float(base)
        near = (
            str(row["eval_status_str"]) == "ok"
            and math.isfinite(ratio)
            and ratio <= near_baseline_ratio
            and math.isfinite(wrapped_fraction)
            and wrapped_fraction >= min_wrapped_fraction
        )
        rows.append(
            {
                "model_label": model,
                "experiment": row["experiment_str"],
                "backend": row["backend_str"],
                "config_label": row["config_label"],
                "clean_ppl": _round(base),
                "ppl": _round(ppl),
                "ppl_delta": _round(ppl - float(base)),
                "ppl_ratio": _round(ratio),
                "ppl_gap_percent": _round((ratio - 1.0) * 100.0),
                "wrapped_modules": int(wrapped) if math.isfinite(wrapped) else "",
                "max_wrapped_modules": int(max_wrapped_modules) if math.isfinite(max_wrapped_modules) else "",
                "wrapped_fraction": _round(wrapped_fraction),
                "near_baseline": bool(near),
                "eval_status": row["eval_status_str"],
                "tokens": int(row["tokens_num"]),
            }
        )
    result = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    if not result.empty:
        result["near_baseline"] = result["near_baseline"].astype(object)
        result = result.sort_values(["model_label", "ppl_ratio", "experiment"])
    return result


def main() -> None:
    input_path = ROOT / "results" / "summary_metrics.csv"
    output_path = ROOT / "results" / "llm_baseline_gap_summary.csv"
    summary = pd.read_csv(input_path)
    result = build_gap_summary(summary)
    result.to_csv(output_path, index=False)
    near_count = int(result["near_baseline"].sum()) if not result.empty else 0
    print(f"wrote {output_path} ({near_count} near-baseline rows)")


if __name__ == "__main__":
    main()
