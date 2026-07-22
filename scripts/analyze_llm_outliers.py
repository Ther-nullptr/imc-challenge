#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from summarize_runs import latex_escape, llm_config_label, model_label, value_is_empty


def parse_float(value, default: float = float("nan")) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_int(value, default: int = 0) -> int:
    number = parse_float(value)
    if math.isnan(number):
        return default
    return int(number)


def read_first_csv_row(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8") as handle:
        return next(csv.DictReader(handle))


def classify_row(row: dict) -> tuple[str, str]:
    if row["eval_status"] == "diverged" or row["nonfinite_chunk_count"] > 0 or math.isnan(row["raw_ppl"]):
        return "diverged", "do_not_replace_raw_ppl_reduce_fault_or_protect_layers"
    if row["outlier_token_fraction"] >= 0.01 or row["raw_trimmed_gap_pct"] >= 10.0:
        return "tail_heavy", "inspect_top_chunks_compare_clean_then_layer_protect"
    if row["outlier_chunk_count"] > 0:
        return "has_outliers", "compare_against_clean_baseline"
    return "stable", "keep_raw_ppl"


def collect_rows(runs_dir: Path, min_tokens: int = 10000, full_only: bool = True) -> list[dict]:
    rows: list[dict] = []
    for metrics_path in sorted(runs_dir.glob("*/metrics.csv")):
        run_dir = metrics_path.parent
        if "llm-ppl" not in run_dir.name:
            continue
        metrics = read_first_csv_row(metrics_path)
        tokens = parse_int(metrics.get("tokens"))
        if tokens < min_tokens:
            continue
        config_path = run_dir / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        merged = {**config, **metrics}
        if full_only and parse_int(merged.get("max_tokens"), 0) > 0:
            continue
        merged["backend"] = metrics.get("backend") or config.get("backend", "")
        merged["model_path"] = config.get("model_path", config.get("model_path_resolved", ""))
        model = model_label(str(merged.get("model_path", "")))
        config_label = llm_config_label(merged)
        raw_ppl = parse_float(metrics.get("ppl"))
        trimmed_ppl = parse_float(metrics.get("trimmed_ppl"))
        if math.isfinite(raw_ppl) and math.isfinite(trimmed_ppl) and raw_ppl > 0:
            raw_trimmed_gap_pct = round(max(0.0, (raw_ppl - trimmed_ppl) / raw_ppl * 100.0), 6)
        else:
            raw_trimmed_gap_pct = float("nan")
        eval_status = str(metrics.get("eval_status") or "ok")
        if eval_status in {"", "nan", "None"}:
            eval_status = "diverged" if math.isnan(raw_ppl) else "ok"
        row = {
            "experiment": run_dir.name,
            "run_dir": str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir),
            "model": model,
            "config": config_label,
            "backend": merged["backend"],
            "tokens": tokens,
            "chunk_count": parse_int(metrics.get("chunk_count")),
            "eval_status": eval_status,
            "raw_ppl": raw_ppl,
            "finite_ppl": parse_float(metrics.get("finite_ppl")),
            "trimmed_ppl": trimmed_ppl,
            "raw_trimmed_gap_pct": raw_trimmed_gap_pct,
            "nonfinite_chunk_count": parse_int(metrics.get("nonfinite_chunk_count")),
            "outlier_chunk_count": parse_int(metrics.get("outlier_chunk_count")),
            "outlier_token_fraction": parse_float(metrics.get("outlier_token_fraction"), 0.0),
            "max_chunk_nll": parse_float(metrics.get("max_chunk_nll")),
            "has_chunk_metrics": (run_dir / "llm_chunk_metrics.csv").exists(),
        }
        status_class, action = classify_row(row)
        row["status_class"] = status_class
        row["recommended_action"] = action
        rows.append(row)
    return rows


def collect_latest_rows(runs_dir: Path, min_tokens: int = 10000, full_only: bool = True) -> list[dict]:
    latest: dict[tuple[str, str], dict] = {}
    for row in collect_rows(runs_dir, min_tokens=min_tokens, full_only=full_only):
        key = (row["model"], row["config"])
        if key not in latest or str(row["experiment"]) > str(latest[key]["experiment"]):
            latest[key] = row
    return sorted(latest.values(), key=lambda item: (item["model"], item["config"]))


def format_float(value: float, digits: int = 2) -> str:
    if value_is_empty(value) or not math.isfinite(float(value)):
        return ""
    return f"{float(value):.{digits}f}"


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "model",
        "config",
        "experiment",
        "tokens",
        "chunk_count",
        "eval_status",
        "status_class",
        "raw_ppl",
        "trimmed_ppl",
        "raw_trimmed_gap_pct",
        "nonfinite_chunk_count",
        "outlier_chunk_count",
        "outlier_token_fraction",
        "max_chunk_nll",
        "has_chunk_metrics",
        "recommended_action",
        "run_dir",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)


def write_tex(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    issue_rows = [row for row in rows if row["status_class"] != "stable"]
    lines = [
        "% Auto-generated by scripts/analyze_llm_outliers.py",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\small",
        "\\caption{LLM chunk outlier diagnostics on latest full WikiText-2 runs. Rows are diagnostic: raw PPL remains the formal metric.}",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{llllrrrr}",
        "\\toprule",
        "Model & Config & Status & Action & Nonfinite & Outliers & Tail \\% & Gap \\% \\\\",
        "\\midrule",
    ]
    for row in issue_rows:
        tail_pct = row["outlier_token_fraction"] * 100.0
        action = str(row["recommended_action"]).replace("_", " ")
        lines.append(
            f"{latex_escape(row['model'])} & {latex_escape(row['config'])} & "
            f"{latex_escape(row['status_class'])} & {latex_escape(action)} & "
            f"{row['nonfinite_chunk_count']} & {row['outlier_chunk_count']} & "
            f"{format_float(tail_pct)} & {format_float(row['raw_trimmed_gap_pct'])} \\\\"
        )
    if not issue_rows:
        lines.append("\\multicolumn{8}{c}{No diagnostic outlier flags on latest full LLM runs.} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize LLM PPL outlier and divergence diagnostics.")
    parser.add_argument("--runs-dir", default=str(ROOT / "results" / "runs"))
    parser.add_argument("--min-tokens", type=int, default=10000)
    parser.add_argument("--include-truncated", action="store_true", help="Include max_tokens>0 diagnostic sweeps.")
    parser.add_argument("--csv-out", default=str(ROOT / "results" / "llm_outlier_summary.csv"))
    parser.add_argument("--tex-out", default=str(ROOT / "report" / "llm_outlier_summary.tex"))
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    rows = collect_latest_rows(Path(args.runs_dir), min_tokens=args.min_tokens, full_only=not args.include_truncated)
    csv_out = Path(args.csv_out)
    tex_out = Path(args.tex_out)
    write_csv(rows, csv_out)
    write_tex(rows, tex_out)
    print(f"wrote {csv_out}")
    print(f"wrote {tex_out}")


if __name__ == "__main__":
    main()
