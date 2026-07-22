import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_llm_outliers


def write_run(
    root: Path,
    name: str,
    *,
    model_path: str,
    backend: str,
    tokens: int,
    ppl: float,
    trimmed_ppl: float,
    eval_status: str = "ok",
    nonfinite_chunk_count: int = 0,
    outlier_chunk_count: int = 0,
    outlier_token_fraction: float = 0.0,
) -> None:
    run_dir = root / name
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "model_path": model_path,
                "backend": backend,
                "alpha": 0.2 if backend == "aimc" else 0.25,
                "activation_bits": 8,
                "bit_flip_prob": 1e-5 if backend == "dimc" else 0.0,
                "chunk_size": 512,
                "max_tokens": 0,
            }
        ),
        encoding="utf-8",
    )
    fields = [
        "backend",
        "tokens",
        "ppl",
        "trimmed_ppl",
        "eval_status",
        "chunk_count",
        "nonfinite_chunk_count",
        "outlier_chunk_count",
        "outlier_token_fraction",
        "max_chunk_nll",
    ]
    with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "backend": backend,
                "tokens": tokens,
                "ppl": ppl,
                "trimmed_ppl": trimmed_ppl,
                "eval_status": eval_status,
                "chunk_count": 4,
                "nonfinite_chunk_count": nonfinite_chunk_count,
                "outlier_chunk_count": outlier_chunk_count,
                "outlier_token_fraction": outlier_token_fraction,
                "max_chunk_nll": 9.0,
            }
        )
    (run_dir / "llm_chunk_metrics.csv").write_text("chunk_index,avg_nll\n0,1.0\n", encoding="utf-8")


def test_collect_latest_rows_keeps_divergence_as_failure(tmp_path):
    runs = tmp_path / "runs"
    write_run(
        runs,
        "20260702-100000-llm-ppl-dimc-old",
        model_path="/models/Qwen2.5-3B-Instruct",
        backend="dimc",
        tokens=20000,
        ppl=123.0,
        trimmed_ppl=120.0,
    )
    write_run(
        runs,
        "20260702-110000-llm-ppl-dimc-new",
        model_path="/models/Qwen2.5-3B-Instruct",
        backend="dimc",
        tokens=20000,
        ppl=float("nan"),
        trimmed_ppl=2.0e9,
        eval_status="diverged",
        nonfinite_chunk_count=1,
    )

    rows = analyze_llm_outliers.collect_latest_rows(runs)

    assert len(rows) == 1
    row = rows[0]
    assert row["experiment"] == "20260702-110000-llm-ppl-dimc-new"
    assert row["status_class"] == "diverged"
    assert math.isnan(row["raw_ppl"])
    assert row["recommended_action"].startswith("do_not_replace_raw_ppl")


def test_collect_latest_rows_marks_tail_heavy_runs(tmp_path):
    runs = tmp_path / "runs"
    write_run(
        runs,
        "20260702-100000-llm-ppl-dimc-tail",
        model_path="/models/TinyLlama_v1.1",
        backend="dimc",
        tokens=20000,
        ppl=1000.0,
        trimmed_ppl=800.0,
        outlier_chunk_count=3,
        outlier_token_fraction=0.02,
    )

    rows = analyze_llm_outliers.collect_latest_rows(runs)

    assert rows[0]["status_class"] == "tail_heavy"
    assert rows[0]["raw_trimmed_gap_pct"] == 20.0
