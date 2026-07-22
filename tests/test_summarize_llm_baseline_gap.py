import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import summarize_llm_baseline_gap


def test_build_gap_summary_marks_near_baseline_with_wrapped_fraction():
    rows = [
        {
            "experiment": "20260702-000000-llm-ppl-clean-aaaa",
            "backend": "clean",
            "model_path": "/models/TinyLlama",
            "ppl": 10.0,
            "tokens": 10000,
            "max_tokens": 0,
            "wrapped_modules": 0,
            "eval_status": "ok",
        },
        {
            "experiment": "20260702-000001-llm-ppl-aimc-bbbb",
            "backend": "aimc",
            "model_path": "/models/TinyLlama",
            "alpha": 0.1,
            "ppl": 11.2,
            "tokens": 10000,
            "max_tokens": 0,
            "wrapped_modules": 100,
            "eval_status": "ok",
        },
        {
            "experiment": "20260702-000002-llm-ppl-aimc-cccc",
            "backend": "aimc",
            "model_path": "/models/TinyLlama",
            "alpha": 0.2,
            "ppl": 18.0,
            "tokens": 10000,
            "max_tokens": 0,
            "wrapped_modules": 98,
            "eval_status": "ok",
        },
    ]

    summary = summarize_llm_baseline_gap.build_gap_summary(pd.DataFrame(rows))

    near = summary[summary["ppl"].eq(11.2)].iloc[0]
    far = summary[summary["ppl"].eq(18.0)].iloc[0]
    assert near["clean_ppl"] == 10.0
    assert near["ppl_delta"] == 1.2
    assert near["ppl_ratio"] == 1.12
    assert near["wrapped_fraction"] == 1.0
    assert near["near_baseline"] is True
    assert far["near_baseline"] is False


def test_build_gap_summary_prefers_quantizable_modules_as_wrapped_denominator():
    rows = [
        {
            "experiment": "20260702-000000-llm-ppl-clean-aaaa",
            "backend": "clean",
            "model_path": "/models/TinyLlama",
            "ppl": 10.0,
            "tokens": 10000,
            "max_tokens": 0,
            "wrapped_modules": 0,
            "quantizable_modules": 100,
            "eval_status": "ok",
        },
        {
            "experiment": "20260702-000001-llm-ppl-aimc-bbbb",
            "backend": "aimc",
            "model_path": "/models/TinyLlama",
            "alpha": 0.2,
            "ppl": 11.0,
            "tokens": 10000,
            "max_tokens": 0,
            "wrapped_modules": 81,
            "quantizable_modules": 100,
            "eval_status": "ok",
        },
    ]

    summary = summarize_llm_baseline_gap.build_gap_summary(pd.DataFrame(rows))

    row = summary.iloc[0]
    assert row["max_wrapped_modules"] == 100
    assert row["wrapped_fraction"] == 0.81
    assert row["near_baseline"] is False
