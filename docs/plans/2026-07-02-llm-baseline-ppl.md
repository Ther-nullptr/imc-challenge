# LLM Baseline PPL Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make LLM IMC perplexity results explicitly target and report closeness to clean baseline while preserving high quantized coverage.

**Architecture:** Keep raw PPL as the formal metric, compute per-model clean-baseline gaps from existing run artifacts, then add near-baseline candidate rows for strict or full-wrapped IMC configurations. Experiments should prefer quantized-path calibration or compensation/QAT-style recovery over unwrapping transformer blocks.

**Tech Stack:** Python, pandas, pytest, Hugging Face Transformers, local WikiText-2, existing AIMC/DIMC wrappers.

---

### Task 1: Baseline-Gap Summary

**Files:**
- Create: `scripts/summarize_llm_baseline_gap.py`
- Test: `tests/test_summarize_llm_baseline_gap.py`

**Step 1: Write the failing test**

Test that a clean row and an AIMC row for the same model produce a gap row with `ppl_ratio`, `ppl_delta`, `wrapped_fraction`, and `near_baseline`.

**Step 2: Run test to verify it fails**

Run: `PYTHONPATH=src pytest -q tests/test_summarize_llm_baseline_gap.py`

Expected: FAIL because the module/script does not exist.

**Step 3: Implement minimal summary code**

Read `results/summary_metrics.csv`, select full WikiText-2 LLM rows, identify latest clean baseline by model, compute candidate gaps, and write `results/llm_baseline_gap_summary.csv`.

**Step 4: Run tests**

Run: `PYTHONPATH=src pytest -q tests/test_summarize_llm_baseline_gap.py tests/test_run_llm_ppl.py`

Expected: PASS.

### Task 2: Near-Baseline Experiment Evidence

**Files:**
- Update: `results/llm_baseline_gap_summary.csv`
- Update: `report/llm_imc_study.md`
- Update: `report/main.tex`

**Step 1: Run strict/full-wrapped candidates**

Run full WikiText-2 candidates that can plausibly approach clean baseline:
- all-wrapped AIMC `alpha=0.1`
- strict `alpha=0.2` calibration rows
- strict `alpha=0.2 --compensate` as a calibrated inverse-response upper bound

**Step 2: Regenerate summaries**

Run `scripts/summarize_runs.py` and the new baseline-gap summary script.

**Step 3: Update reports**

Add clean PPL, candidate PPL, gap, wrapped fraction, and whether the result is near-baseline.

### Task 3: Verification

Run:
- `PYTHONPATH=src pytest -q tests`
- `python -m compileall -q src scripts`
- PDF/DOCX text checks for the near-baseline rows
- JSON audit validation
