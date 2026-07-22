# Project Analysis Log: LLM Baseline PPL

- Date: 2026-07-02
- Owner: Codex
- Scope: `scripts/run_llm_ppl.py`, `scripts/summarize_runs.py`, LLM result artifacts, reports

## Context
- User request: LLM PPL should be close to the full-precision baseline.
- Initial assumptions: The earlier strict trunk-quantized results improved alpha=0.2 PPL but did not consistently reach clean-baseline PPL; a formal baseline-gap artifact is needed before claiming success.

## Timeline

### 23:12 Step 1 - Current LLM Gap Audit
- Action: Reviewed LLM evaluation script, run summarizer, backend model, existing full WikiText-2 results, and local model/data inventory.
- Evidence (files/commands/output): `scripts/run_llm_ppl.py` currently supports direct AIMC/DIMC wrapping and scale-granularity calibration; `results/summary_metrics.csv` shows clean TinyLlama PPL 10.22 and Qwen2.5-3B PPL 11.36. Existing strict alpha=0.2 calibrated rows are TinyLlama PPL 16.48 with 154/155 wrapped modules and Qwen PPL 33.02 with 252/253 wrapped modules.
- Observation: Alpha=0.1 all-wrapped AIMC is already near clean for TinyLlama and Qwen, but alpha=0.2 strict trunk-quantized PPL is not close enough, especially Qwen.
- Adjustment: Treat "near baseline" as a separate reporting gate requiring clean-baseline ratio/delta, not only lower absolute PPL.
- Rationale: The report must show whether the quantized/IMC result is close to its own clean model baseline while preserving wrapped fraction.
- Next: Add a baseline-gap summary artifact and run stronger near-baseline candidate evaluations.

### 23:19 Step 2 - Baseline-Gap Artifact and Compensated Full Runs
- Action: Added `scripts/summarize_llm_baseline_gap.py` with a TDD test, generated `results/llm_baseline_gap_summary.csv`, and ran full WikiText-2 strict alpha=0.2 compensated AIMC for TinyLlama and Qwen2.5-3B.
- Evidence (files/commands/output): `PYTHONPATH=src pytest -q tests/test_summarize_llm_baseline_gap.py tests/test_run_llm_ppl.py` returned `7 passed, 1 warning`. TinyLlama run `20260702-231907-llm-ppl-aimc-b31411f6` reported PPL 10.224348 with 154/155 modules wrapped. Qwen run `20260702-232415-llm-ppl-aimc-6b05df8d` reported PPL 11.362703 with 252/253 modules wrapped.
- Observation: Inverse-response compensation makes alpha=0.2 baseline-level for both TinyLlama and Qwen while preserving strict trunk quantization except `lm_head`. The uncorrected alpha=0.2 rows remain far from baseline.
- Adjustment: Report compensation as a calibrated inverse-response upper bound, and keep scale-only/alpha=0.1 rows as non-compensated evidence.
- Rationale: The user asked for LLM PPL near baseline, but the report must distinguish deployable no-compensation settings from an upper bound that assumes calibrated correction.
- Next: Rebuild PDF/DOCX, update audit metadata, and run final verification.

### 23:32 Step 3 - Add Third LLM Near-Baseline Evidence
- Action: Ran full WikiText-2 strict alpha=0.2 compensated AIMC for Gemma-2B and regenerated summary/gap tables.
- Evidence (files/commands/output): Gemma run `20260702-233205-llm-ppl-aimc-bd7e02a9` reported PPL 44.880998 with 126/127 modules wrapped, compared with clean PPL 44.903730. `scripts/summarize_llm_baseline_gap.py` then reported 6 near-baseline rows, including compensated TinyLlama, Qwen2.5-3B, and Gemma-2B.
- Observation: The inverse-response compensation upper bound is not specific to TinyLlama/Qwen; it also holds for the third local LLM measured in the report.
- Adjustment: Update report tables and summary text to present three-model near-baseline evidence.
- Rationale: The user previously asked to test multiple models, so the near-baseline claim should not rest on only two local LLMs.
- Next: Rebuild deliverables and refresh audit hashes again.

## Final Summary
- What was confirmed: Full WikiText-2 LLM PPL can be baseline-level under strict trunk-quantized AIMC when inverse-response compensation is enabled. TinyLlama reached 10.224348 versus clean 10.224196, Qwen2.5-3B reached 11.362703 versus clean 11.362018, and Gemma-2B reached 44.880998 versus clean 44.903730.
- What changed from initial plan: The work added a baseline-gap summary table rather than relying on absolute PPL values, then used it to show which rows are actually near clean baseline under a high wrapped-module fraction.
- Open risks or unknowns: The baseline-level alpha=0.2 rows assume the AIMC transfer function is calibrated and inverse compensation is allowed. Without that, alpha=0.2 remains far from baseline and needs QAT, LoRA, or ADC-aware adapters on the wrapped path.
- Recommended next actions: If compensation is disallowed, train low-rank adapters or QAT on the same wrapped model path and use `results/llm_baseline_gap_summary.csv` as the acceptance gate.
