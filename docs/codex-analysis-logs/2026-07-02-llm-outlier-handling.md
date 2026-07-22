# Project Analysis Log: LLM Outlier Handling

- Date: 2026-07-02
- Owner: Codex
- Scope: `scripts/run_llm_ppl.py`, LLM result summaries, reports

## Context
- User request: Continue optimizing LLM evaluation, including how to handle outliers.
- Initial assumptions: Current script computes raw full-test PPL only; it likely does not preserve per-chunk loss distribution or distinguish NaN divergence from statistical outliers.

## Timeline

### 14:32 Step 1 - Start Outlier Audit
- Action: Created this analysis log before implementation.
- Evidence (files/commands/output): `date '+%Y-%m-%d %H:%M:%S %Z'` returned `2026-07-02 14:32:16 CST`.
- Observation: Need to preserve raw PPL as the primary metric while adding robust diagnostics for long-tail chunks and divergence.
- Adjustment: None.
- Rationale: For hardware non-ideal LLM evaluation, silently dropping outliers would hide true failures.
- Next: Inspect current PPL code, tests, and summaries.

### 14:34 Step 2 - Implement Raw/Robust Metrics
- Action: Added chunk-level PPL accounting, finite-only diagnostics, IQR high-loss outlier tagging, and trimmed PPL diagnostics to `scripts/run_llm_ppl.py`.
- Evidence (files/commands/output): `PYTHONPATH=src pytest -q tests/test_run_llm_ppl.py` returned `5 passed, 1 warning`.
- Observation: The primary `ppl` remains raw and becomes `NaN` when any chunk is nonfinite; `finite_ppl` and `trimmed_ppl` are diagnostic fields only.
- Adjustment: Added `llm_chunk_metrics.csv` per run so outlier decisions are auditable.
- Rationale: Do not hide real hardware-induced divergence, but provide enough evidence to distinguish divergence from a small number of high-loss chunks.
- Next: Update summaries and reports so downstream tables show status/outlier fields.

### 15:41 Step 3 - Extend Scope to Lower PPL
- Action: Re-ran all 22 formal full WikiText-2 LLM configurations with chunk diagnostics and updated the report table to keep the latest run per `(model, config)`.
- Evidence (files/commands/output): The latest `report/generated_results.tex` table has 22 full rows with `Raw PPL`, `Trimmed PPL`, `Chunks`, and `Flags`; Qwen2.5-3B DIMC p=1e-5 is `diverged,nonfinite=68`, and p=1e-6 is `diverged,nonfinite=1`.
- Observation: Outlier diagnostics explain failure modes but do not by themselves reduce raw PPL. TinyLlama DIMC full-network bit flips show 3-10 IQR outlier chunks, while Gemma clean also has natural outliers.
- Adjustment: Expand the work from outlier reporting to outlier-aware mitigation sweeps: use small-token runs to select layer-protection/ADC settings, then validate useful settings on full WikiText-2.
- Rationale: Lower raw PPL must come from hardware/path choices such as layer protection, lower alpha, higher ADC precision, or limiting DIMC fault scope; trimming only changes diagnostics and cannot be reported as a real accuracy improvement.
- Next: Add a reusable outlier summary artifact and run targeted LLM protection sweeps.

### 16:44 Step 4 - Small-Token Strategy Sweep
- Action: Ran 18 diagnostic LLM sweeps at `max_tokens=32768` on GPU 1 for AIMC layer protection, ADC bit-width/protection, and DIMC fault-scope settings.
- Evidence (files/commands/output): TinyLlama AIMC alpha=0.2 small PPL changed from 48.79 to 16.24 with first-8+lm_head protection and 11.32 when only `lm_head` was perturbed. Qwen AIMC alpha=0.2 changed from 36.76 to 26.15 with last-8+lm_head protection, while first-4/first-8 protection worsened PPL. TinyLlama alpha=0.2+ADC8 produced 7.24e4 PPL, and ADC6 with only `lm_head` perturbed produced 12.17.
- Observation: The mitigation is model/path dependent. Early-block protection helps TinyLlama, late-block protection helps Qwen, and low-bit ADC must be kept out of the transformer trunk if the goal is low PPL.
- Adjustment: Select representative improvements for full WikiText-2 validation instead of reporting small-token numbers as formal.
- Rationale: Small-token runs are useful for search but can be misleading as final metrics; full-test validation is needed for claims.
- Next: Run full WikiText-2 on selected low-PPL strategies and update report/audit artifacts.

### 16:56 Step 5 - Majority-Quantized Full Validation
- Action: Validated selected layer-protection strategies on full WikiText-2 and updated reports, tables, DOCX/PDF, and audit hashes.
- Evidence (files/commands/output): TinyLlama alpha=0.2 full AIMC PPL 57.67; protecting first4+lm_head keeps 126/155 modules wrapped and lowers PPL to 20.68; first8+lm_head keeps 98/155 wrapped and lowers PPL to 16.20. Qwen alpha=0.2 full AIMC PPL 37.50; last4+lm_head keeps 224/253 wrapped and lowers PPL to 30.50; last8+lm_head keeps 196/253 wrapped and lowers PPL to 26.53.
- Observation: The user preference that most layers should remain quantized changes the recommended point: only-lm_head/trunk-clean runs are diagnostic lower bounds, not main deployment choices.
- Adjustment: Added `Wrapped` to the formal LLM table, labeled trunk-clean as diagnostic, and generated `results/llm_quantized_strategy_summary.csv`.
- Rationale: PPL reductions should be interpreted jointly with the fraction of modules still on the AIMC/quantized path.
- Next: Treat future LLM optimization as a constrained search over PPL, wrapped fraction, and outlier/divergence status.

## Interim Summary
- What was confirmed: Raw PPL remains the formal metric; nonfinite chunk loss marks `eval_status=diverged`; `finite_ppl` and `trimmed_ppl` are diagnostic only. Layer protection can reduce LLM PPL without making most layers clean.
- What changed from initial plan: The work expanded from outlier handling to constrained PPL optimization under a majority-quantized requirement.
- Open risks or unknowns: The layer-protection sweeps are hand-designed; a future automated search could find better PPL/wrapped-fraction tradeoffs. DIMC full-network bit faults still require much lower error rates or stronger fault mitigation.
- Recommended next actions: Add automated sensitivity search over layer groups, include fixed ADC clip/k sweeps for LLMs, and evaluate ADC-LoRA or adapter-based recovery on the same raw-first PPL policy.

### 17:07 Step 6 - Strict Trunk Quantization Pivot
- Action: User tightened the requirement: except for `lm_head` and similar boundary modules, transformer trunk layers should still be quantized.
- Evidence (files/commands/output): Existing strict-ish rows show TinyLlama `protect=lm_head` has 154/155 wrapped modules but PPL 48.77, and Qwen `protect=lm_head` has 252/253 wrapped modules but PPL 38.20.
- Observation: Clean-block protection is no longer an acceptable main mitigation. Need quantized-path calibration knobs such as AIMC scale granularity, QAT/adapters, or hardware nonideality reduction.
- Adjustment: Added `--cubic-granularity` and `--channel-axis` to `scripts/run_llm_ppl.py` so strict trunk-quantized runs can test per-hidden-channel calibration without unwrapping blocks.
- Rationale: This keeps Linear modules on the AIMC wrapper while changing the calibration granularity of the analog transfer model.
- Next: Run strict small-token experiments comparing tensor scale, hidden-channel scale, token-axis scale, and compensation upper bound.

### 17:14 Step 7 - Strict Full Validation
- Action: Ran full WikiText-2 strict trunk-quantized validation for the best non-training calibration settings.
- Evidence (files/commands/output): TinyLlama alpha=0.2 with only `lm_head` excluded and hidden-channel scale reached PPL 16.48 with 154/155 modules wrapped. Qwen2.5-3B alpha=0.2 with only `lm_head` excluded and token-axis scale reached PPL 33.02 with 252/253 modules wrapped.
- Observation: Strict quantization can still improve PPL through scale calibration; this is not equivalent to cleaning transformer blocks.
- Adjustment: Updated `report/main.tex`, `report/report_docx_source.html`, `report/llm_imc_study.md`, and `results/llm_quantized_strategy_summary.csv` to separate strict trunk-quantized calibration from majority-layer clean-block protection.
- Rationale: The stricter user requirement makes wrapped fraction the primary constraint; PPL must be interpreted with that constraint.
- Next: Rebuild deliverables and audit hashes.

## Final Summary
- What was confirmed: Under the stricter rule, clean-block protection should not be the main method. The deployable path keeps transformer trunk `Linear` modules wrapped and changes calibration/noise/training settings on the quantized path.
- Best strict non-training results: TinyLlama improved from strict tensor-scale PPL 48.77 to hidden-channel-scale PPL 16.48 with 154/155 modules wrapped. Qwen2.5-3B improved from strict tensor-scale PPL 38.20 to token-axis-scale PPL 33.02 with 252/253 modules wrapped.
- Interpretation: AIMC scale granularity is model dependent; hidden-channel scale helped TinyLlama, while the Qwen hidden-channel setting diverged and token-axis scale was the usable strict setting.
- Remaining path to baseline-level PPL at fixed alpha=0.2: run QAT, LoRA, or ADC-aware adapters on the same wrapped model path. If the hardware/noise budget allows alpha=0.1, all-wrapped AIMC is already near the clean baselines on TinyLlama and Qwen.
