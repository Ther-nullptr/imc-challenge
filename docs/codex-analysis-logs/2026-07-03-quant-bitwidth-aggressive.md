# Project Analysis Log: Quantization Bitwidth and Aggressive Settings

- Date: 2026-07-03
- Owner: Codex
- Scope: IMC Challenge quantization/QAT results, reports, and scripts

## Context
- User request: Clarify current quantization bit widths, including GEMM and ADC; assess whether settings can be more aggressive; explain how the corresponding method should change.
- Initial assumptions: Current headline ImageNet runs likely use 8-bit weight/activation GEMM and mostly no ADC, while aggressive rows may include 6-bit W/A and ADC6. Need verify from current CSV/config files rather than rely on prior report memory.

## Timeline

### 00:18 Step 1 - Start Bitwidth Audit
- Action: Started a dedicated analysis log and plan.
- Evidence (files/commands/output): User objective asks for current GEMM and ADC bit widths plus more aggressive settings and method changes.
- Observation: The answer must separate formal full ImageNet rows from 2048-sample diagnostics and distinguish high-protection rows from high-coverage rows.
- Adjustment: Treat this as a results audit plus method recommendation, not just a prose answer.
- Rationale: Bitwidth claims are only useful if tied to run configs and coverage.
- Next: Extract current W/A, ADC, coverage, and accuracy rows from `results/summary_metrics.csv` and report tables.

### 00:24 Step 2 - Protected Low-Bit Diagnostics
- Action: Ran additional protected 2048-sample DeiT-Tiny diagnostics for lower W/A and ADC settings.
- Evidence (files/commands/output): W4A4+ADC6 dynamic reached 60.21% top-1; W4A4+ADC5 dynamic reached 57.81%; W6A6+fixed ADC5 clip=2.0 reached 62.65%.
- Observation: These rows have only about 7/74 wrapped modules because the first 11 ViT blocks and classifier are protected.
- Adjustment: Marked them as search diagnostics, not majority-layer deployment evidence.
- Rationale: The user wants most layers quantized, so low-coverage protected rows cannot be headline recommendations.
- Next: Run high-coverage diagnostics without layer protection.

### 00:25 Step 3 - High-Coverage Low-Bit Diagnostics
- Action: Ran 2048-sample diagnostics with no protected layers, hidden-channel scale, and 74/74 wrapped modules.
- Evidence (files/commands/output): W6A6+dynamic ADC6 reached 40.58% top-1 at alpha=0.1 and 19.87% at alpha=0.2; W6A6+fixed ADC5 clip=2.0 reached 0.78%; W4A4+dynamic ADC6 reached 0.59%.
- Observation: Low-bit plus ADC is much harder when every eligible module remains on the IMC/QAT path.
- Adjustment: Updated strategy to require ADC-aware QAT/calibration before claiming W6A6+ADC6 as a high-coverage solution.
- Rationale: Protected W6A6+ADC6 can be near baseline, but high-coverage W6A6+ADC6 needs stronger method support.
- Next: Incorporate the user's ADC6-only hardware constraint.

### 00:27 Step 4 - ADC6-Only Constraint
- Action: User rejected mixed ADC and specified the chip may only have a 6-bit ADC. Ran ADC6-only 2048-sample high-coverage diagnostics.
- Evidence (files/commands/output): W8A8+dynamic ADC6 reached 51.90%; W8A8+fixed ADC6 clip=2.0/4.0 reached 1.66%/10.94%; W6A6+fixed ADC6 clip=2.0/4.0 reached 1.07%/16.46%.
- Observation: Dynamic ADC6 shows signal, but a single fixed global ADC6 clip is badly mismatched to all-layer partial-sum distributions.
- Adjustment: Removed ADC5/mixed-ADC as recommendations in `report/quant_bitwidth_strategy.md`; kept ADC5 rows only as rejected historical diagnostics in `results/quant_bitwidth_aggressive_summary.csv`.
- Rationale: If ADC6 is the only hardware option, method design must optimize fixed ADC6 calibration/QAT rather than choose different ADC precisions.
- Next: Verify summaries and report artifacts.

## Interim Summary
- Current bitwidth: Vision QAT/GEMM defaults to W8A8, and the main full ImageNet rows mostly have ADC off.
- ADC6-only policy: Use ADC6 as a fixed hardware constraint for all IMC layers. `adc_mode=dynamic` is only an upper-bound diagnostic; deployable results need `adc_mode=fixed` with explicit clip or step.
- Majority-layer result: 74/74 W8A8 ADC-off channel-scale reaches 60.17% without compensation and 66.17% with calibrated inverse response. ADC6 high-coverage PTQ is not yet baseline-level.
- Recommended path: Start with 74/74 W8A8+fixed ADC6 calibration/QAT, then move to W6A6+fixed ADC6 after ADC6 recovery is validated. Do not use ADC5 or mixed-ADC under the user's chip constraint.

### 00:38 Step 5 - Low GEMM + High ADC Sweep
- Action: User requested concrete progress including low GEMM precision with high ADC bit-width. Ran 74/74 wrapped DeiT-Tiny 2048-sample sweeps for W6A6/W4A4 with ADC8/10/12 dynamic and fixed clip settings.
- Evidence (files/commands/output): W6A6 ADC-off reached 47.12%; W6A6+dynamic ADC8/10/12 reached 45.41%/46.29%/46.53%; W6A6+fixed ADC8 clip=8 reached 46.92%; W6A6+fixed ADC10 clip=8 reached 49.56%. W4A4 with ADC8/10/12 remained around 0.3%-0.8%.
- Observation: W6A6 is a viable low-GEMM search point when ADC is 8/10 bits. W4A4 is GEMM-limited under high-coverage PTQ even with high ADC.
- Adjustment: Added `--adc-clipaug-factors` and `--adc-clipaug-weight` to `scripts/run_imagenet_qat.py` so QAT can train against fixed ADC range drift without changing ADC bit-width.
- Rationale: High ADC bit-width helps only if fixed ADC range is calibrated and trained; augmentation should model clip/step uncertainty rather than mixed ADC precision.
- Next: Run short QAT on the best W6A6 high-ADC point.

### 00:42 Step 6 - ClipAug QAT Diagnostic
- Action: Ran high-coverage W6A6+fixed ADC10 clip=8 QAT with clean-teacher KL, clip augmentation factors 0.9/1.0/1.1, and W-reshape.
- Evidence (files/commands/output): `results/runs/20260703-004245-imagenet-qat-qat_finetune-aimc-f4ab453f` reached 53.91% top-1 and 79.35% top-5 on 2048 ImageNet samples with 74/74 wrapped modules.
- Observation: The QAT diagnostic improves over the PTQ W6A6+fixed ADC10 clip=8 point (49.56%) by 4.35 top-1 points.
- Adjustment: Added `results/low_gemm_high_adc_sweep.csv` with 24 rows and updated `report/quant_bitwidth_strategy.md`, `report/main.tex`, and `results/quant_bitwidth_aggressive_summary.csv`.
- Rationale: The best concrete route for low GEMM plus high ADC is now W6A6+fixed ADC10 clip calibration plus clipaug/distill QAT.
- Next: Verify tests, summaries, and rebuilt report artifacts.

### 00:48 Step 7 - Full Validation for Best Low-GEMM High-ADC Row
- Action: Re-ran the best W6A6+fixed ADC10 clip=8 clipaug/distill QAT setting with full ImageNet validation.
- Evidence (files/commands/output): `results/runs/20260703-004839-imagenet-qat-qat_finetune-aimc-67892659` reached 54.678% top-1 and 79.086% top-5 on 50,000 validation images, with 74/74 wrapped modules.
- Observation: The full validation result is close to the 2048-sample diagnostic and gives a formal full-dataset number for the low-GEMM high-ADC route.
- Adjustment: Added the full row to `results/low_gemm_high_adc_sweep.csv` and `results/quant_bitwidth_aggressive_summary.csv`; updated reports to distinguish 2048 diagnostics from full validation.
- Rationale: Earlier user guidance requires final reporting on full datasets, not only small subsets.
- Next: Rebuild report artifacts and run full verification.
