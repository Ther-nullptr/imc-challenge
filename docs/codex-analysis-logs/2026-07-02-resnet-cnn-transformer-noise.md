# Project Analysis Log: ResNet and CNN-vs-Transformer Noise

- Date: 2026-07-02
- Owner: Codex
- Scope: ImageNet sensitivity scripts, local vision models, report artifacts

## Context
- User request: Ask whether ResNet has been studied and how noise affects CNNs versus Transformers differently.
- Initial assumptions: Existing formal vision results emphasize DeiT/Swin Transformer models; ResNet/CNN evidence may be missing and should be added with the same AIMC/DIMC evaluation framework before making a report-level claim.

## Timeline

### 23:36 Step 1 - Start Audit
- Action: Started a dedicated analysis log and planned to inspect local models, scripts, prior report rows, and primary literature.
- Evidence (files/commands/output): User objective is `resnet有研究吗？噪声对cnn和transformer的影响有什么不同？`.
- Observation: The answer needs both empirical evidence and careful mechanism-level interpretation, because architecture differences can be confounded by model size, training recipe, normalization, and layer protection policy.
- Adjustment: Treat ResNet as a missing experimental axis rather than just a discussion paragraph.
- Rationale: The report already has multiple Transformer rows; a CNN claim needs at least one CNN/ResNet run or a clear statement that it remains untested.
- Next: Inspect local model inventory and vision evaluation code.

### 23:52 Step 2 - Add Torchvision ResNet Path
- Action: Added `--model-source torchvision` support to `scripts/run_imagenet_sensitivity.py`, with a logits wrapper and torchvision preprocessing collate.
- Evidence (files/commands/output): `PYTHONPATH=src pytest -q tests/test_run_imagenet_sensitivity.py tests/test_run_imagenet_qat.py` passed after the RED test failures were fixed.
- Observation: `/home/wyj24/models` did not contain ResNet weights, but torchvision had cached/downloadable ResNet-50 weights.
- Adjustment: Use torchvision ResNet-50 for CNN evidence, while keeping local HuggingFace models for existing Transformer rows.
- Rationale: This avoids pretending local model inventory contains CNN baselines and gives a real CNN comparison under the same wrapper.
- Next: Run ResNet sensitivity and add coverage accounting.

### 00:08 Step 3 - Quantization Coverage Constraint
- Action: Added `module_coverage` and `coverage_metric_fields` to `src/imc_challenge/instrumentation.py`; connected coverage fields to ImageNet sensitivity, ImageNet QAT, and LLM PPL scripts.
- Evidence (files/commands/output): New metrics rows contain `quantizable_modules`, `wrapped_modules`, `unwrapped_modules`, and `wrapped_module_ratio`; relevant tests pass.
- Observation: The prior protected DeiT-Tiny result reaches baseline but only wraps 25/74 eligible modules for protect-first8, and 7/74 for protect-first11.
- Adjustment: Treat high-protection results as no-compensation sensitivity/resource-allocation evidence, not as the main answer to "most layers quantized".
- Rationale: The user's coverage constraint requires explicit wrapped/eligible accounting.
- Next: Validate strict high-coverage QAT paths.

### 00:19 Step 4 - Strict High-Coverage Full ImageNet Runs
- Action: Added QAT/CIM support for `cubic_granularity` and `channel_axis`, then ran full ImageNet DeiT-Tiny with 74/74 eligible modules wrapped.
- Evidence (files/commands/output): `results/runs/20260702-235514-imagenet-qat-ptq_eval-aimc-11721503` gives 60.172% top-1 for all-layer channel-scale AIMC without inverse response; `results/runs/20260702-235911-imagenet-qat-ptq_eval-aimc-73bcb32b` gives 66.174% top-1 with calibrated inverse response, both with 74/74 wrapped.
- Observation: Full-coverage no-compensation PTQ still misses baseline by 6.35 percentage points; calibrated inverse response recovers to within 0.35 points of clean baseline.
- Adjustment: Report the result as a conditional conclusion: if inverse compensation is disallowed, high coverage needs further QAT/adapter/RAOQ-style training; if calibrated transfer correction is allowed, all eligible layers can stay on the quantized/IMC path.
- Rationale: This is the most honest resolution of the user's "baseline plus most layers quantized" requirement.
- Next: Add ResNet/CNN comparison and update report artifacts.

### 00:22 Step 5 - ResNet/CNN Evidence
- Action: Re-ran ResNet-50 sensitivity with coverage fields.
- Evidence (files/commands/output): `results/runs/20260703-000752-imagenet-aimc-867b2022` reports 54/54 wrapped, 2048 samples, clean top-1 80.3223%, alpha=0.1 top-1 67.4805%.
- Observation: ResNet/CNN accuracy degrades strongly under the same input cubic nonlinearity, so hardware noise sensitivity is not only a Transformer phenomenon.
- Adjustment: Added a CNN-vs-Transformer mechanism paragraph: CNN noise remains local at first but weight sharing repeats it spatially; Transformer Q/K/V/MLP perturbations globally mix through attention and can amplify through softmax/LayerNorm/residual depth.
- Rationale: Literature on input corruptions cannot be directly transferred to internal AIMC/DIMC noise; the report should separate those claims.
- Next: Verify report generation, tests, and audit.
