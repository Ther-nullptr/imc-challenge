# AAAI Submission Readiness

## Current Thesis

A completed-layer output quantizer is not an equivalent QAT surrogate for
low-bit ADC conversion at physical tile partial sums. GEC-QAT trains that
physical graph while explicitly constraining adaptation, W/A quantization,
and ADC-graph loss excess.

## Main-Paper Scope

- generic tiled AIMC only;
- two CNNs and two vision Transformers on ImageNet;
- W8A8 operands and one uniform low-bit ADC width per run;
- graph-exact placement, four matched risks, projected dual constraints;
- layer-output QAT, vanilla graph QAT, and coverage-matched RAOQ-G baselines;
- complete training and complete 50,000-image validation.

LLM, DIMC, Jia BPBS, mixed precision, protected layers, and compensation remain
outside the AAAI claim.

## Evidence State

Verified now:

- nearest-codebook placement counterexample and task-gradient derivation;
- exact telescoping in path-constraint values and gradients;
- positive quantizer-scale feasibility;
- generic reference/vectorized operator parity;
- exact hardware forward with ADC-free surrogate gradient;
- full-validation Base-FP anchors for ResNet-50 and DeiT-Small;
- deterministic 48-row matrix, artifact hashes, and fail-closed trace gates.

Still pending:

- source-fresh clean-tree correctness gate for the final code;
- ResNet-18 and Swin-Tiny full-validation FP anchors;
- all 48 full-data training rows;
- five complete hardware replays per checkpoint;
- final CNN/ViT cost and telemetry tables.

No pending item may be filled with a pilot number.

## Argument Order

1. Low-bit ADC efficiency creates an accuracy problem.
2. Physical conversion placement defines the deployed function.
3. Output-surrogate and tile-graph forwards induce different task gradients.
4. Hardware-only QAT does not reveal which upstream path gap is failing.
5. GEC-QAT constrains three exactly telescoping loss excesses.
6. Projected dual weights adapt to the active path violation.
7. Full-data four-model experiments test placement, recovery, transfer, and
   cost against RAOQ-G.

## Formal Launch Gate

Before any formal row starts:

- source fingerprint must match a clean-tree correctness gate;
- CPU suite and nearest-ADC reference/CUDA parity must pass;
- train and validation limits must be null;
- all four methods must be declared for all four models;
- three software seeds and five hardware states must be present;
- mapped-MAC coverage requirement must be 100%;
- dynamic validation ranges, protected layers, compensation, and per-layer ADC
  widths must be absent.

## Acceptance Rule

The paper may claim full-precision-baseline recovery only if GEC-QAT improves
both vanilla graph QAT and RAOQ-G on ResNet-50 and DeiT-Small, passes locked
mean and worst-seed thresholds on both, keeps every adjacent path gap within
threshold, and maps all eligible MACs. Transfer and architecture-family claims
additionally require complete ResNet-18 and Swin-Tiny matrices.

## Next Execution Order

1. finish source, paper, summary, and matrix consistency tests;
2. commit a clean source state and build the nearest-ADC correctness gate;
3. obtain full FP anchors for ResNet-18 and Swin-Tiny;
4. run correctness micro-gates for every model-method pair;
5. execute all primary-pair rows and seeds;
6. execute the unchanged transfer-pair rows and seeds;
7. replace `pending` cells only from gate-eligible artifacts.
