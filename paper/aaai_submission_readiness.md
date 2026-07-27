# AAAI Submission Readiness

## Current Thesis

A completed-layer output quantizer is not an equivalent QAT surrogate for
low-bit ADC conversion at physical tile partial sums. Graph-exact training
optimizes the deployed function, while the four Base-FP/Adapted-FP/Clean-Q/HW
paths identify whether adaptation, operand quantization, or ADC conversion
causes the remaining error.

## Focused Scope

The paper uses ResNet-18 and DeiT-Small, complete ImageNet training and
validation, W8A8 operands, one uniform low-bit ADC width, 128-row physical
tiles, complete eligible-MAC coverage, and software seed 0. It compares output
QAT, vanilla graph QAT, RAOQ-G, and GEC-QAT. LLMs, DIMC, Jia BPBS, mixed
precision, protected layers, and compensation remain outside the main claim.

The single-seed protocol reports exact model-level results. It does not support
cross-seed robustness, optimization confidence intervals, statistical
significance, or a universal CNN/ViT family ordering.

## Evidence State

Verified now:

- placement counterexample and task-gradient derivation;
- first-error decomposition and bounded margin-flip constraints;
- exact hardware forward with ADC-free surrogate gradients;
- reference/vectorized CUDA parity;
- seven of eight full-data model-method cells;
- complete four-path reevaluation, ADC telemetry, and 100% mapped-MAC coverage
  for those seven cells.

Still pending:

- final source-fresh correctness gate after the focused changes;
- DeiT-Small GEC-QAT seed-0 full-data training and reevaluation;
- generated focused table and final claim audit.

No pending item may be filled with a pilot or another seed.

## Argument Order

1. Physical conversion placement defines the deployed function.
2. Output QAT and tile-graph QAT therefore optimize different forwards and
   task gradients.
3. Full-data accuracy confirms that the placement mismatch is material.
4. RAOQ-G can expand physical partial-sum tails under the shared low-bit-ADC
   contract.
5. Graph-exact QAT avoids that collapse; four-path constraints audit where the
   residual gap occurs.
6. Theoretical bounds and exact CUDA parity establish construct validity.

## Acceptance Rule

The paper may claim near-baseline GEC-QAT recovery only when both model rows
pass the predeclared 0.5-point Base-FP and adjacent-gap gates with 100% mapped
MACs. Strict improvement over vanilla graph QAT is reported separately. If
GEC-QAT does not improve both models, graph-exact QAT becomes the main method
and GEC-QAT is presented as a decision-path audit ablation; no post-hoc
hyperparameter sweep is used to change that outcome.

## Next Execution Order

1. finish focused source, summary, and manuscript consistency tests;
2. commit a clean source state and rebuild the correctness gate;
3. run only DeiT-Small GEC-QAT seed 0;
4. generate the eight-cell summary and ADC mechanism figure;
5. replace pending prose with audited evidence;
6. run the complete test, provenance, PDF, and claim audit.
