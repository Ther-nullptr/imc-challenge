# AAAI Submission Readiness

## Current Thesis

The paper now has one thesis: a completed-layer output quantizer is not an
equivalent training surrogate for low-bit ADC conversion at physical tile
partial sums. GEM-QAT trains and audits the generic tiled graph that deployment
executes.

## Main-Paper Scope

- generic tiled AIMC only;
- CNN and vision Transformer ImageNet experiments only;
- W8A8 operands and one uniform low-bit ADC width per run;
- graph-exact placement, matched four-path controls, and CUDA execution;
- output-QAT, vanilla graph-QAT, and coverage-matched RAOQ-G baselines;
- complete training and complete 50,000-image validation.

Material outside this scope remains an engineering archive and is not used to
support the AAAI claim.

## Evidence State

Verified now:

- placement counterexample and gradient-mask derivation;
- floor ADC codebook and positive scale feasibility;
- generic reference/vectorized operator parity;
- full-validation Base-FP anchors for ResNet-50 and DeiT-Small;
- deterministic matrices, artifact hashes, and fail-closed correctness gate.

Still pending:

- full-data output-QAT versus graph-QAT placement rows;
- full-data GEM-QAT versus RAOQ-G rows;
- complete ResNet-18 and Swin-Tiny transfer;
- formal clean-tree correctness gate tied to the final source;
- final cost table at declared CNN and ViT shapes.

No pending item may be filled with a pilot number.

## Argument Order

1. Low-bit ADC efficiency creates an accuracy problem.
2. Physical conversion placement defines the deployed function.
3. Output-surrogate and tile-graph forwards and gradients are non-equivalent.
4. GEM-QAT optimizes the physical graph with a matched Clean-Q control.
5. Base-FP and Adapted-FP expose hidden model drift.
6. Full-data CNN/ViT experiments test placement, method gain, transfer, and
   cost against RAOQ-G.

## Formal Launch Gate

Before any formal row starts:

- source fingerprint must match the clean-tree gate;
- CPU suite and floor-ADC reference/CUDA parity must pass;
- train and validation limits must be null;
- at least three software seeds and five hardware states must be declared;
- mapped-MAC coverage requirement must be 100%;
- dynamic ranges, protected layers, compensation, and per-layer ADC widths
  must be absent.

## Acceptance Rule

The paper may claim near-baseline recovery only if GEM-QAT improves both
vanilla graph-QAT and RAOQ-G on the primary CNN/ViT pair, reaches the locked
mean and worst-seed accuracy thresholds, keeps all adjacent four-path gaps
within threshold, and maps all eligible MACs. Transfer and architecture-family
claims require the second full-data CNN/ViT pair.

## Next Execution Order

1. audit and add the ResNet-18 local checkpoint and full FP anchor;
2. complete F1 placement on ResNet-50/DeiT-Small;
3. complete F2 RAOQ-G/GEM-QAT primary comparison;
4. freeze all method settings;
5. run F3 ResNet-18/Swin-Tiny transfer;
6. run ADC8 and cost ablations only after the ADC6 main matrix is complete;
7. replace `pending` table cells only from gate-eligible artifacts.
