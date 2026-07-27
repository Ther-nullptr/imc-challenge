# Focused Single-Seed AAAI Design

## 1. Decision

The AAAI artifact uses one predeclared software seed and two representative
architectures: ResNet-18 for CNNs and DeiT-Small for vision transformers. Every
learned row still traverses all 1,281,167 ImageNet training images in its
declared schedule, and every reported task metric still uses all 50,000
validation images.

The main comparison retains four methods:

1. completed-layer output QAT;
2. vanilla graph-exact QAT;
3. coverage-matched RAOQ-G;
4. the proposed GEC-QAT.

ResNet-50 and Swin-Tiny distribution profiles and already completed runs remain
supplementary evidence. No new multi-model or repeated-seed matrix is required.

## 2. Paper Thesis

The paper centers one hardware-software mismatch:

```text
sum_t Q_ADC(p_t) != Q_ADC(sum_t p_t).
```

QAT that converts only a completed layer output therefore optimizes a different
forward function from a tiled accelerator. GEC-QAT trains the deployed
partial-sum graph and controls the three adjacent decision degradations along
Base-FP, Adapted-FP, Clean-Q, and HW.

The strongest empirical statement is model-specific: under one uniform
low-bit-ADC contract with complete mapped-MAC coverage, GEC-QAT recovers
hardware accuracy close to the full-precision checkpoint while RAOQ-G can fail
catastrophically because its activation shift expands physical partial-sum
tails. CNN and ViT telemetry is used to explain different failure modes rather
than to claim universal family ordering.

## 3. Evidence Contract

The main deployment instance uses W8A8 operands, a uniform 6-bit instance of
low-bit ADCs, nearest conversion, 128 physical rows per tile, frozen
training-calibrated mapped ranges, and clip multiplier 4. All eligible
`Conv2d` and `Linear` operators are mapped; protected layers, mixed ADC
precision, dynamic validation ranges, and inverse compensation are excluded.

Software seed 0 is the sole learning seed and hardware seed 101 names the
deterministic replay. The manuscript reports exact single-run values and does
not report seed standard deviations, confidence intervals over optimization
runs, statistical significance, or cross-seed robustness. Image-level
telemetry distributions may still be summarized descriptively.

## 4. Main Evidence

The compact main table contains two model blocks and four method rows. Each row
reports Base-FP, Adapted-FP, Clean-Q, HW top-1, the hardware gap to Base-FP,
ADC saturation, SQNR, mapped-MAC coverage, and training cost.

The paper answers three questions:

1. Does physical conversion placement change full-data task quality?
2. Can path-constrained graph-exact QAT recover the low-bit-ADC hardware gap?
3. Why do RAOQ-G and GEC-QAT behave differently on the CNN and ViT graphs?

CUDA parity and speed are implementation evidence, not a fourth research
story. The placement counterexample, first-error bound, bounded margin
surrogate, and exact-forward detached surrogate gradient remain the complete
theoretical chain.

## 5. Result Interpretation

The Base-FP to HW gap is decomposed through Adapted-FP and Clean-Q. A method is
not described as recovering the baseline if it obtains hardware accuracy by
destroying the adapted full-precision or clean-quantized paths.

RAOQ-G is interpreted under the same generic mapped graph, not under its
published boundary exceptions. Its A-shift, W-reshape, affine activation
quantizer, BitAug, and two-stage schedule remain prior-work components. High
saturation with high code utilization is evidence of dynamic-range clipping,
not insufficient code use. Layer telemetry identifies whether CNN convolution
stages or ViT attention/MLP projections dominate the failure.

GEC-QAT is evaluated against the stronger of output QAT and vanilla graph QAT,
not only against RAOQ-G. Claims distinguish:

- reaching or approaching Base-FP;
- improving graph fidelity over output placement;
- avoiding RAOQ-G's hardware collapse;
- preserving Adapted-FP and Clean-Q.

## 6. Writing Structure

The seven-page paper follows a result-first flow:

1. Introduction: placement mismatch, why ordinary QAT and RAOQ are
   insufficient, and the observed recovery headline.
2. Problem: one generic tiled AIMC graph and one deployment contract.
3. Method: four matched paths, harmful-transition constraints, and detached
   exact-forward training.
4. Analysis: noncommutation, accumulated ADC error, first-error bound, and
   bounded surrogate gradients.
5. Experiments: construct validity, two-model main table, RAOQ failure
   telemetry, and minimal ablation/cost evidence.
6. Limitations: one software seed, two representative architectures, and a
   deterministic ADC instance.

Captions state conclusions first. The paper uses full paragraphs and avoids
turning simulator breadth, LLM work, DIMC, BPBS, or CUDA engineering into
competing contributions.

## 7. Completion Criteria

The focused paper is complete when:

- all eight model-method rows use full ImageNet training and validation, or a
  failed row is explicitly retained as a failed baseline;
- ResNet-18 and DeiT-Small each have a complete GEC-QAT seed-0 reevaluation;
- every main row has 100% eligible mapped-MAC coverage;
- four-path controls and ADC telemetry are extracted into a deterministic
  result table;
- prose and captions match the evidence without cross-seed or family-wide
  claims;
- tests, correctness gate, result provenance, and the compiled PDF pass the
  final audit.
