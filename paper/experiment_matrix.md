# AAAI Full-Data Experiment Matrix

## 1. Evidence Rule

The AAAI paper uses only the generic tiled AIMC graph. Every model-quality row
uses all 1,281,167 ImageNet training images in the declared fine-tuning
schedule and all 50,000 validation images. A pilot may reject a broken setting,
but it cannot select the reported winner, fill a formal table cell, or be
pooled with full-data evidence.

Formal execution is blocked unless `results/paper/correctness_gate.json` is
source-fresh, clean-tree, and records passing CPU and reference/CUDA checks.

## 2. Models

| Role | Model | Family | Required final evidence |
|---|---|---|---|
| Primary | ResNet-50 | CNN | FP anchor and all direct methods |
| Primary | DeiT-Small | ViT | FP anchor and all direct methods |
| Transfer | ResNet-18 | CNN | FP anchor and locked transfer methods |
| Transfer | Swin-Tiny | ViT | FP anchor and locked transfer methods |

A cross-family claim requires both audited models in each family. Until then,
the wording is limited to named model pairs.

## 3. Deployment Contract

- generic tiled multi-bit partial sums;
- W8A8 operands;
- one uniform low-bit ADC width per run;
- ADC6 primary, ADC8 secondary, ADC4 stress only;
- 128 physical rows per tile;
- signed saturating codebook with floor conversion;
- training-calibrated fixed mapped ranges;
- all eligible `Conv2d` and `Linear` operators mapped for direct ranking;
- no dynamic inference range, mixed ADC precision, protected clean layers, or
  nonlinear inverse compensation.

Any changed item creates a different contract hash and cannot share a table
row.

## 4. Methods

| ID | Training graph | Matched coverage | Role |
|---|---|---:|---|
| `fixed_ptq` | physical tile graph | yes | calibration baseline |
| `output_qat` | completed-layer output ADC | yes | placement baseline |
| `vanilla_graph_qat` | physical tile graph | yes | graph-only baseline |
| `raoq_g` | physical tile graph | yes | strongest prior baseline |
| `gem_qat` | physical tile graph | yes | proposed method |

RAOQ-P follows the published boundary exceptions and native schedule. It is a
reproduction sanity check outside the coverage-matched ranking. RAOQ-G keeps
RAOQ's affine quantizer, A-shift, W-reshape, BitAug, and two stages while
matching the generic graph, ADC codebook, full data, mapped coverage, and
differentiated-forward budget.

## 5. Execution Order

### F0: Full-precision anchors

Evaluate all four pretrained checkpoints on all 50,000 validation images with
the exact preprocessing used by subsequent methods.

### F1: Placement

Run `output_qat` and `vanilla_graph_qat` on ResNet-50 and DeiT-Small at ADC6
for three software seeds. These runs differ only in ADC placement.

### F2: Primary effectiveness

Run `raoq_g` and `gem_qat` on the same primary pair and seeds. Reuse F1
baselines in the main table. Run `fixed_ptq` once per model because it has no
optimization seed.

### F3: Locked transfer

Without changing objective weights, range rules, tile size, ADC width, or
schedule, run `vanilla_graph_qat`, `raoq_g`, and `gem_qat` on ResNet-18 and
Swin-Tiny for three software seeds.

### F4: Precision and transfer-error boundary

After F1--F3 lock the claim, repeat the primary comparison at ADC8. ADC4 and
static/dynamic transfer errors are stress ablations and do not replace the
ADC6 main result.

## 6. Reevaluation

Each checkpoint is directly evaluated on:

1. Base-FP;
2. Adapted-FP;
3. Clean-Q;
4. hardware graph under five predeclared hardware seeds.

Report top-1/top-5, mean and sample standard deviation, worst hardware seed,
the three adjacent gaps, saturation, code utilization, SQNR/NMSE, signed LSB
error, operator coverage, profiled-MAC coverage, throughput, and peak memory.
No straight-through or detached replay is used for final metrics.

## 7. Acceptance Gates

GEM-QAT supports the main effectiveness claim only if:

- it improves both vanilla graph QAT and RAOQ-G on ResNet-50 and DeiT-Small;
- mean hardware top-1 is within 0.5 points of Base-FP on at least one CNN and
  one ViT;
- worst-seed hardware top-1 is within 1.0 point;
- each Base-FP/Adapted-FP/Clean-Q/HW adjacent gap is within 0.5 point;
- mapped eligible-MAC coverage is 100%;
- all required rows use full training and full validation.

Transfer is a separate claim and requires both ResNet-18 and Swin-Tiny. Failed
rows remain in the result manifest.

## 8. Required Artifacts

Every formal run stores config and contract hashes, source fingerprint,
checkpoint, train/validation dataset manifests, per-epoch metrics, direct
four-path reevaluation, ADC layer telemetry, operator/MAC coverage, environment,
artifact hashes, and terminal status. The matrix runner skips a row only when
the run key and every artifact hash match.
