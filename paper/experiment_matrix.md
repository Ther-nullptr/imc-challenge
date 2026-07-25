# AAAI Full-Data Experiment Matrix

## 1. Evidence Rule

The paper uses only the generic tiled AIMC graph. Every learned row traverses
all 1,281,167 ImageNet training images in its declared schedule and every
reported metric uses all 50,000 validation images. Pilots may reject broken
settings but cannot select a winner, fill a formal cell, or be pooled with
full-data evidence.

Formal execution is blocked unless `results/paper/correctness_gate.json` is
source-fresh, clean-tree, and records passing CPU and reference/CUDA checks.

## 2. Models

| Role | Model | Family | Required formal evidence |
|---|---|---|---|
| Primary | ResNet-50 | CNN | FP anchor and all four methods |
| Primary | DeiT-Small | ViT | FP anchor and all four methods |
| Transfer | ResNet-18 | CNN | FP anchor and all four methods |
| Transfer | Swin-Tiny | ViT | FP anchor and all four methods |

The transfer models do not receive a reduced method subset. A family-level
claim requires both complete models in each family.

## 3. Deployment Contract

- generic tiled multi-bit partial sums;
- W8A8 operands;
- one uniform low-bit ADC width per run;
- one declared 6-bit instance of low-bit ADCs for the main comparison;
- 128 physical rows per tile;
- signed saturating codebook with nearest conversion;
- training-calibrated, validation-frozen mapped ranges with clip multiplier 4;
- all eligible `Conv2d` and `Linear` operators mapped;
- no dynamic validation range, mixed ADC precision, protected layers, or
  nonlinear inverse compensation.

Any changed item creates a different contract hash and cannot share a table
row. RAOQ-P's published floor contract remains a separate reproduction.

## 4. Formal Methods

| ID | Training graph | Schedule | Role |
|---|---|---|---|
| `layer_output_qat` | completed-layer output ADC | one full epoch | placement baseline |
| `vanilla_graph_qat` | physical tile graph | one full epoch | graph-only baseline |
| `raoq_g` | physical tile graph | one clean + one ADC epoch | strongest prior baseline |
| `gec_qat` | physical tile graph + four audit paths | one full epoch | proposed method |

Every model-method pair uses software seeds 0, 1, and 2. The matrix therefore
contains `4 models x 4 methods x 3 seeds = 48` source runs. Every source run
then receives one complete 50,000-image hardware replay. The paper hardware
graph has no sampled error term, so its forward is seed invariant; software
seeds remain the replication unit. GEC-QAT's extra paths and RAOQ-G's longer
schedule are reported as method cost; the paper does not claim equal training
FLOPs.

## 5. Execution Order

### F0: Full-precision anchors

Evaluate all four pretrained checkpoints on all 50,000 validation images with
the exact preprocessing used by all subsequent methods.

### F1: Correctness micro-gates

For every model and method, verify finite outputs/gradients, physical placement,
contract reconstruction, complete mapped coverage, and resumable trace
materialization before launching a full epoch.

### F2: Primary pair

Run all four methods and all three software seeds on ResNet-50 and DeiT-Small.
Do not select GEC settings from full-validation outcomes.

### F3: Locked transfer pair

Run the unchanged four-method matrix on ResNet-18 and Swin-Tiny. Objective,
dual controls, range rule, tile size, ADC width, and schedule remain locked.

### F4: Optional boundaries

Only after F0-F3 are complete may other ADC widths or transfer errors be run.
They are separate stress studies and cannot replace the declared low-bit main
cell.

## 6. Reevaluation

Each checkpoint is directly evaluated on:

1. Base-FP;
2. Adapted-FP;
3. Clean-Q;
4. the deterministic physical hardware graph under predeclared seed 101.

Report top-1/top-5, mean and sample standard deviation across software seeds,
three adjacent loss and accuracy gaps, harmful-transition constraints,
saturation, code utilization,
SQNR/NMSE, signed LSB error, operator/MAC coverage, throughput, and peak
memory. Final metrics never use the detached training merge.

## 7. Acceptance Gates

GEC-QAT supports the main method claim only if:

- it is within 0.5 top-1 point of the stronger direct baseline on both primary
  models; strict gains are reported separately when observed;
- mean hardware top-1 is within 0.5 points of Base-FP on both primary models;
- every adjacent four-path top-1 gap is within 0.5 point;
- eligible mapped-MAC coverage is 100%;
- all required rows use complete training and complete validation.

Transfer is a separate claim and requires complete ResNet-18 and Swin-Tiny
matrices. Failed rows remain in the result manifest.

## 8. Required Artifacts

Every formal run stores config and contract hashes, clean source fingerprint,
checkpoint, train/validation manifests, per-epoch metrics, path-dual traces,
four-path reevaluation, ADC telemetry, operator/MAC coverage, runtime/memory,
environment, artifact hashes, and terminal status. A row is reusable only when
its run key and every artifact hash match.
