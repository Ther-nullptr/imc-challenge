# AAAI Focused Full-Data Experiment Matrix

## 1. Evidence Rule

The paper uses only the generic tiled AIMC graph. Every learned row traverses
all 1,281,167 ImageNet training images in its declared schedule, and every
reported metric uses all 50,000 validation images. Pilots may reject broken
settings but cannot select a winner or fill a formal cell.

Formal execution is blocked unless `results/paper/correctness_gate.json` is
source-fresh, clean-tree, and records passing CPU and reference/CUDA checks.

## 2. Focused Models

| Model | Family | Formal evidence |
|---|---|---|
| ResNet-18 | CNN | FP anchor and all four methods |
| DeiT-Small | ViT | FP anchor and all four methods |

ResNet-50 and Swin-Tiny distribution profiles and completed runs are
supplementary. The two focused models support model-level comparisons, not a
universal CNN-versus-ViT claim.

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

RAOQ-P's published floor contract remains a separate reproduction. The main
RAOQ-G row uses the shared generic graph and complete mapped coverage.

## 4. Methods and Seed Rule

| ID | Training graph | Schedule | Role |
|---|---|---|---|
| `layer_output_qat` | completed-layer output ADC | one full epoch | placement baseline |
| `vanilla_graph_qat` | physical tile graph | one full epoch | graph-exact baseline |
| `raoq_g` | physical tile graph | one clean + one ADC epoch | strongest prior baseline |
| `gec_qat` | physical tile graph + four audit paths | one full epoch | constrained variant |

Every model-method pair uses software seed 0, producing eight source runs.
Each checkpoint receives one complete deterministic hardware replay under
seed 101. Exact values are reported without cross-seed standard deviations,
confidence intervals, or statistical-significance claims.

## 5. Execution Order

1. Evaluate both pretrained checkpoints on all 50,000 validation images.
2. Verify finite outputs/gradients, physical placement, contract
   reconstruction, complete mapped coverage, and resumable traces.
3. Run the four methods on ResNet-18 and DeiT-Small with seed 0.
4. Reevaluate Base-FP, Adapted-FP, Clean-Q, and HW on all validation images.
5. Summarize ADC telemetry and apply the eight-cell evidence gate.

No additional optimization seed or validation-selected hyperparameter sweep is
launched to reverse an unfavorable result.

## 6. Reporting and Acceptance

Each row reports exact Base-FP, Adapted-FP, Clean-Q, and HW top-1/top-5;
adjacent gaps; saturation; conversion-weighted layer SQNR; operator/MAC
coverage; throughput; and peak memory. Final metrics never use the detached
training merge.

GEC-QAT reaches the predeclared near-baseline gate only if hardware top-1 is
within 0.5 point of Base-FP, every adjacent path gap is within 0.5 point, and
eligible mapped-MAC coverage is 100%. Strict improvement over vanilla graph
QAT and RAOQ-G is a separate observed-result gate. Failed rows remain visible.

## 7. Required Artifacts

Every formal run stores config and contract hashes, clean source fingerprint,
checkpoint, dataset manifests, metrics, path-dual traces, four-path
reevaluation, ADC telemetry, coverage, runtime/memory, environment, artifact
hashes, and terminal status. When an earlier source-fresh rerun exists for the
same model/method/seed, the timestamp-latest complete reevaluation is selected
independently of its score and the older row is counted as superseded.
