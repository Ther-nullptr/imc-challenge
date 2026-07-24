# AAAI Experiment Matrix

This file is the authoritative experiment protocol for the paper. It separates
small-data screening from full-data evidence and makes CNN and ViT results the
primary empirical basis. LLM experiments test token-level outliers and scale
transfer; they do not replace visual evidence.

## 1. Dataset Lock

| Dataset | Training | Evaluation | Local source | Formal use |
|---|---:|---:|---|---|
| ImageNet-1k | 1,281,167 images | 50,000 images | `/data/ImageNet` | CNN/ViT headline results |
| WikiText-2 | declared complete train split | every valid test target | `data/llm` | LLM transfer and token-tail analysis |

Formal ImageNet QAT must use the complete training set and evaluate all 50,000
validation images. The label files are `/data/ImageNet/train.txt` and
`/data/ImageNet/val.txt`. Any non-null `--train-limit` or `--val-limit` makes a
run pilot-only, regardless of its accuracy.

## 2. Model Roles

| Role | Model | Family | Local model path | Required final status |
|---|---|---|---|---|
| Dense ablation | DeiT-Tiny | ViT | `/home/wyj24/models/deit-tiny-patch16-224` | Complete train/eval for the locked low-bit-ADC method |
| Headline CNN | ResNet-50 | CNN | `/home/wyj24/models/resnet-50` | Complete train/eval, 3 software seeds |
| Headline ViT | DeiT-Small | ViT | `/home/wyj24/models/deit-small-patch16-224` | Complete train/eval, 3 software seeds |
| Architecture transfer | Swin-Tiny | hierarchical ViT | `/home/wyj24/models/swin-tiny-patch4-window7-224` | Full-data locked-method transfer |
| Token-tail development | TinyLlama-1.1B | decoder LLM | `/home/wyj24/models/TinyLlama_v1.1` | Complete train/eval under the locked generic graph |
| Scale transfer | Mistral-7B-v0.1 | decoder LLM | `/home/wyj24/models/mistral-7b-v0.1` | Complete eval and full-data QAT transfer after TinyLlama lock |

ResNet-50 must be localized and its clean pretrained top-1 verified before any
IMC result is accepted. Instruction-tuned Qwen and the current Gemma checkpoint
remain diagnostics until their clean WikiText protocol passes audit.

## 3. Evidence Stages

| Stage | ImageNet budget | Seeds | Decision |
|---|---:|---:|---|
| V0 wiring | 8 train / 8 val | 1 | Model loads, output convention, coverage and ADC telemetry work |
| V1 screening | 2,048 train / 2,048 disjoint val | 1 | Reject bad ranges, tile sizes and unstable objectives |
| V2 confirmation | 50,000 train / complete 50,000 val | 1 | Lock method and hyperparameters without touching final formal seeds |
| V3 formal | complete train / complete val | 3 software x >=5 hardware | Paper-quality result |

No V0--V2 top-1 value enters the abstract or main result table. A V2 run may
select a configuration, but V3 must restart from the same pretrained checkpoint
with predeclared seeds.

## 4. Quantization Contract

Primary configuration:

- hardware instance: `generic_tile`;
- operand precision: W8A8;
- ADC precision: one uniform low-bit ADC setting per run;
- main ADC widths: 4, 6, and 8 bits;
- row tiles: 128 primary, 32/64/256 ablation;
- the generic hardware-`k` model uses the declared physical row count for every
  tile, including a partially occupied final tile;
- ADC code rounding is part of the graph contract and never changed silently;
- all eligible `Linear` and `Conv2d` modules mapped;
- no protected clean layers, mixed ADC precision, dynamic inference range,
  nonlinear inverse compensation, or separate digital LoRA output;
- bias added after digital tile reconstruction;
- static range and transfer state frozen before validation;
- dynamic read state advances per read.

Quantized coverage and physical mapping coverage are separate metrics. RAOQ-P
keeps its published first/last digital exceptions while still quantizing those
operators; RAOQ-G and the headline proposed rows map every eligible operator.

W6A6 is a secondary stress setting after the W8A8/ADC6 method is locked. W4A4
is a failure-boundary experiment and does not need to meet the near-baseline
gate.

## 5. RQ0: Construct Validity

### Required tests

1. Hand-computable single- and multi-tile Linear/Conv results.
2. Layer-output surrogate versus physical partial-sum conversion counterexample.
3. Bias placement, grouped Conv lowering, CPU/CUDA output parity and gradient
   parity.
4. Static state replay, dynamic state advance and independent per-layer streams.
5. Full model module/parameter/profiled-MAC coverage for ResNet-50, DeiT-Tiny,
   DeiT-Small and Swin-Tiny.
6. External trend checks against an independent generic AIMC simulator where
   equivalent settings can be constructed.

### Acceptance

- deterministic reference parity within the declared dtype tolerance;
- no unwrapped eligible MACs;
- telemetry is collected at partial-sum conversion nodes, not completed layer
  outputs;
- output-surrogate and graph results differ on the designed counterexample.

## 6. RQ1: Full-Data CNN and ViT Effectiveness

### Headline table rows

For ResNet-50 and DeiT-Small, evaluate the following under identical W/A bits,
ADC bits, coverage and data:

| ID | Configuration | Range/configuration | Training objective |
|---|---|---|---|
| FP | Unadapted pretrained | none | none |
| CQ | Clean W/A quantized | ADC disabled | none |
| N-ADC | Naive graph ADC | global static | none |
| LMSE | Local calibration | per-layer MSE/percentile | none |
| V-GQAT | Vanilla graph QAT | locked LMSE | mean task/KD |
| RAOQ-P | Published-protocol RAOQ sanity check | paper-compatible | A-shift + W-reshape + BitAug |
| RAOQ-G | Coverage-matched RAOQ on the declared graph | locked LMSE | A-shift + W-reshape + BitAug |
| EGC-C | Graph configuration only | proposed graph score | none |
| EGC-R | Graph risk only | locked LMSE | four-state controls + hardware-excess risk |
| EGC-QAT | Complete method | proposed graph score | four-state controls + hardware-excess risk |
| RAOQ-G+EGC | Orthogonality check | proposed graph score | RAOQ components + EGC-QAT |

RAOQ-P is not a direct winner if it protects first/last layers or changes
coverage. The complete method must beat LMSE, V-GQAT, RAOQ-G, EGC-C, and EGC-R
to support its incremental components. Improvement over N-ADC alone, or only
for RAOQ-G+EGC, is insufficient.

### RAOQ protocol lock

RAOQ-P follows the published ResNet-50 W8A8 recipe: a 40-epoch LSQ+ stage
without ADC quantization uses batch 256, SGD with momentum 0.9 and weight decay
`1e-4`, initial learning rate `0.002` with cosine annealing, and the layer-summed
quantized-weight kurtosis penalty with `lambda_kappa=0.00011`. The penalty is
computed from the active LSQ-quantized `QW`, with population standard deviation,
rather than a second dynamic-absmax quantizer. Its per-tensor affine activation
quantizer `QX(x; sx, beta)` is MSE-initialized and learned in this stage. A
second 40-epoch stage starts from that exact checkpoint, changes the array
operand to `QX(x)-2^(bx-1)`, and applies the corresponding digital offset
correction; it does not calibrate a new activation quantizer. The ADC uses the paper's
`clip(floor(y/delta_a), -2^(ba-1), 2^(ba-1)-1)` and physical-array
`delta_a` derived from `k=4`. The target ADC loss is combined with one
uniformly sampled BitAug loss from offsets `{-1,+1,+2}`; `lambda_b` starts at 1
and follows a cosine schedule to zero. Published per-tensor CNN quantization,
512-row hardware setting, and first/last layer mapping exceptions are retained
and reported, so RAOQ-P is a reproduction check rather than a coverage-matched
competitor.

RAOQ-G preserves the two-stage algorithm but replaces only the deployment
contract. Its clean-Q stage and all direct methods use the same W8A8 operand
quantizers, all-eligible mapping, data order, optimizer budget, task/KD loss, and
saved initialization state. The state path and SHA-256 are recorded in every
stage-two artifact. W-reshape is a layer sum in stage one. Stage two uses the
declared generic graph, one uniform target ADC width, floor rounding, a
physical `tile_rows` value in the hardware-`k` equation, semantically valid
static A-shift, and one uniformly sampled neighboring BitAug precision per iteration;
for target ADC6 the candidates are ADC5/7/8. The target remains ADC6 at
deployment, so this training augmentation is not mixed-ADC inference.

The executable protocol exposes these as distinct, mutually checked variants:
`published` requires first/last digital exceptions and 512 physical rows in
the ADC stage; `coverage_matched` rejects those exceptions and uses the generic
row count declared for every direct method. Both require hardware `k=4`.

At the stage boundary, the final clean-stage activation-quantizer hash must
equal the initial ADC-stage hash. Enabling A-shift changes only the code shift
and digital reconstruction. Any new affine-bound or symmetric-range
calibration is forbidden because it changes `QX` and confounds RAOQ with a new
operand quantizer. LSQ/LSQ+ parameter gradients use `1/sqrt(N_F Q_P)` scaling.
Positive steps use the equivalent coordinate `s=exp(rho)` and quantizer
parameters use independently declared, zero-weight-decay optimizer groups.
This is a numerical implementation control, not a method component; its
learning-rate factors must be locked before V3. The schema-v3 stage hash
includes these scale coordinates and the mapped/digital execution path.
Small-batch pilots may linearly scale the learning rate, but such runs are
screening diagnostics and never count as the published RAOQ-P schedule.

Formal ranking additionally matches the number of differentiated forwards.
Until that compute-matched control is present, a native two-forward RAOQ-G
pilot and a four-state EGC-QAT pilot may screen stability but cannot establish
superiority. Training throughput, peak memory, optimizer steps, target-hardware
forwards, auxiliary forwards, and total differentiated forwards are reported.

### Method identity lock

`EGC-QAT` in the main table refers only to the fixed, predeclared objective in
Eq. (4) of `paper/sections/method.tex`: hardware task/KD loss, matched Clean-Q
and Adapted-FP controls, and hardware-excess CVaR on the declared graph. One
shared coefficient set, scheduler, teacher, source checkpoint protocol, and
forward budget is frozen before V3. Architecture-specific fixed weights cannot
be combined post hoc into one method row.

Projected-dual variants with `kl`, `loss_excess`, or `hybrid` path constraints
are named ablations, not aliases for `EGC-QAT`. Current 8192/2048 pilots do not
improve ResNet-50 and DeiT-Small consistently, so they cannot replace the
fixed-definition main method without a new V2 lock and a fresh formal matrix.
Every formal `config.json` must record an immutable method-version string and
the full objective specification; rows with different definitions are never
pooled.

### Headline gate

At W8A8 with ADC6 or ADC8:

- at least one CNN and one ViT are within 0.5 top-1 percentage points of FP;
- each Base-FP to Adapted-FP, Adapted-FP to Clean-Q, and Clean-Q to HW mean
  top-1 gap is at most 0.5 point;
- worst hardware seed is within 1.0 point;
- eligible-MAC coverage is at least 99% and every exception is enumerated;
- the complete method improves its direct baselines with a 95% interval that
  excludes zero, or the paper reports the result as a gap reduction rather than
  a match.

## 7. RQ2: Mechanism and Tail Ablations

Run dense ablations on DeiT-Tiny and confirm the principal trend on ResNet-50:

1. completed-layer ADC surrogate versus execution-graph ADC;
2. absolute static range versus mapped normalized range;
3. percentile, local MSE, gradient projection, and hybrid configuration score;
4. mean task loss, raw-loss CVaR, and hardware-excess CVaR;
5. `lambda_CQ` and `lambda_FP` alone and together, reporting all three terms in
   the Base-FP/Adapted-FP/Clean-Q/HW gap decomposition;
6. RAOQ A-shift, W-reshape, and BitAug separately, RAOQ-G, EGC-QAT, and their
   combination under an equal differentiated-forward budget;
7. original pretrained teacher versus adapted clean-Q teacher;
8. `tau in {0.75, 0.90, 0.95}` and `K in {1, 2, 4}`;
9. quantization-only, static-transfer-only, read-noise-only, and locked joint
   nonideality;
10. row tiles 32/64/128/256;
11. ADC4/6/8 and W8A8/W6A6;
12. SmoothQuant or clipping initialization alone versus initialization plus
    graph-conditioned QAT where the model family supports it.

Required mechanism plots report top-1 gap, saturation, code utilization,
conversion NMSE/SQNR, signed mean ADC error in LSB, and the upper tail of
per-example hardware-excess CE. Floor-versus-nearest is a mechanism control:
nearest is not labeled RAOQ, and neither control may change the physical range.

## 8. RQ3: Transfer

### Visual transfer

After choosing all hyperparameters on DeiT-Tiny and ResNet-50, transfer the
locked ADC6 method without per-model validation tuning to:

- DeiT-Small for scale transfer;
- Swin-Tiny for architecture transfer.

Train-only range calibration remains allowed because it is part of deployment;
objective weights, candidate range set, tile policy and epochs remain locked.

### LLM transfer

TinyLlama and Mistral use the same generic tiled ADC contract. Report original
FP, matched adapted FP, clean-Q, mean-QAT and graph-conditioned QAT. Evaluate all
valid WikiText-2 test targets and verify

`PPL_hw / PPL_cq = exp(mean token hardware-excess NLL)`.

LLM results explain token-tail behavior and outlier handling. They do not
replace the CNN/ViT headline pair.

## 9. RQ4: BPBS Architecture Case Study

Keep Jia-style BPBS in a separate table. Report:

- the physical 8-bit prototype setting as a measurement-grounded sanity check;
- lower ADC widths only as counterfactual configurations;
- row count, `N_FS`, tiles, conversions per output/MAC and ideal/nonideal state;
- exact-count and non-exact configurations;
- task result, count-node SQNR/NMSE and explicit bit-plane CUDA cost.

Do not average BPBS results with generic tiled-AIMC results.

## 10. RQ5: Cost

Report end-to-end values for each headline model:

- QAT images/s and peak allocated/reserved memory;
- number of hardware and clean forwards per step;
- range-calibration wall time;
- complete-validation images/s;
- checkpoint and range metadata size.

Report generic and BPBS operator microbenchmarks separately with exact shapes,
dtypes and parity errors. No operator timing is called an end-to-end speedup.

## 11. Formal Run Template

The locked generic run has this shape; `<MODEL>`, `<SEED>` and method flags are
expanded by the matrix launcher:

```bash
PYTHONPATH=src python scripts/run_imagenet_qat.py \
  --model-path <MODEL> \
  --method-id EGC-QAT \
  --train-root /data/ImageNet/train \
  --train-label-file /data/ImageNet/train.txt \
  --val-root /data/ImageNet/ILSVRC2012_img_val \
  --val-label-file /data/ImageNet/val.txt \
  --mode qat_finetune \
  --backend aimc \
  --aimc-datapath generic_tile \
  --generic-implementation vectorized \
  --generic-max-partial-elements <LOCKED_PARTIAL_BUDGET> \
  --input-bits 8 --weight-bits 8 --adc-bits 6 \
  --linear-input-granularity static \
  --input-range-calibration-batches <LOCKED_RANGE_BATCHES> \
  --input-range-std-alpha <LOCKED_INPUT_ALPHA> \
  --input-range-calibration-quantile <LOCKED_INPUT_QUANTILE> \
  --input-range-observer-max-samples <LOCKED_INPUT_OBSERVER_SAMPLES> \
  --adc-mode fixed --adc-range-model mapped \
  --adc-clip <LOCKED_ADC_MULTIPLIER> --tile-rows 128 \
  --calibrate-adc-gain-shifts \
  --adc-gain-shift-candidates=-3,-2,-1,0,1,2 \
  --range-calibration-batches <LOCKED_CONFIG_BATCHES> \
  --range-reconstruction-weight 1.0 \
  --range-saturation-weight 1.0 \
  --weight-programming-noise-std <LOCKED_PROGRAMMING_STD> \
  --adc-gain-mismatch-std <LOCKED_GAIN_STD> \
  --adc-offset-mismatch-std-lsb <LOCKED_OFFSET_STD> \
  --adc-inl-std-lsb <LOCKED_INL_STD> \
  --adc-read-noise-std-lsb <LOCKED_READ_STD> \
  --formal-full-data \
  --epochs <LOCKED_EPOCHS> --batch-size <LOCKED_BATCH> --lr <LOCKED_LR> \
  --optimizer <LOCKED_OPTIMIZER> --momentum <LOCKED_MOMENTUM> \
  --weight-decay <LOCKED_WEIGHT_DECAY> --lr-scheduler <LOCKED_SCHEDULER> \
  --distill-weight <LOCKED_KD_WEIGHT> \
  --clean-quant-weight <LOCKED_CQ_WEIGHT> \
  --fp-preservation-weight <LOCKED_FP_WEIGHT> \
  --cvar-weight <LOCKED_EXCESS_WEIGHT> --cvar-tau <LOCKED_TAU> \
  --hardware-states-per-batch 2 \
  --static-hardware-seeds 11,17,23,29,31 \
  --record-adc-metrics \
  --seed <SEED> \
  --save-checkpoint \
  --results-dir results/runs_formal_vision
```

Each finalized checkpoint is then evaluated without gradient surrogates under
the predeclared hardware seeds:

```bash
PYTHONPATH=src python scripts/reevaluate_imagenet_qat_checkpoint.py \
  <SOURCE_RUN> \
  --hardware-seeds 11,17,23,29,31 \
  --record-adc-metrics \
  --results-dir results/runs_formal_vision_reeval

PYTHONPATH=src python scripts/summarize_formal_vision_qat.py \
  --runs-dir results/runs_formal_vision_reeval \
  --output-dir results/formal
```

Before execution, the locked experiment manifest must contain non-oracle range
parameters, the deterministic bounded-quantile observer size, epochs, batch
size, optimizer, momentum, weight decay, learning-rate schedule, learning rate,
teacher, Clean-Q, FP-preservation and risk weights, and the exact software
commit. Formal results are invalid if any of those are chosen
from the 50,000-image validation metrics, if either training or reevaluation
uses a dirty worktree, or if software seeds use different source/evaluation
commits.

## 12. Expected Artifacts

Each run must produce:

- `config.json`, `env.json` and dataset manifests;
- per-epoch train/validation metrics;
- `coverage_summary.json` and `coverage_layers.csv`;
- per-layer ADC telemetry and aggregate telemetry;
- hardware-seed metrics including mean/std/worst;
- direct Base-FP, Adapted-FP and Clean-Q controls from checkpoint reevaluation;
- `gap_decomposition.json` with adaptation, W/A and graph-hardware terms;
- checkpoint for QAT runs;
- artifact hashes;
- the Git commit hash and dirty-worktree state.

Formal aggregation belongs under `results/formal/vision_*` and must retain
failed/diverged rows. Only aggregate CSV/JSON and small diagnostic tables are
tracked by Git; run directories and checkpoints remain ignored.
