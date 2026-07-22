# AAAI Paper Reorganization: Execution-Graph-Conditioned IMC-QAT

## 1. Decision

The paper will use one central thesis:

> Under uniform low-bit ADC precision and near-complete eligible-MAC coverage,
> IMC-QAT must optimize the values converted at the physical ADC nodes of the
> target execution graph, rather than quantizing a completed layer output.

The recommended title is:

> **Execution-Graph-Conditioned QAT for In-Memory Computing with Low-Bit ADCs**

The execution graph is the organizing abstraction. Hardware-constrained
configuration search and matched hardware-excess risk are the algorithmic
operations defined on that abstraction. CUDA kernels and the Jia-style BPBS
implementation are enabling and validation evidence, not independent method
claims.

This choice replaces the current title-level emphasis on "tail-robust QAT."
The strongest completed formal result is an ideal BPBS exact-count case, where
deterministic ADC rounding and clipping are zero. It therefore cannot establish
the effectiveness of a tail objective. Tail-risk language can return to the
title only after generic nonideal full-data experiments directly show a
significant advantage over mean-QAT and raw-loss CVaR.

## 2. Research Question and Answer

### Research question

How can one train neural networks for IMC accelerators with low-bit ADCs when
different dataflows convert different internal quantities, while retaining one
uniform ADC precision, mapping almost all eligible matrix computation, and
avoiding clean-layer bypass or nonlinear inverse compensation?

### One-sentence answer

Compile each mapped operator into an explicit ADC execution graph, select only
hardware-supported graph configurations using task-aligned conversion error,
and train the deployed graph against a matched clean-quantized path so that the
optimized loss measures degradation added by ADC and nonideality nodes.

### Scope

The primary hardware-general instance is a tiled multi-bit AIMC path in which
each row-tile partial sum is converted before digital accumulation. A Jia-style
BPBS graph is a separate architecture case study in which every binary
population count is converted before two's-complement digital reconstruction.
Their metrics must never be pooled as observations from one noise model.

## 3. Innovation Hierarchy

### 3.1 Core contribution: graph-conditioned IMC-QAT contract

For each mapped operator, the hardware contract specifies:

1. the physical ADC nodes and the values presented to them;
2. signed or unsigned codebooks and digital reconstruction order;
3. mapping-static state and read-dynamic state with separate lifetimes;
4. the finite set of deployable range, reference, or row-partition controls;
5. conversion telemetry and eligible-MAC coverage.

This is more than inserting an ADC fake quantizer after a layer. The training
objective, calibration variable, random state, gradients, and coverage are all
conditioned on this graph. A simulator alone is not claimed as an AAAI method;
the contribution is that configuration and QAT are defined over the same
deployable graph used at evaluation.

### 3.2 Algorithmic contribution: matched graph-risk optimization

The algorithm has two coupled parts:

1. **Hardware-constrained configuration selection.** Enumerate only controls
   exposed by the target graph. Rank candidates using reconstructed conversion
   error projected onto downstream task sensitivity, with local NMSE,
   saturation, and hardware-cost safeguards.
2. **Matched hardware-excess QAT.** Compare a hardware forward with a
   clean-quantized forward using identical W/A precision, adapted weights,
   dropout realization, and mapped-layer coverage. Optimize task/distillation
   loss and a risk functional of the per-sample or per-token excess loss.

Gradient sensitivity, CVaR, LoRA, SmoothQuant, clipping, distillation, STE, and
noise injection are not individually novel. The defensible distinction is
their graph-conditioned use on hardware-added loss under a fixed deployable ADC
contract. Claims about this distinction require direct ablations.

### 3.3 Analytical contribution

The analysis should establish mechanisms, not promise baseline performance:

1. **Placement non-equivalence.** In general,
   `sum_t Q(p_t) != Q(sum_t p_t)`; therefore a layer-output surrogate changes
   both clipping and rounding behavior. The same argument applies more strongly
   to BPBS, where signed reconstruction occurs after unsigned count conversion.
2. **Generic ADC error decomposition.** Per-node error consists of bounded
   unsaturated rounding plus positive/negative clipping excess; tile-level
   reconstruction accumulates these errors before downstream propagation.
3. **Mapped-range equivariance.** Normalizing a generic range by frozen DAC and
   mapped weight scales preserves ideal code assignment under positive channel
   rescaling, but does not make a multiplier transferable across tile sizes,
   ADC widths, or dataflows.
4. **BPBS exact-count condition.** If `(2^b_adc - 1) / N_FS` is an integer and
   active rows do not exceed `N_FS`, ideal population counts are represented
   exactly. This is architecture-specific and does not remove transfer error or
   read noise.
5. **PPL identity.** On the same token set,
   `PPL_hw / PPL_cq = exp(mean_i d_i)`, where `d_i` is token hardware-excess
   NLL. Since upper-tail CVaR is at least the empirical mean, it yields a direct
   upper surrogate for the matched PPL ratio. This motivates, but does not prove
   the optimization benefit of, hardware-excess CVaR.
6. **Downstream propagation.** First-order logit error is the sum of downstream
   Jacobian projections of graph-node reconstruction error. This motivates the
   configuration score and classification-margin/token-NLL diagnostics.

### 3.4 Enabling contribution: scalable exact operators

Reference implementations define numerical semantics. CUDA-vectorized paths
must pass output and gradient parity before timing. Operator speedups are
reported at exact shapes and never described as end-to-end QAT acceleration.
The BPBS integer-matmul shortcut applies only under the ideal exact-count
condition; nonideal transfer, read noise, and telemetry retain explicit planes.

### 3.5 Prior work used only as components or baselines

The paper must not relabel the following as contributions:

- RAOQ A-shift, W-reshape, BitAug, or ADC-LoRA;
- Analog Foundation Models static DAC ranges, original-model distillation,
  forward-only weight noise, or channel clipping;
- SmoothQuant, OmniQuant, QuaRot, learned clipping, or ordinary STE;
- generic first-order sensitivity or loss-aware quantizer calibration;
- CUDA fake quantization by itself.

## 4. Claim Ladder

### Level A: currently supported

- the two implemented execution graphs obey their stated conversion placement,
  codebook, bias placement, and static/dynamic random-state contracts in tests;
- reference and CUDA paths agree at the reported operator shapes;
- the BPBS exact-count theorem agrees with synthetic sweeps and full-model
  observer telemetry;
- one full-data TinyLlama ideal BPBS case passes the matched control gate at
  complete eligible-MAC coverage.

### Level B: diagnostic only

- mapped ranges, static outlier handling, discrete references, and row
  partition reduce generic TinyLlama pilot error;
- Gemma and Qwen one-seed full-data rows expose protocol or preservation
  failures;
- smoke runs prove model routing and memory viability.

### Level C: required before the submission can claim method effectiveness

- generic tiled-AIMC full-data results on at least one CNN and one ViT;
- transfer evidence on a second ViT family or scale, without using LLM results
  as a substitute for visual architecture diversity;
- at least one full-data language model whose clean/base protocol is valid;
- direct mean-QAT versus raw-CVaR versus hardware-excess-CVaR ablation;
- downstream configuration score versus local-MSE/percentile calibration;
- multiple software and hardware seeds, full eligible-MAC coverage, and locked
  train-only calibration;
- end-to-end training overhead and evaluation throughput.

### Forbidden claims in the current evidence state

- "reaches full precision across models or hardware";
- "tail QAT produces the TinyLlama BPBS result";
- "381.62x faster QAT";
- "validated low-bit silicon";
- "Jia's prototype uses a 6-bit ADC";
- "generic AIMC and BPBS share one ADC error model."

## 5. AAAI Narrative

### Abstract: five moves

1. State the low-bit ADC/full-coverage deployment problem.
2. Identify the missed modeling object: architecture-dependent conversion
   nodes rather than layer outputs.
3. State the graph-conditioned configuration and matched-excess method.
4. Give only completed, correctly scoped evidence.
5. State the current boundary between simulator/operator validation and generic
   method effectiveness.

The abstract must not use a narrow exact-count result as evidence that the tail
objective works.

### Introduction: four paragraphs

1. **Motivation and constraint.** Low-bit ADCs improve the IMC efficiency
   envelope, but full-coverage deployment exposes every mapped partial result to
   the converter.
2. **Technical gap.** A layer-output quantizer can move, merge, or eliminate
   physical conversions and cannot represent persistent versus transient
   errors. This invalidates both evaluation and gradients.
3. **Method insight.** Treat the dataflow as an ADC execution graph, optimize
   only supported graph controls, and measure hardware-added loss relative to a
   matched clean-quantized path.
4. **Contributions.** Give three contributions whose wording maps directly to
   one method section and one experiment question each.

### Related work: compare assumptions

Organize by three assumptions rather than by a list of systems:

1. ordinary W/A and LLM outlier quantization assume the quantized tensor is the
   deployed interface;
2. ADC/output QAT models a converter but often assumes one completed-MVM output
   interface;
3. AIMC simulators and hardware papers specify dataflows and nonidealities but
   do not necessarily provide task-aligned graph-conditioned QAT.

Each paragraph ends with the exact remaining gap. Recent sensitivity-aware and
loss-aware quantization must be cited so that first-order calibration is not
presented as unprecedented.

### Problem and method

Introduce the abstract execution graph first, then instantiate generic tiled
AIMC and BPBS in parallel. Keep all architecture definitions in the problem
section. The method section then contains only:

1. graph-constrained configuration selection;
2. matched forward construction;
3. hardware-excess risk objective;
4. scalable reference-equivalent execution.

### Analysis

Use proposition-style statements tied to experimental tests. Remove theory that
is not used to select a method, predict a trend, or validate implementation.
The main text retains placement non-equivalence, mapped-range behavior, BPBS
exactness/noise trade-off, and the PPL identity. Longer proofs belong in the
appendix.

### Experiments

Organize around research questions, not around the chronology of completed
runs:

- **RQ0: Is the measurement instrument construct-valid?** Reference tests,
  external trend checks, graph telemetry, and CUDA parity.
- **RQ1: Does graph-conditioned QAT improve full-data CNN and ViT quality?**
  The generic tiled-AIMC headline table pairs ResNet-50 with DeiT, using FP,
  clean-Q, naive ADC, RAOQ components, mean-QAT, and the complete method.
- **RQ2: What causes the gain?** Range-score and risk-objective ablations plus
  hardware-excess NLL/accuracy-tail curves.
- **RQ3: Does the method transfer across visual architectures and scales?**
  Evaluate DeiT-Small and Swin-Tiny after locking the method on ResNet-50 and
  DeiT-Tiny. LLMs provide an additional token-level outlier transfer study, not
  the only task evidence.
- **RQ4: Does the abstraction transfer across execution graphs?** Separate
  Jia-style BPBS table with physical 8-bit sanity and explicitly
  counterfactual low-bit configurations.
- **RQ5: What does fidelity cost?** End-to-end throughput/memory plus scoped
  operator benchmarks.

Pilot failures stay in an appendix or an internal evidence report. They may
motivate design choices but cannot occupy the main result table.

### Conclusion

Repeat the narrowest claim supported by the main generic table. State that the
graph contract is hardware-general while each instantiated codebook and control
set is hardware-specific. List simulator-to-silicon transfer as the primary
limitation.

## 6. Experiment Matrix

### 6.1 Development and formal stages

| Stage | Data | Seeds | Purpose | Claim status |
|---|---:|---:|---|---|
| Operator | Synthetic matrices | deterministic + 5 hardware | semantics, parity, telemetry | construct validity |
| Pilot | 2k--128k samples/tokens | 1 | reject configurations | no quality claim |
| Confirmation | 50k ImageNet train or medium LM split | 1--2 | lock hyperparameters | no headline claim |
| Formal | complete declared train/eval | 3 software x >=5 hardware | final inference | headline eligible |

The final validation/test set is evaluated only after configuration and
hyperparameters are frozen. Failed and diverged formal runs remain in the
aggregate.

### 6.2 Models and datasets

The local model inventory and complete ImageNet-1k installation support the
intended architecture diversity:

- vision development: DeiT-Tiny;
- vision headline pair: ResNet-50 (CNN) and DeiT-Small (ViT);
- vision transfer: Swin-Tiny (hierarchical ViT), with DeiT-Tiny retained for
  dense ablations;
- language: TinyLlama-1.1B as the development model, with Mistral-7B-v0.1 or
  Llama-2-7B as a base-model scale transfer and one separately validated family
  as an external transfer.

The final visual report uses all 1,281,167 ImageNet training images for QAT and
all 50,000 validation images for evaluation. Fixed 2,048-sample subsets are
screening tools only. LLM evidence is complementary and cannot satisfy the CNN
or ViT requirements.

Instruction-tuned Qwen and the anomalous Gemma checkpoint cannot support a main
WikiText claim until tokenizer, sequence protocol, and unadapted base PPL pass a
clean-control audit.

### 6.3 Quantization and hardware axes

- operands: W8A8 primary, W6A6 stress, W4A4 failure boundary;
- uniform ADC precision per run: 4, 6, and 8 bits in the main sweep, with 5 and
  7 bits optional for trend plots;
- generic row tiles: 32, 64, 128, and 256 where memory permits;
- nonideal settings: ADC quantization only, static transfer only, read noise
  only, programming variation only where device mapping supports it, and a
  locked joint setting;
- coverage: module, parameter, and profiled eligible-MAC coverage;
- BPBS: row count, `N_FS`, tile count, conversions/MAC, and physical versus
  counterfactual ADC status.

### 6.4 Main baseline table

Every main-model row uses the same operands, ADC precision, mapped modules,
training data, and evaluation protocol:

1. unadapted FP;
2. matched adapted FP;
3. clean W/A quantization with ADC/nonideality disabled;
4. naive fixed hardware range, no QAT;
5. percentile or local-MSE calibration;
6. reproduced RAOQ components compatible with the target graph;
7. mean hardware QAT;
8. graph configuration only;
9. hardware-excess risk only;
10. complete graph-conditioned method.

Dynamic range, mixed ADC precision, protected clean layers, and nonlinear
inverse compensation are oracle diagnostics and never participate in the main
ranking.

### 6.5 Mechanism ablations

- layer-output ADC surrogate versus physical graph placement;
- absolute range versus mapped normalized range;
- local MSE, gradient projection, and hybrid score;
- mean loss, raw-loss CVaR, and hardware-excess CVaR;
- original FP teacher versus adapted clean-Q teacher;
- with and without full-precision preservation loss;
- `tau`, risk weight, and hardware-state count `K`;
- static-state persistence versus incorrectly resampled static noise;
- generic tile rows and BPBS row partitions;
- SmoothQuant/clipping initialization alone versus initialization plus method.

The first four ablations are mandatory because they directly test the claimed
novelty. A component is removed from the contribution list if it does not beat
its direct baseline with confidence intervals.

### 6.6 Metrics and statistics

Task metrics are ImageNet top-1/top-5 and complete-token NLL/PPL. Report visual
gaps in percentage points and language gaps as both `Delta NLL` and PPL ratio.
For every stochastic setting report mean, sample standard deviation, worst
hardware seed, and a 95% interval.

Mechanism metrics include ADC saturation, positive/negative clipping, code
utilization, conversion SQNR/NMSE, high input quantiles, per-token hardware
excess NLL quantiles, and the identity check
`PPL_hw/PPL_cq == exp(mean excess NLL)` within numerical tolerance.

Efficiency metrics include calibration time, QAT tokens/s or images/s, peak
memory, number of extra forwards, evaluation throughput, and separately labeled
operator latency.

### 6.7 Pre-registered claim gates

- vision near-baseline: W8A8 with a 6- or 8-bit ADC is within 0.5 top-1 points
  of FP on at least one CNN and one ViT; worst hardware seed is within 1.0
  point; eligible-MAC coverage is near 100%;
- language near-baseline: `Delta NLL <= 0.02` or PPL ratio `<= 1.02` against the
  matched adapted-FP control, while the unadapted base control is not degraded
  beyond its separately declared preservation threshold;
- method effectiveness: complete method significantly improves over mean-QAT
  and local-MSE range selection, not merely over naive ADC;
- architecture transfer: generic and BPBS each satisfy their own gates; they
  are never averaged into one success rate.

Failure to pass a gate changes the verb from "matches" or "near-baseline" to
"reduces the gap." ADC4 is expected to define a failure boundary and is not
required to reach baseline.

## 7. Figure and Table Plan

1. **Figure 1: execution graph and training paths.** Compare a generic tile
   conversion and a BPBS count conversion, then show matched clean-Q/hardware
   forwards and the single deployment path.
2. **Figure 2: placement and range observation.** Show layer-output surrogate
   error versus graph error, with rounding/clipping decomposition across ADC
   widths and row tiles.
3. **Figure 3: hardware-excess tail.** Plot CCDF or quantiles before/after mean
   QAT and excess-risk QAT across hardware seeds.
4. **Table 1: generic full-data main results.** This is the headline evidence.
5. **Table 2: method ablations and mechanism metrics.** Directly tests each
   claimed component.
6. **Table 3: separate BPBS architecture case study.** Includes cost and
   physical/counterfactual labels.
7. **Table 4: end-to-end and operator efficiency.** Keeps both scopes explicit.

## 8. Writing Rules

- Every paragraph follows claim, mechanism/evidence, implication.
- Use "low-bit ADCs," never "fixed-6bit" as a method name.
- Distinguish FP, adapted FP, clean-Q, ADC-off, and dynamic-range oracle.
- "Hardware-faithful" means faithful to a declared abstraction contract, not
  verified against silicon.
- Use "measured" only for a value actually reported by the physical prototype;
  all lower-width Jia experiments are counterfactual.
- Do not report TOPS/W, area, or energy without a circuit-level model.
- Do not hide diverged raw PPL with finite-only or trimmed summaries.
- Do not call module-count coverage "full coverage" without profiled eligible
  MAC coverage.
- Do not transfer an ADC range multiplier across codebooks, ADC widths, or
  execution graphs without recalibration.
- Quantitative sentences must map to one row in the claim-evidence matrix.

## 9. Submission Readiness

The manuscript is structurally organized after the title, abstract,
introduction, related work, analysis, experiments, conclusion, and claim matrix
follow this design and compile cleanly. It is empirically submission-ready only
after Level C evidence exists. Structural completion and empirical readiness
must be reported separately.
