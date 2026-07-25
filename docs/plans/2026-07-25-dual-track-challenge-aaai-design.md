# Dual-Track IMC Challenge and AAAI Design

## 1. Decision

The project will produce two evidence-isolated research artifacts on top of one
shared simulator and training stack.

The challenge track studies how CNNs and vision transformers respond to
continuous AIMC nonidealities, low-bit ADC errors, and digital bit faults. Its
main value is a reproducible diagnosis of sensitivity and mitigation, supported
by weight and activation distributions.

The AAAI track is narrowed to one difficult claim: QAT for a uniform low-bit
ADC must optimize the physical partial-sum conversion graph rather than a
completed-layer output surrogate. It uses the generic tiled AIMC instance,
near-full mapped coverage, and no mixed ADC precision, clean-block bypass, or
nonlinear inverse compensation. RAOQ is the strongest named baseline.

Jia-style BPBS, LLM experiments, the complete noise taxonomy, and speculative
configuration or tail-risk objectives remain implemented and documented, but
they do not enter the AAAI main claim unless new evidence directly requires
them.

## 2. Why the Split Is Necessary

The current challenge report combines continuous nonlinearity, ADC transfer,
DIMC faults, BPBS reconstruction, CNNs, ViTs, LLMs, CUDA kernels, RAOQ, and
multiple QAT objectives. This breadth is useful as an engineering archive but
weakens causal interpretation: a result from one codebook, model family, or
coverage regime can appear to support another.

The current AAAI draft has the same problem in a different form. Its execution
graph is a defensible abstraction, but graph configuration, four-state
controls, CVaR, LLM token tails, and BPBS exact-count results compete for the
same limited main-paper space. Several of those algorithmic components have
negative or incomplete evidence. A narrower paper can make the physical
placement problem, the exact deployed forward, and the direct RAOQ comparison
auditable.

The split therefore concerns claims and experiments, not a fork of the
underlying implementation. Duplicating simulators would create semantic drift
and undermine both artifacts.

## 3. Shared Technical Core

The following remain shared under `src/imc_challenge`:

- operand quantization and QAT wrappers;
- generic tiled AIMC and Jia BPBS execution graphs;
- DIMC bit-slice faults;
- ADC codebooks, transfer error, telemetry, and random-state lifetimes;
- reference and CUDA-vectorized operators;
- coverage, provenance, checkpoint, and dataset tracing.

Shared code must be neutral about which artifact can claim a result. The
challenge and paper layers own configuration, experiment selection, gates,
summaries, and prose.

## 4. Challenge Track

### 4.1 Research Question

The challenge asks why CNNs and ViTs exhibit different sensitivity and
resilience under the same declared IMC perturbation, and which mitigation is
effective without hiding the affected computation.

The intended conclusion is conditional, not categorical. The report must not
claim that one architecture family is universally more robust. It will explain
observed differences through model distributions and graph position while
controlling clean accuracy, mapped operators, perturbation units, and
evaluation data.

### 4.2 Model Roles

The primary matched pair is ResNet-50 and DeiT-Small because both have verified
local checkpoints, similar parameter scale, and complete ImageNet anchors.
Swin-Tiny provides hierarchical-transformer transfer. A second CNN is admitted
only after its local checkpoint, preprocessing, clean full-validation anchor,
and eligible-operator coverage pass the same audit; ResNet-18 or a locally
available ConvNeXt is preferred over an obsolete unmatched architecture.

Small pilots may use DeiT-Tiny. No pilot metric supports a final family-level
claim.

### 4.3 Noise Factors

Each experiment changes one named factor before combining factors:

1. continuous AIMC response: cubic nonlinearity, IR-drop surrogate, and
   separately declared programming variation;
2. ADC behavior: precision, fixed range, clipping, floor or nearest rounding,
   static gain/offset/INL, and dynamic read noise;
3. DIMC behavior: activation/weight bit flips and stuck-at faults.

All amplitudes are reported in their native units. ADC transfer and read noise
use LSB units; bit faults use probability per declared code bit; continuous
response uses the normalized physical model. Dynamic per-batch ADC range is an
oracle and cannot be pooled with deployable fixed-range results.

### 4.4 Distribution and Sensitivity Measurements

Weight statistics are collected per mapped operator and, where meaningful, per
output channel: standard deviation, absolute maximum, kurtosis, tail mass
beyond three standard deviations, `q99.9/q50` absolute ratio, channel-range
coefficient of variation, and quantization clipping rate.

Activation statistics are collected from a training-only calibration split:
the same moments and tail ratios, zero fraction, channel-range heterogeneity,
token-range heterogeneity for transformers, and the fraction of values or
channels dominating the top one percent of energy.

Sensitivity is measured in three complementary ways:

- one-layer-at-a-time perturbation under a common physical unit;
- conversion-node drift, saturation, SQNR/NMSE, and signed LSB error;
- downstream task sensitivity using output drift, clean-margin change, and a
  diagonal Jacobian-weighted error proxy.

Correlations between distribution statistics and sensitivity are evaluated
within each architecture and with a family interaction term. Layer count alone
is not treated as an independent sample; uncertainty is reported across
images, seeds, and models where applicable.

### 4.5 Mechanistic Hypotheses

The report will test, rather than assume, four explanations. Convolutional
weight sharing can replicate one noisy kernel error across spatial positions;
batch normalization and residual paths can absorb some scale drift. ViT
LayerNorm can stabilize scale but does not remove activation tails; perturbing
Q/K can amplify attention-logit changes through softmax, while value and MLP
errors spread through token mixing. Hierarchical attention may behave
differently from global attention.

The distribution tables, layerwise perturbations, and normalization/residual
ablations must agree before any mechanism is presented as an explanation.

### 4.6 Mitigation Ladder

The challenge compares increasingly adaptive but deployable controls:

1. fixed global hardware range;
2. training-calibrated per-layer supported range or row partition;
3. distribution-aware clipping or scale initialization;
4. mean noise-aware QAT on the actual graph;
5. architecture-neutral and architecture-specific QAT only as named
   ablations.

Protected clean blocks and nonlinear inverse compensation are diagnostic upper
bounds. They may identify sensitive regions but cannot be the recommended
high-coverage solution.

### 4.7 Evidence Stages and Success

V0 uses at most eight images for routing and telemetry. V1 uses 2,048 disjoint
training and validation images for range and stability rejection. V2 uses a
larger training-only subset and complete validation to lock the challenge
method. Final results use complete ImageNet validation for every model and
complete declared training for any learned method.

A family-level statement requires at least two audited models per family or
must be explicitly phrased as a ResNet-50/DeiT-Small comparison. The final
report includes failed settings and does not select a method on validation
after viewing the full noise sweep.

## 5. AAAI Track

### 5.1 Narrow Thesis

For tiled IMC with a uniform low-bit ADC,

`sum_t Q_ADC(p_t) != Q_ADC(sum_t p_t)`.

Consequently, completed-layer output QAT can optimize a different function from
the deployed accelerator. Calibration, training, telemetry, and reevaluation
must share the same physical conversion graph.

### 5.2 Main Scope

The main paper uses only the generic tiled AIMC graph. Its deployment contract
contains W/A quantization, a fixed low-bit ADC codebook, physical row tiles,
digital tile reconstruction, and optional named ADC transfer errors. It maps
all eligible operators for direct comparisons. A published RAOQ-P reproduction
may retain its first/last digital exceptions but cannot enter the
coverage-matched ranking.

LLMs, DIMC, Jia BPBS, mixed precision, protected blocks, inverse compensation,
and device-specific programming noise are excluded from the main result table.
BPBS may appear in one motivating sentence or an appendix scope note, not as
evidence for the generic method.

### 5.3 Contributions

The paper makes at most three contributions:

1. a conversion-placement result and an executable graph contract showing why
   layer-output and partial-sum ADC QAT are not equivalent;
2. graph-exact matched QAT that trains and audits the deployed function under
   one ADC width and near-full mapped coverage;
3. full-data CNN/ViT evidence against output-QAT, local calibration, vanilla
   graph QAT, and coverage-matched RAOQ, with reference/CUDA parity and
   conversion-node telemetry.

Hardware configuration selection and upper-tail CVaR are not core
contributions. They remain named ablations only if they pass a predeclared
cross-architecture gate; otherwise they move to negative-result documentation.

### 5.4 Method Reduction

The main method contains the minimum controls needed to preserve the three
audited gaps:

- a Base-FP checkpoint;
- an Adapted-FP replay of learned weights without quantizers;
- a Clean-Q path with the same W/A quantizers and coverage;
- a graph-exact HW path with the deployed ADC nodes.

The training objective uses hardware task/KD loss plus fixed Clean-Q and
Adapted-FP preservation terms. Hardware-excess mean or tail risk is an
ablation, not part of the method identity, until it improves both ResNet-50 and
DeiT-Small under matched differentiated-forward budgets.

Positive scale coordinates, optimizer grouping, telemetry, and CUDA kernels
are implementation controls. RAOQ A-shift, W-reshape, BitAug, and ADC-LoRA
remain prior components and baselines.

### 5.5 Experiments

The AAAI paper has four research questions:

- RQ1: Does changing ADC placement change outputs, gradients, rankings, and
  task quality under an otherwise matched setup?
- RQ2: Does graph-exact QAT recover more of the full-precision gap than
  output-QAT, local calibration, vanilla graph QAT, and RAOQ-G?
- RQ3: Are gains consistent on the primary ResNet-50/DeiT-Small pair and one
  CNN/ViT transfer pair?
- RQ4: What are the reference-equivalent CUDA cost, memory, and conversion
  telemetry?

The primary deployment is W8A8 with one ADC6 or ADC8 width per run and a
declared physical tile size. ADC4 is a stress boundary. Every direct method
shares data order, source checkpoint, W/A and ADC precision, coverage,
optimizer budget, and number of differentiated forwards.

The main table contains Base-FP, Clean-Q, layer-output QAT, naive graph ADC,
local-MSE graph calibration, vanilla graph QAT, RAOQ-G, and the locked proposed
method. Results report Base-FP, Adapted-FP, Clean-Q, and HW task metrics;
saturation, code utilization, SQNR/NMSE and signed LSB error; mapped
module/parameter/MAC coverage; runtime and memory.

Formal evidence uses complete ImageNet training and all 50,000 validation
images. Primary models use three software seeds and each final checkpoint uses
at least five hardware seeds when stochastic errors are enabled. Pilot and
formal rows never share a claim.

### 5.6 Paper Structure

The seven technical pages are allocated as follows:

1. introduction and related work: the placement gap and prior output/ADC QAT;
2. problem: one generic tiled execution graph and deployment constraints;
3. method: matched graph-exact QAT and implementation;
4. analysis: noncommutation, error accumulation, and gap audit;
5. experiments: construct validity, primary effectiveness, transfer, and cost;
6. conclusion and limitations.

No main-paper space is allocated to LLM perplexity, BPBS variance, a general
noise encyclopedia, or objectives without positive primary-model evidence.

## 6. Repository and Artifact Layout

The target layout is:

```text
challenge/
  README.md
  experiment_matrix.md
  claim_evidence_matrix.csv
  report/
configs/
  challenge/
  paper/
paper/
  README.md
  experiment_matrix.md
  claim_evidence_matrix.csv
  sections/
scripts/
  run_challenge_matrix.py
  run_paper_matrix.py
src/imc_challenge/
results/
  challenge/
  paper/
```

Existing `report/` and historical result directories remain as an archive until
new front doors reference every retained artifact. Large results are not moved
or duplicated. The two matrix runners emit distinct method IDs, result roots,
completion manifests, and claim statuses.

## 7. Evidence Migration

The existing protected-layer, inverse-compensation, broad LLM, DIMC, and
generic sensitivity results become challenge diagnostics or historical
appendix evidence. They cannot support AAAI effectiveness.

The generic tiled reference/CUDA parity, ADC placement counterexample,
physical-row range, floor telemetry, quantizer-contract continuity, and
RAOQ-G coverage checks remain AAAI construct evidence.

The ideal Jia BPBS full-data rows and BPBS CUDA benchmarks remain a separate
case-study archive. They are not pooled into either the generic challenge
comparison or the AAAI main table.

The current selector, matched-margin, and dual-controller failures remain
negative evidence. The paper may mention that these alternatives were rejected
only if doing so clarifies the locked method; they are never merged into one
positive row.

## 8. Implementation Sequence

1. Create the challenge front door, separate matrices, claim schemas, and
   result namespaces without moving historical data.
2. Implement a shared distribution profiler and architecture-comparison
   summary with tests.
3. Add deterministic challenge and paper matrix expansion, formal guards,
   resume semantics, and correctness-gate freshness checks.
4. Run V0/V1 distribution and sensitivity pilots on the primary CNN/ViT pair.
5. Rewrite the challenge report around sensitivity, mechanism, and mitigation.
6. Remove non-core sections from the AAAI main paper and rebuild its
   claim-evidence matrix.
7. Lock one graph-exact QAT method after cross-architecture pilots.
8. Run complete challenge and AAAI formal matrices, then write result prose.

## 9. Non-Goals

The split does not duplicate simulator code, claim current pilots reach the
full-precision baseline, relabel dynamic range as deployable hardware, use
mixed ADC inference, hide low-coverage protected paths, or infer generic AIMC
accuracy from BPBS or LLM results.

The first restructuring commit changes organization and executable protocols,
not scientific outcomes. Full-data claims remain pending until their dedicated
gates pass.
