# Analog Foundation Models: Modeling Notes

Source: Julian Buchel et al., "Analog Foundation Models," NeurIPS 2025,
arXiv:2505.09663v3.

- Paper: https://arxiv.org/abs/2505.09663
- Official code: https://github.com/IBM/analog-foundation-models

## What Transfers To This Project

### Mapping-normalized ADC range

The paper does not assign one absolute output clip to every layer. Its output
bound for channel `i` is

```text
beta_adc[i] = lambda_adc * beta_input * max(abs(W[:, i])).
```

`lambda_adc` is global, while the physical-domain bound follows the static DAC
input range and weight-to-conductance mapping scale. This is the right
invariance: rescaling one mapped weight channel rescales both its partial sum
and ADC bound, leaving its ideal ADC codes unchanged.

The repository now exposes this as `adc_range_model=mapped` for the generic
tiled graph. Each row tile and output channel uses

```text
R[t, o] = lambda_adc * beta_input[layer] * max(abs(W[o, tile_t])).
```

The existing `absolute` range remains available as a different hardware
contract. Jia-style BPBS remains an unsigned count codebook and never reuses
this signed mapped-range equation.

### Static DAC ranges

The paper learns one input range per analog layer and freezes it at inference.
It initializes conservatively for about 500 batches with `15-18 * std(x)` so
early clipping does not prevent convergence, then tightens the range. Dynamic
per-token scaling is reported as more accurate but hardware-expensive.

This project now supports calibrated per-layer static input ranges. The first
implementation uses a declared training-only calibration pass and freezes the
result; range learning is a separate future ablation. Per-row scaling remains
an explicit diagnostic/outlier baseline, not evidence for a static DAC.

### Original-model distillation

The paper's strongest training lesson is that ordinary cross-entropy on a much
smaller replacement corpus changes the model distribution. It uses pure
distillation from the original full-precision model. Our complete-data Qwen
run independently exposed this failure: the adapted full-precision PPL became
about 1201.6 while the original checkpoint was 14.17.

The QAT loop now supports an original-base teacher without storing a second
model on the GPU. It temporarily disables LoRA, bypasses all quantization and
hardware errors, computes frozen full-precision teacher logits, restores the
same random state, and then executes the adapted hardware student.

### Programming noise versus ADC noise

The paper injects additive Gaussian weight noise scaled by each output
channel's or tile's weight maximum. This models NVM conductance programming
error, not ADC error. Evaluation also uses a conductance-dependent PCM model
from a measured chip and repeats noisy benchmarks over ten seeds.

The generic path now represents this mechanism as mapping-static weight
programming noise after weight quantization. It is separate from:

- mapping-static ADC gain, offset, and residual INL;
- read-dynamic ADC-code noise;
- dynamic analog partial-sum noise;
- bit-level storage faults.

Jia BPBS rejects this NVM-specific option because the cited SRAM dataflow has a
different storage contract.

### Weight outliers

The paper clips each output channel to `alpha * std(W_channel)` after optimizer
steps and reports that clipping contributes more robustness than noise
injection in its LLM ablation. It attributes this to tighter conductance
mapping and higher average weight SNR.

For low-rank adaptation, this project implements a deployable approximation:
the merged effective weight is clipped in the hardware and matched-clean
forwards, and the projection is materialized when LoRA is merged. The original
base teacher bypasses clipping. It is an opt-in outlier baseline and must be
ablated separately from the proposed tail objective.

## What Must Not Be Copied Directly

The paper uses 8-bit globally normalized output quantization and, in its
released Llama configuration, no input-dimension tiling. Quantizing one
completed MVM is not equivalent to converting every low-bit tile partial sum,
and neither is equivalent to BPBS population-count conversion. Its simple
output quantizer therefore cannot replace this project's execution graphs.

Its training-time additive Gaussian weight noise is a useful robustness proxy,
not a universal silicon model. Formal claims still require the selected
device's measured programming/transfer curves, static versus dynamic lifetime,
tile mapping, and multiple hardware seeds.

Finally, the reported quality relies on up to 20B synthetic tokens and broad
task evaluation. A complete WikiText-2 run is a complete declared corpus, but
it is not equivalent evidence for retaining general LLM capabilities.

## Local Screening Evidence

All results below are one-seed TinyLlama pilots with 8,191 training targets and
2,047 test targets. They select configurations only; they are not final
full-data claims.

Directly copying the paper's completed-MVM output multiplier into the 6-bit,
128-row tiled graph failed: `lambda_adc=12` produced hardware PPL 51,535.41,
while the matched adapted full-precision PPL was 11.31. Reducing the multiplier
without handling static activation outliers also failed.

The useful sequence was:

| Configuration | Hardware PPL | Clean W8A8 PPL | Adapted FP PPL | HW / Adapted FP |
| --- | ---: | ---: | ---: | ---: |
| Static range + SmoothQuant, global range | 18.64 | 11.94 | 11.33 | 1.645 |
| Original teacher + FP preservation + discrete ranges, 64 rows | 12.64 | 11.43 | 10.83 | 1.167 |
| Same, 32 rows | 12.52 | 11.56 | 10.81 | 1.159 |

The static W8A8 control is now close to the base checkpoint (PPL 11.26), so the
remaining pilot gap is predominantly the low-bit tile ADC. Per-layer discrete
reference selection reduced that gap much more than a global multiplier.
Smaller row tiles helped only modestly and increase conversion cost. The best
generic pilot still fails the predefined 1.02 matched-full-precision gate.
With the memory-bounded partial-sum operator, a 16-row diagnostic completed
without OOM but regressed to hardware PPL 15.75, so accuracy was not monotonic
in row partition size.

An unconstrained three-epoch adapter reached hardware PPL 14.46 but degraded
its merged full-precision PPL to 17.67. The added full-precision teacher KL
rejects that failure mode during training rather than relying only on a
post-hoc gate.
