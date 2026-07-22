# RAOQ ADC Modeling Notes

Source: Bonan Zhang, Chia-Yu Chen, Naveen Verma, "Reshape and Adapt for Output Quantization (RAOQ): Quantization-aware Training for In-memory Computing Systems", ICML/PMLR 2024.

Local files:
- `data/literature/zhang24i_raoq.pdf`
- `data/literature/zhang24i_raoq.txt`

## What RAOQ Says About ADC Modeling

RAOQ treats ADC quantization as output quantization of IMC partial sums, not as ordinary activation/weight fake quantization. The key distinction is that an ADC has a fixed hardware range and fixed step. Its scale is not recalibrated from the current tensor during training or inference.

For an IMC column partial sum `y = <x, w>`, RAOQ models ADC quantization as integer clipping of `y / delta_a`:

```text
q = clip(floor(y / delta_a), -2^(ba-1), 2^(ba-1)-1)
delta_a = 2 M (2^bx - 1) (2^(bw-1) - 1) / (2^ba k)
```

where `M` is the row-parallel accumulation dimension, `bx` and `bw` are activation/weight bit widths, `ba` is ADC precision, and `k` is a hardware clipping parameter. Larger `k` gives a finer step but more clipping risk.

This means our legacy `adc_fake_quantize(y, bits)` with tensor-adaptive absmax scale is optimistic for hardware ADC studies. It is still useful as a diagnostic upper bound, but formal ADC claims should use fixed `clip` or fixed `step`.

### Architecture scope

The fixed signed `clip/step` model above applies to the generic multi-bit
partial-sum execution graph. It must not be copied onto Jia-style BPBS, where
the ADC input is an unsigned integer population count and the effective range
is `N_FS`. For BPBS, `adc_clip` and `adc_step` are intentionally absent from the
effective run configuration; row partition and the unsigned count codebook
define the range. RAOQ components remain useful baselines for operand
statistics and adaptation, but they do not override the ADC placement or
codebook of the selected hardware dataflow.

For an ideal BPBS codebook, active rows `R <= N_FS` and integral
`(2^b_adc - 1) / N_FS` are sufficient for exact count conversion. This is a
dataflow-specific property, not a generic low-bit ADC guarantee. Static gain,
offset, residual INL, and dynamic read noise are still injected in ADC-code
units after the ideal count mapping.

## Error Sources

ADC error has two components:

- Quantization noise: too few ADC levels or too large a fixed step.
- Clipping error: fixed range too small for a layer's partial-sum distribution.

RAOQ shows there is no universal clipping value that is optimal for all models and layers. A hardware-friendly implementation therefore needs either a fixed design point plus model adaptation, or a per-layer/per-tile hardware calibration policy that is declared explicitly.

## Avoiding ADC Error

RAOQ uses two classes of methods.

First, reshape the ADC input distribution to improve SQNR:

- A-shift: quantize activation as unsigned, then shift code values away from zero before IMC. The induced offset can be precomputed offline.
- W-reshape: add a kurtosis penalty during QAT to flatten quantized weight distributions and increase partial-sum variance.

Second, adapt the model to ADC quantization:

- BitAug: train with the target ADC bit and a sampled neighboring ADC bit. RAOQ reports that sampling one auxiliary bit is better and cheaper than running all candidates.
- ADC-LoRA: for large models, train low-rank adapters initialized by minimizing output MSE under ADC quantization instead of updating all weights.

## Code Mapping In This Repo

Implemented:

- `adc_mode=dynamic`: legacy tensor-adaptive fake quantization.
- `adc_mode=fixed`: fixed ADC quantization requiring `adc_clip` or `adc_step`.
- `--raoq-a-shift`: unsigned-to-signed A-shift with training-calibrated static
  affine bounds, exact digital offset correction for Linear and Conv2d, and an
  A-shift-aware mapped DAC range. Layer regexes restrict it to nonlinear-fed
  operators for a coverage-matched RAOQ baseline.
- `--adc-bitaug-bits` and `--adc-bitaug-weight`: sampled auxiliary ADC-bit loss during QAT.
- `--adc-bitaug-sampling uniform` and `--adc-bitaug-schedule cosine`: the
  paper's one-candidate-per-step sampling and decaying `lambda_b` protocol.
- `--w-reshape-weight` with `--w-reshape-reduction sum`: layer-summed kurtosis
  of quantized weights during the clean-QAT stage.
- `--initial-model-state`: strict stage-two initialization from the clean-QAT
  state, with the resolved path and SHA-256 stored in run provenance.
- `--calibrate-raoq-a-shift-ranges`: preserve every static input range from the
  hashed clean-Q checkpoint while calibrating only the affine minimum/maximum
  required by newly enabled A-shift. This prevents stage-two RAOQ setup from
  silently changing the already locked operand-quantization graph.

Implemented but not yet a formal result:

- The complete coverage-matched RAOQ-G recipe now has executable W-reshape,
  static A-shift, uniformly sampled BitAug, cosine auxiliary weighting, and
  checkpoint replay. Its coefficients and training length must be screened and
  then locked before full-data execution.
- Native RAOQ-G uses two differentiated graph forwards per step, whereas the
  complete EGC objective can use hardware, clean-Q, and adapted-FP forwards.
  Formal superiority therefore requires an explicit total-forward-matched
  control; unequal-forward V1 runs are diagnostic only.
- Coverage-matched RAOQ-G must use the RAOQ-only range path above. Re-running
  full input-range calibration after the W-reshape stage is not an admissible
  baseline because it changes both A-shift and the symmetric activation ranges.
- Conv2d offset correction is spatially aware when zero padding is present.
  A scalar `correction * sum(weight)` is exact only where the complete kernel
  overlaps real input; applying it at padded borders caused the first ResNet
  3x3 convolution to amplify Clean-Q activations and invalidated earlier
  all-layer A-shift diagnostics. The implementation now computes the exact
  linear offset map; it remains an offline-precomputable RAOQ correction, not
  nonlinear inverse compensation.
- ADC-LoRA's MSE-based initialization remains absent. The repository's QAT-LoRA
  path is graph-aware, but it must not be labeled RAOQ ADC-LoRA without that
  initialization and a matched reproduction.

## Practical Recommendation

For final ADC experiments, report both:

1. Dynamic ADC as a diagnostic upper bound.
2. Fixed ADC with declared `adc_clip` or `adc_step` as hardware-faithful evidence.

For pilot screening, use a small training-only split to calibrate the fixed ADC
range, then run complete ImageNet after locking the method. The historical
DeiT-Tiny sweep below protected eleven front blocks and is therefore a range
diagnostic only, not admissible evidence for the near-full-coverage claim:

```text
fixed clip 0.25: top-1 0.15
fixed clip 0.50: top-1 1.07
fixed clip 1.00: top-1 40.53
fixed clip 2.00: top-1 64.31
fixed clip 4.00: top-1 63.92
```

This matches RAOQ's warning: fixed ADC range selection is not cosmetic. Bad clipping destroys accuracy, while a calibrated fixed range can approach the dynamic-ADC upper bound.
