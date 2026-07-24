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

### Two-stage quantizer identity

Algorithm 1 does not introduce a new activation quantizer when A-shift is
enabled. Both stages use the same affine LSQ+ quantizer
`QX(x; sx, beta)`. The ADC stage changes the array operand from `QX(x)` to
`QX(x) - 2^(bx-1)` and applies the corresponding digital offset correction.
Consequently:

- `sx` and `beta` must be learned and checkpointed in the clean stage;
- stage two must load those exact parameters before its first forward;
- calibrating new affine bounds only after enabling A-shift changes `QX` and is
  not a faithful RAOQ baseline;
- an initial activation-quantizer contract hash must match the final clean-stage
  hash, while the final ADC-stage hash may change as LSQ+ parameters train.

The implementation initializes `sx` and `beta` with a deterministic numerical
approximation to the LSQ+ MSE objective. It applies the LSQ activation
gradient factor `1 / sqrt(N_F Q_P)` to both parameters without changing their
forward values. Omitting this factor caused non-finite affine parameters in an
earlier diagnostic and is not an admissible training implementation.

### Physical row dimension and rounding

In Equation 3, `M` is the selected array's physical row-parallel dimension.
For a deployment declared as a 128-row generic tile, a partially occupied last
tile still uses `M=128`; silently replacing it by the number of nonzero logical
rows gives that tile a finer programmable ADC range and is optimistic. A
different row partition is a separate, explicitly declared hardware
configuration.

RAOQ uses `floor`, not round-to-nearest, for ADC codes. Away from clipping, a
roughly uniform fractional code produces an expected floor error near
`-0.5 LSB`, whereas nearest rounding is approximately zero mean. The floor
term is therefore directional and can accumulate across digitally summed
tiles; it must not be modeled only as zero-mean quantization noise.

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
- Directional rounding error: floor conversion contributes an approximately
  `-0.5 LSB` bias when fractional codes are not concentrated at integers.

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
- `--raoq-affine-activation`, `--raoq-learnable-affine`, and
  `--raoq-affine-init mse_grid`: one checkpointed LSQ+ activation quantizer for
  both stages.
- `--raoq-a-shift`: unsigned-to-signed code shift with exact digital offset
  correction for Linear and Conv2d and an A-shift-aware mapped DAC range.
- `--adc-hardware-k` and `--adc-rounding floor`: Equation 3 range construction
  using physical `tile_rows` and Equation 2 code rounding.
- `--weight-quantization-granularity tensor`: the published CNN/encoder operand
  setting.
- `--weight-quantizer lsq_plus`, `--scale-parameterization log`, and separate
  zero-decay quantizer optimizer groups: checkpointed positive LSQ/LSQ+ scales
  without changing the represented positive-scale family.
- `--digital-boundary-layers`: quantize first/last CNN operators while keeping
  their execution path digital, so quantized and physically mapped coverage
  are reported separately.
- `--raoq-protocol-stage clean|adc|adc_eval` with
  `--raoq-protocol-variant published|coverage_matched`: rejects quantizer
  changes, range recalibration, dynamic ADC range, nearest rounding, non-`k=4`
  ranges, and missing clean-stage checkpoints. The published variant requires
  first/last digital exceptions and 512 physical rows in ADC stages; the
  coverage-matched variant rejects those exceptions and maps every eligible
  operator on the declared generic row size.
- `activation_quantizer_contract*.json`: hashes layer names, quantizer type,
  affine/weight parameters, scale coordinate, W/A bits, granularity, and
  execution path at stage boundaries.
- `--adc-bitaug-bits` and `--adc-bitaug-weight`: sampled auxiliary ADC-bit loss during QAT.
- `--adc-bitaug-sampling uniform` and `--adc-bitaug-schedule cosine`: the
  paper's one-candidate-per-step sampling and decaying `lambda_b` protocol.
- `--w-reshape-weight` with `--w-reshape-reduction sum`: layer-summed kurtosis
  of quantized weights during the clean-QAT stage.
- `--initial-model-state`: strict stage-two initialization from the clean-QAT
  state, with the resolved path and SHA-256 stored in run provenance.
- The fixed-range floor ADC uses a fused Triton path on supported CUDA tensors.
  At shape `[8,128,768] x [768,768]`, the complete vectorized generic-tile
  forward is reference-exact and 4.24x faster than the reference loop; this is
  an operator-only measurement.

Implemented but not yet a formal result:

- The complete coverage-matched RAOQ-G recipe now has executable W-reshape,
  static A-shift, uniformly sampled BitAug, cosine auxiliary weighting, and
  checkpoint replay. Its coefficients and training length must be screened and
  then locked before full-data execution.
- Native RAOQ-G uses two differentiated graph forwards per step, whereas the
  complete EGC objective can use hardware, clean-Q, and adapted-FP forwards.
  Formal superiority therefore requires an explicit total-forward-matched
  control; unequal-forward V1 runs are diagnostic only.
- `--calibrate-raoq-a-shift-ranges` remains only for historical diagnostics
  that migrate a symmetric checkpoint. It is explicitly rejected by strict
  RAOQ stages because Algorithm 1 reuses the affine `QX` rather than calibrating
  a new A-shift quantizer.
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

### Current construct and optimization evidence

An exact one-step audit exposed an optimizer-coordinate failure in the earlier
direct-scale implementation. On the first ADC mini-batch, the largest raw
LSQ+ weight-scale gradient was about `9.47e3`; an unconstrained SGD update
crossed zero, subsequent gradients grew by orders of magnitude, and affine
parameters eventually became non-finite. Multiplying the direct-scale gradient
by a constant only delayed the failure.

The corrected implementation stores each positive step as `s = exp(rho)`.
This represents the same positive forward-scale family and guarantees
`s_next = s * exp(-eta * update) > 0` for every finite update. Weight scales and
activation scale/offset parameters are placed in separate optimizer groups
with zero weight decay and independently declared learning-rate factors. This
is a numerical feasibility control, not a RAOQ component or an accuracy
argument.

The latest ResNet-50 construct-only pilot uses W8A8, per-tensor W/A, LSQ+
weight and affine activation quantizers, a physical 128-row tile, ADC8, `k=4`,
and floor rounding. All 54 eligible operators are quantized. The published
first/last exceptions leave two operators on the digital quantized path and 52
on the array path, equal to `3,969,122,304 / 4,089,184,256 = 97.06%` of
profiled MACs:

| Stage | Pilot budget | 2,048-image top-1 | Interpretation |
|---|---:|---:|---|
| Clean LSQ+ + active-`QW` W-reshape | 3 epochs, 2,048 train | 61.28 / 63.43 / 63.09 | finite; pilot-specific weight-scale LR factor `1e4` |
| ADC + A-shift + BitAug | 3 epochs, 2,048 train | 0.05 / 0.20 / 0.10 | finite but no task recovery |

The clean final and ADC initial quantizer hashes are both
`272bdc15b8ff88cd4ec726661598141fca7d4e3a4e3f90d39f71cbfb1026d0a7`.
The schema-v3 contract includes quantizer type, scale parameterization, learned
W/A scales, and execution path. The clean-final activation scales span
`0.006178--0.750714`, and weight scales span `0.004053--0.009228`. At the end
of ADC training, the ranges remain finite and positive at
`0.006178--0.750379` and `0.004053--0.016290`, respectively.

The ADC run reports aggregate saturation `2.457e-5`, 27.79 dB SQNR, 0.001665
NMSE, and `-0.490 LSB` mean error. This verifies execution, stage continuity,
positive-scale feasibility, and the expected floor direction. It does not
establish RAOQ effectiveness: the clean stage is already far below the
full-precision anchor, and the ADC stage does not recover task accuracy.

An independent 8-train/8-validation wiring run selects the
`coverage_matched` variant and records 54/54 mapped operators,
`4,089,184,256 / 4,089,184,256` profiled mapped MACs, and no digital
exceptions. This verifies that RAOQ-G is executable under the all-eligible
mapping contract; the sample budget provides no task-quality evidence.

The earlier 78.03/0.15 pilot did not apply the published digital boundary
exceptions and computed W-reshape from a different dynamic-absmax weight
quantizer rather than the active LSQ `QW`; the earlier 40.14% diagnostic also
used the logical active-row count to shrink the final tile's ADC range. Both are
superseded historical diagnostics and must not appear in a baseline table.

## Practical Recommendation

For final ADC experiments, report both:

1. Dynamic ADC as a diagnostic upper bound.
2. Fixed ADC with declared physical row dimension and `k`, `adc_clip`, or
   `adc_step` as hardware-faithful evidence.

For pilot screening, use a small training-only split to calibrate the fixed ADC
state, then run complete ImageNet after locking the method. A formal RAOQ-P
row still requires its complete 40-epoch clean plus 40-epoch ADC schedule,
batch 256 (or a declared distributed equivalent), full ImageNet, and published
mapping exceptions. The historical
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
