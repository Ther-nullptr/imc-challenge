# Jia-Style BPBS CUDA SQNR Sweep

## Scope

This is a synthetic AND/two's-complement BPBS experiment, not a chip
measurement and not a model-accuracy result. It uses 1,152 logical rows,
uniform floating-point operands quantized with the project's symmetric
quantizer, and an ideal unsigned count ADC. ADC widths below the measured
8-bit Jia prototype are counterfactual low-bit ADC configurations.

## Checks

- Integer BPBS reference and vectorized CUDA paths use the same per-plane ADC
  codes and exact integer digital shift-add.
- The separate `N=255`, 8-bit ADC run has zero ADC error for 2/4/8-bit
  operands, reproducing the exact-count condition from the BPBS analysis.
- For the measured-architecture-sized `N=1152`, an 8-bit ADC gives total SQNR
  of 12.93, 15.74 and 16.24 dB for 4/6/8-bit operands. This reproduces the
  qualitative saturation from 4--8 bits in Jia Fig. 18, but is not a numeric
  curve fit.
- The 2-bit point is not directly comparable: the current symmetric absmax
  quantizer effectively underuses the most-negative two's-complement code and
  gives lower data-only SQNR. It must not be used as evidence of Fig. 18
  reproduction until the paper's exact operand quantizer/XNOR choice is
  matched.

## Low-Bit ADC Trade-Off

For W8A8 with a 6-bit ADC, reducing configured rows per conversion from 1,152
to 64 raises total SQNR from 4.03 to 35.47 dB. The corresponding ADC
conversions per logical output increase from 64 to 1,152. This supports row
partition as a hardware-realizable accuracy/cost control, not as a free
precision recovery mechanism.

With a 4-bit ADC, even 64-row partition reaches only 4.18 dB total SQNR for
W8A8 in this setup. It is therefore a failure-boundary candidate rather than a
configuration that can be assumed recoverable by QAT.

## Artifacts

- `bpbs_sqnr_sweep.csv`: one row per operand/ADC/partition point.
- `bpbs_sqnr_sweep.json`: the same data with device and status metadata.
- `../jia_bpbs_n255_adc8_sanity/`: exact-count sanity experiment.
