# Jia-Style BPBS CUDA Sweep

These are simulations of the Jia-style BPBS execution graph, not measured chip points.
The `jssc_read_noise` scenario uses the paper's 0.68-LSB measured noise scale; 
`residual_inl_stress` uses a synthetic endpoint-corrected INL model.
Counterfactual low-bit ADC configurations do not change the prototype's physical 8-bit ADC.

## W8A8 Summary

| Scenario | ADC bits | Tile rows | Conversions/output | Total SQNR mean+/-std (dB) | Count SQNR (dB) | Predicted read-noise SQNR (dB) | Saturation |
|---|---:|---:|---:|---:|---:|---:|---:|
| jssc_read_noise | 4 | 64 | 1152 | -4.053 +/- 0.051 | 14.366 | -3.341 | 0.000011 |
| jssc_read_noise | 4 | 128 | 576 | -7.044 +/- 0.030 | 14.270 | -6.351 | 0.000001 |
| jssc_read_noise | 4 | 256 | 320 | -10.500 +/- 0.086 | 13.522 | -9.819 | 0.000120 |
| jssc_read_noise | 4 | 1152 | 64 | -16.625 +/- 0.032 | 14.177 | -15.894 | 0.000000 |
| jssc_read_noise | 6 | 64 | 1152 | 8.437 +/- 0.061 | 26.830 | 9.124 | 0.000000 |
| jssc_read_noise | 6 | 128 | 576 | 5.437 +/- 0.030 | 26.733 | 6.114 | 0.000000 |
| jssc_read_noise | 6 | 256 | 320 | 1.904 +/- 0.080 | 25.982 | 2.646 | 0.000000 |
| jssc_read_noise | 6 | 1152 | 64 | -4.172 +/- 0.031 | 26.643 | -3.429 | 0.000000 |
| jssc_read_noise | 8 | 64 | 1152 | 20.569 +/- 0.063 | 38.974 | 21.268 | 0.000000 |
| jssc_read_noise | 8 | 128 | 576 | 17.595 +/- 0.045 | 38.878 | 18.258 | 0.000000 |
| jssc_read_noise | 8 | 256 | 320 | 14.085 +/- 0.083 | 38.128 | 14.790 | 0.000000 |
| jssc_read_noise | 8 | 1152 | 64 | 8.009 +/- 0.025 | 38.786 | 8.715 | 0.000000 |
| quantization_only | 4 | 64 | 1152 | 4.219 +/- 0.000 | 22.403 | inf | 0.000000 |
| quantization_only | 4 | 128 | 576 | 1.122 +/- 0.000 | 22.416 | inf | 0.000000 |
| quantization_only | 4 | 256 | 320 | -2.117 +/- 0.000 | 21.821 | inf | 0.000000 |
| quantization_only | 4 | 1152 | 64 | -6.103 +/- 0.000 | 22.815 | inf | 0.000000 |
| quantization_only | 6 | 64 | 1152 | 35.453 +/- 0.000 | 35.987 | inf | 0.000000 |
| quantization_only | 6 | 128 | 576 | 14.752 +/- 0.000 | 36.042 | inf | 0.000000 |
| quantization_only | 6 | 256 | 320 | 10.155 +/- 0.000 | 33.958 | inf | 0.000000 |
| quantization_only | 6 | 1152 | 64 | 4.023 +/- 0.000 | 34.816 | inf | 0.000000 |
| quantization_only | 8 | 64 | 1152 | 43.344 +/- 0.000 | 48.131 | inf | 0.000000 |
| quantization_only | 8 | 128 | 576 | 43.353 +/- 0.000 | 48.131 | inf | 0.000000 |
| quantization_only | 8 | 256 | 320 | 43.353 +/- 0.000 | 48.131 | inf | 0.000000 |
| quantization_only | 8 | 1152 | 64 | 16.227 +/- 0.000 | 46.952 | inf | 0.000000 |
| residual_inl_stress | 4 | 64 | 1152 | -5.259 +/- 0.128 | 12.553 | -3.341 | 0.000063 |
| residual_inl_stress | 4 | 128 | 576 | -8.169 +/- 0.091 | 12.485 | -6.351 | 0.000008 |
| residual_inl_stress | 4 | 256 | 320 | -11.390 +/- 0.091 | 11.830 | -9.819 | 0.000599 |
| residual_inl_stress | 4 | 1152 | 64 | -17.036 +/- 0.051 | 12.598 | -15.894 | 0.000000 |
| residual_inl_stress | 6 | 64 | 1152 | 6.997 +/- 0.094 | 25.085 | 9.124 | 0.000000 |
| residual_inl_stress | 6 | 128 | 576 | 4.132 +/- 0.115 | 24.998 | 6.114 | 0.000000 |
| residual_inl_stress | 6 | 256 | 320 | 0.700 +/- 0.081 | 24.321 | 2.646 | 0.000000 |
| residual_inl_stress | 6 | 1152 | 64 | -5.289 +/- 0.111 | 25.085 | -3.429 | 0.000000 |
| residual_inl_stress | 8 | 64 | 1152 | 19.617 +/- 0.066 | 37.547 | 21.268 | 0.000000 |
| residual_inl_stress | 8 | 128 | 576 | 16.425 +/- 0.042 | 37.311 | 18.258 | 0.000000 |
| residual_inl_stress | 8 | 256 | 320 | 12.775 +/- 0.042 | 36.446 | 14.790 | 0.000000 |
| residual_inl_stress | 8 | 1152 | 64 | 6.752 +/- 0.073 | 37.208 | 8.715 | 0.000000 |

The closed-form prediction includes independent read noise only. Differences from total SQNR reflect operand quantization, ADC rounding/clipping and static transfer error.
Across the read-noise-only rows, observed integer-MVM ADC SQNR is within 0.743 dB of the independent-noise prediction.
