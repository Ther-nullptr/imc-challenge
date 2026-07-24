# AIMC Noise Taxonomy From Jia JSSC 2022

Source: H. Jia et al., "Scalable and Programmable Neural Network Inference Accelerator Based on In-Memory Computing", IEEE JSSC 2022.

Local files:
- `Scalable_and_Programmable_Neural_Network_Inference_Accelerator_Based_on_In-Memory_Computing.pdf`
- `data/literature/jia_jssc_2022_layout.txt`

## Key Reading

The paper's AIMC macro is not a monolithic analog black box. It uses high-SNR capacitor-based analog accumulation, but multi-bit operands are implemented with a bit-parallel/bit-serial (BPBS) organization:

- Weight bits are stored in parallel columns.
- Input-vector bits are applied serially.
- Binary bit-cell operations implement 1-bit multiplication, corresponding to logical XNOR or AND.
- Column outputs are digitized by 8-bit SAR ADCs.
- A BPBS SIMD datapath performs bit shifting, scaling, and accumulation to reconstruct multi-bit two's-complement results.

The paper reports that measured multi-bit MVM SNR closely matches ideal SQNR, and that measured pre-activations match bit-true simulation. This means an AIMC accelerator can still have a large bit/code-level modeling surface even though the physical accumulation is analog.

## Bit-Level Or Code-Level Components Inside AIMC

These mechanisms should be modeled with integer codes, bit slices, masks, or fixed ADC codes:

- Weight SRAM state: bit-cell write errors, stuck-at bits, retention/read disturb, state-loading faults.
- Input bit stream: BPBS serial activation bit errors or timing/code corruption before analog accumulation.
- Binary bit-cell multiplication: XNOR/AND operand-level bit behavior.
- ADC output code: finite codebook, saturation, code-level bit flip, digital correction residue.
- BPBS reconstruction: bit shifting, binary weighting, two's-complement accumulation, truncation/saturation.
- Digital gain/offset correction after ADC, when represented as fixed-point affine code transforms.

## Non-Bit-Level Continuous Analog Components

These should remain continuous stochastic or measured transfer-function models:

- Capacitor mismatch and charge-sharing variation.
- Analog transfer-function nonlinearity before digitization.
- Thermal/read noise and comparator uncertainty.
- Gain/offset drift of analog readout.
- INL/DNL from SAR ADC capacitor mismatch. The measured output is code-domain, but the underlying error is analog and usually best represented by a measured transfer curve or continuous code-boundary perturbation.

## Implication For This Repo

The current framework exposes both layers through two distinct execution graphs:

- `generic_tile` quantizes operand codes, forms a multi-bit tile partial sum,
  applies continuous array effects, then converts that signed partial sum with
  a hardware-static ADC codebook. Rounding (`nearest` or `floor`) is explicit;
  a hardware-`k` range uses the physical `tile_rows`, including unused rows in
  a partially occupied final tile. Its `adc_clip/adc_step/adc_hardware_k`
  parameters are not reused by BPBS.
- `jia_bpbs` decomposes two's-complement input and weight codes, forms one
  unsigned binary population count per input-bit/weight-bit plane, converts
  every count, and performs digital BPBS reconstruction. Input/weight code
  faults occur before the binary column operation. ADC gain, offset, and
  endpoint-corrected residual INL are mapping-static code-boundary effects;
  read noise advances dynamically per conversion.
- The BPBS path rejects generic cubic, IR-drop, dynamic tensor-range,
  hardware-`k`, A-shift, and inverse-gain controls unless a hardware-specific
  model is added. This
  prevents unsupported generic errors from being silently injected into the
  JSSC dataflow.
- `effective_hardware_config` and `adc_semantics` in new run artifacts record
  the actual codebook. For BPBS, the semantics are `bpbs_unsigned_count` and
  generic signed `adc_clip/adc_step` are cleared.

For an ideal BPBS count codebook, active rows `R <= N_FS` and integral
`(2^b_adc - 1) / N_FS` are sufficient for exact count conversion. A 63-row
partition therefore removes ideal rounding/clipping under a counterfactual
6-bit ADC, but not gain/offset/INL/read-noise errors. The published prototype's
physical ADC remains 8-bit.

Current limitations remain explicit: the synthetic endpoint-corrected INL is
not Jia's measured per-column transfer curve; comparator metastability,
temperature/voltage drift, inter-column correlation, DNL/missing codes, and
cycle-level timing faults need measured distributions before they can support
silicon-level claims.

## Conformity Audit Against Jia JSSC

| JSSC component | Current implementation | Status |
| --- | --- | --- |
| Weight bits in parallel columns; input bits applied serially | Explicit input-bit and weight-bit planes at every BPBS tile | Aligned at numerical execution-graph level |
| Column conversion before multi-bit reconstruction | One unsigned ADC conversion per population count, followed by digital two's-complement weighting | Aligned |
| 8-bit SAR ADC in the fabricated prototype | ADC8 sanity configuration; ADC4--7 are always labeled counterfactual | Aligned scope; low-bit results are not silicon measurements |
| BPBS shift, scale, sign handling, and accumulation | Integer coefficient reconstruction with positive bits and a negative sign bit | Aligned numerically |
| Row/column gating and finite CIMA inner dimension | Configurable `tile_rows`/`N_FS` and digital accumulation across row tiles | Functional abstraction; not a cycle scheduler for the 1152x256 CIMA |
| Digital gain/offset correction after ADC | Mapping-static residual gain/offset in ADC-code units | Residual-error approximation; calibrated coefficients are not taken from chip dumps |
| Measured repeated-read noise of about 0.68 LSB | Dynamic Gaussian code noise with independently advancing streams | Measurement-scale stress model; distribution and correlations are synthetic |
| Measured periodic INL below 1 LSB | Endpoint-corrected synthetic residual-INL curve | Trend model only; not the measured per-column transfer curves |
| High-SNR capacitor accumulation and mismatch | No generic cubic/IR-drop term is injected into BPBS by default | Conservative fail-closed choice; measured capacitor mismatch is not yet reproduced |
| ADC/CIMA timing, energy, area, OCN and SIMD scheduling | CUDA numerical operators and conversion-count accounting | Not modeled; CUDA speedup is simulation throughput only |

Therefore, the present architecture conforms to the paper for operand
decomposition, ADC placement, unsigned count conversion, and BPBS digital
reconstruction. It is not yet sufficient for silicon-level error or energy
claims until measured transfer curves, correlations, and cycle/energy models
are supplied.

This avoids the incorrect binary split "AIMC = only analog continuous noise, DIMC = only bit-level noise." The correct split is:

```text
AIMC = bit/code-level front/back digital interfaces + continuous analog accumulation/readout
DIMC = mostly bit/code-level logic and storage faults
```
