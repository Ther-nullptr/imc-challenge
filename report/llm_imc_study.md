# LLM IMC Study Notes

Date: 2026-07-02; current-method update: 2026-07-22

## Scope

The measurements below are archived diagnostics, not formal results. They use
the complete local WikiText-2 raw test text, but the legacy non-overlap chunk
loop omitted the first prediction target at every chunk boundary. The current
`one_token_overlap_v2` evaluator fixes that accounting bug; every row below
must be rerun before it can support a paper claim.

Correct full-test target counts under the fixed evaluator are:
- TinyLlama-1.1B: 337,111 predicted tokens.
- Qwen2.5-3B-Instruct: 298,938 predicted tokens.
- Gemma-2B: 288,894 predicted tokens.

The archived table rows score only 336,453, 298,355, and 288,330 targets,
respectively. Their PPL values remain useful for configuration triage but are
not comparable to new formal runs without a rerun.

## 2026-07-22 Current-Method Update

This section supersedes the deployment recommendations in the legacy sections
below. The paper method now keeps one ADC precision per run, maps all eligible
matrix layers, and uses neither clean-block protection nor nonlinear inverse
compensation. It separates two hardware instances rather than transferring one
instance's ADC error model to the other:

- `generic_tile` is the hardware-general signed multi-bit partial-sum path.
  Per-token/row activation scaling reduces TinyLlama W8A8 ADC-off PPL from
  43.49 to 11.96 versus a BF16 pilot baseline of 11.45. However, even the
  tensor-dynamic 6-bit ADC diagnostic gives PPL 68.61, and the best calibrated
  fixed-ADC pilot remains far worse. More QAT steps did not close this gap.
  These negative results must remain visible; the generic path has not reached
  the full-precision baseline.
- RAOQ A-shift is retained as an attributed opt-in baseline rather than folded
  into the method. On the same short TinyLlama protocol, applying it to all
  Linear inputs gives PPL 16.09 and applying it only to `down_proj` gives
  19.08, both worse than row-wise symmetric W8A8 at 11.96. Clean-teacher KL
  similarly improved one test prefix while worsening the disjoint validation
  prefix, so neither option was selected for the current configuration.
- `jia_bpbs` is a separate JSSC-style case study. Its ADC converts unsigned
  integer population counts before BPBS reconstruction. If active rows are at
  most `N_FS` and `(2^b_adc - 1) / N_FS` is integral, ideal count conversion is
  exact. Thus a 63-row partition with a counterfactual 6-bit ADC has zero ideal
  ADC rounding/clipping, at the cost of more row tiles and
  `T * b_x * b_w` conversions. This does not describe the physical converter
  in Jia et al., which is 8-bit.
- The exact-count CUDA operator is bit-true against the reference at shape
  `[8,16,128] x [128,128]` and runs in 0.0665 ms versus 25.418 ms, a 382.29x
  operator-only speedup. Transfer mismatch, read noise, or telemetry selects
  the explicit bit-plane path instead of this ideal-codebook shortcut.

Short 8,191-train-target/2,047-test-target pilots use merged LoRA weights inside
the W8A8/BPBS path and report four matched controls:

| Model | BPBS hardware PPL | ADC-off W8A8 PPL | Same adapted FP PPL | Base FP PPL | Hardware - ADC-off NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| TinyLlama-1.1B | 11.87 | 11.81 | 11.57 | 14.26 | 0.0046 |
| Qwen2.5-3B-Instruct | 16.25 | 16.17 | 14.86 | 20.15 | 0.0051 |
| Gemma-2B | 28.34 | 28.25 | 26.94 | 633.58 | 0.0032 |

All runs have 100% profiled eligible-MAC coverage. The Gemma Base-FP prefix is
anomalous and is not evidence of a hardware improvement. These are single-seed
pilots, not formal model-quality results. In particular, beating an unadapted
base model after task adaptation is not equivalent to matching the same
adapted model in full precision.

## Findings

| Model | Config | PPL | Interpretation |
| --- | --- | ---: | --- |
| TinyLlama-1.1B | clean | 10.22 | baseline |
| TinyLlama-1.1B | AIMC alpha=0.1 | 12.04 | mild degradation |
| TinyLlama-1.1B | AIMC alpha=0.2 | 57.67 | strong degradation |
| TinyLlama-1.1B | AIMC alpha=0.2 strict lm_head-only clean, tensor scale | 48.77 | 154/155 wrapped modules still use AIMC |
| TinyLlama-1.1B | AIMC alpha=0.2 strict lm_head-only clean, hidden-channel scale | 16.48 | 154/155 wrapped modules still use AIMC |
| TinyLlama-1.1B | AIMC alpha=0.2 strict lm_head-only clean, inverse-response compensated | 10.22 | near clean baseline, 154/155 wrapped modules still use AIMC |
| TinyLlama-1.1B | AIMC alpha=0.2 protect first4+lm_head | 20.68 | 126/155 wrapped modules still use AIMC |
| TinyLlama-1.1B | AIMC alpha=0.2 protect first8+lm_head | 16.20 | lower PPL, but only 98/155 wrapped modules use AIMC |
| TinyLlama-1.1B | AIMC alpha=0.2 + ADC6 dynamic | 16603.01 | ADC bottleneck dominates |
| Qwen2.5-3B | clean | 11.36 | baseline |
| Qwen2.5-3B | AIMC alpha=0.1 | 12.53 | mild degradation |
| Qwen2.5-3B | AIMC alpha=0.2 | 37.50 | strong degradation |
| Qwen2.5-3B | AIMC alpha=0.2 strict lm_head-only clean, tensor scale | 38.20 | 252/253 wrapped modules still use AIMC |
| Qwen2.5-3B | AIMC alpha=0.2 strict lm_head-only clean, token-axis scale | 33.02 | 252/253 wrapped modules still use AIMC |
| Qwen2.5-3B | AIMC alpha=0.2 strict lm_head-only clean, inverse-response compensated | 11.36 | near clean baseline, 252/253 wrapped modules still use AIMC |
| Qwen2.5-3B | AIMC alpha=0.2 protect last4+lm_head | 30.50 | 224/253 wrapped modules still use AIMC |
| Qwen2.5-3B | AIMC alpha=0.2 protect last8+lm_head | 26.53 | lower PPL, but only 196/253 wrapped modules use AIMC |
| Gemma-2B | clean | 44.90 | weak local baseline on this text/tokenizer setting |
| Gemma-2B | AIMC alpha=0.1 | 35.33 | non-monotonic result; not claimed as method gain |
| Gemma-2B | AIMC alpha=0.2 strict lm_head-only clean, inverse-response compensated | 44.88 | near clean baseline, 126/127 wrapped modules still use AIMC |

Full-network DIMC activation bit faults are catastrophic:
- TinyLlama: p=1e-7, 1e-6, 1e-5, and 1e-4 all give PPL above 2.1e6.
- Qwen2.5-3B: p=1e-7 gives PPL 2.52e9; p=1e-6 and p=1e-5 diverge to NaN.

Layer-scope control matters:
- TinyLlama with only `lm_head` perturbed at p=1e-5 gives PPL 12.69.
- Qwen2.5-3B with only `lm_head` perturbed at p=1e-5 gives PPL 157.71.
- Gemma-2B with only `lm_head` perturbed at p=1e-5 gives PPL 205621.25.

The gap between full-network bit faults and `lm_head`-only bit faults indicates
that LLM failures are dominated by accumulated hidden-state corruption through
many transformer blocks, not merely the final output projection.

## Legacy Lower-PPL Strategy Under Majority-Quantized Constraint

The protected-layer and inverse-compensation options in this archived section
are diagnostic oracles only and are not part of the current method.

The preferred optimization target is not "make most layers clean." The main
reported strategy keeps most matrix modules on the AIMC path and protects a
small sensitive subset:

- TinyLlama alpha=0.2: full AIMC wraps 155 modules and gives PPL 57.67.
  Protecting `lm_head` plus the first 4 transformer blocks leaves 126/155
  modules wrapped (81.3%) and lowers full-test PPL to 20.68. Protecting the
  first 8 blocks lowers PPL further to 16.20, but the wrapped fraction drops to
  98/155 (63.2%).
- Qwen2.5-3B alpha=0.2: full AIMC wraps 253 modules and gives PPL 37.50.
  Protecting `lm_head` plus the last 4 transformer blocks leaves 224/253
  modules wrapped (88.5%) and lowers PPL to 30.50. Protecting the last 8 blocks
  lowers PPL to 26.53 with 196/253 modules wrapped (77.5%).
- Configurations that protect the whole transformer trunk and perturb only
  `lm_head` are diagnostic lower bounds. They show how much trunk corruption
  matters, but they are not the preferred deployment point because almost no
  layers remain on the IMC path.

If the constraint is stricter and every transformer-trunk Linear must remain
quantized/IMC-mapped except boundary modules such as `lm_head`, clean-block
protection is not an acceptable main method. Use quantized-path calibration
instead:

- TinyLlama alpha=0.2 with only `lm_head` excluded keeps 154/155 modules
  wrapped. Tensor-scale AIMC gives PPL 48.77; hidden-channel calibration
  (`--cubic-granularity channel --channel-axis -1`) keeps the same wrapped
  count and lowers full-test PPL to 16.48.
- Qwen2.5-3B alpha=0.2 with only `lm_head` excluded keeps 252/253 modules
  wrapped. Tensor-scale AIMC gives PPL 38.20; token-axis calibration
  (`--cubic-granularity channel --channel-axis 1`) keeps the same wrapped count
  and lowers full-test PPL to 33.02. Hidden-channel calibration diverged in the
  32k-token sweep for this model, so the calibration axis is model dependent.
- Alpha=0.1 remains the strongest strict-quantized non-training point in the
  current runs: TinyLlama PPL 12.04 and Qwen2.5-3B PPL 12.53 with all matrix
  modules wrapped.
- If the AIMC transfer function is calibrated and inverse-response compensation
  is allowed, alpha=0.2 can also be made baseline-level while keeping the trunk
  wrapped: TinyLlama reaches PPL 10.2243 versus clean 10.2242 with 154/155
  modules wrapped, Qwen2.5-3B reaches PPL 11.3627 versus clean 11.3620 with
  252/253 modules wrapped, and Gemma-2B reaches PPL 44.8810 versus clean 44.9037
  with 126/127 modules wrapped. This is an upper bound for calibrated hardware
  correction, not evidence that uncorrected alpha=0.2 is benign.
- If alpha=0.2 is fixed and inverse compensation is not allowed, the next
  method should be QAT/adapter/ADC-LoRA on the same wrapped path, not unwrapping
  more transformer blocks.

## Legacy Modeling Implications

1. AIMC cubic nonlinearity at alpha=0.1 is measurable but often tolerable for
   stronger LLMs; alpha=0.2 can sharply degrade perplexity.
2. ADC output quantization is a separate bottleneck. TinyLlama alpha=0.2 with
   dynamic ADC6 jumps from PPL 57.67 to 16603.01, so low ADC bit-width must be
   modeled explicitly.
3. DIMC bit-level activation faults require much stricter reliability for LLMs
   than for image classification. Even p=1e-7 across all matrix operators is
   catastrophic in these full-test measurements.
4. Layer protection or fault isolation is essential. Protecting only `lm_head`
   does little for AIMC alpha=0.2, but limiting DIMC faults to `lm_head` is far
   less damaging than injecting them throughout the transformer stack.
5. To reduce PPL while keeping most layers quantized, choose a wrapped-module
   budget first, then sweep layer protection under that budget. TinyLlama is
   more sensitive to early transformer blocks, while Qwen2.5-3B benefits more
   from protecting late blocks.
6. Under the stricter trunk-quantized rule, tune calibration granularity before
   changing layer coverage: it preserves the wrapped count and can reduce PPL
   substantially, but the best axis is model dependent.

## Outlier and Divergence Policy

LLM PPL now records raw and diagnostic robust metrics separately:

- `ppl`: primary metric. It is computed from all chunks. If any chunk produces
  NaN/inf loss, the run is marked `eval_status=diverged` and raw `ppl` remains
  NaN instead of silently dropping the bad chunk.
- `llm_chunk_metrics.csv`: per-run chunk log with start/end token index,
  chunk NLL, chunk PPL, finite flag, IQR outlier flag, and trimmed flag.
- `finite_ppl`: diagnostic metric computed over finite chunks only. It is for
  debugging where divergence starts, not for headline comparison.
- `trimmed_ppl`: diagnostic metric after removing the highest-loss finite
  chunks according to `trim_fraction`. It explains long-tail sensitivity but
  must not replace raw PPL in formal claims.
- `outlier_chunk_count` and `outlier_token_fraction`: high-loss chunk markers
  using `Q3 + outlier_iqr_multiplier * IQR` over finite chunk average NLL.

This policy avoids two common errors: hiding true hardware failure by removing
NaN/inf chunks, and over-interpreting a single raw PPL number without knowing
whether it came from broad degradation or a small set of pathological chunks.
