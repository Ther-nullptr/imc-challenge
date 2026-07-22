# Low-Bit ADC Full-Coverage IMC-QAT Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build and validate execution-graph-faithful, full-coverage IMC QAT paths for uniform low-bit ADCs, then restructure the project evidence into a hardware-general AAAI-style method paper without inverse compensation or mixed ADC precision.

**Architecture:** A shared operator interface compiles each supported hardware instance into its actual ADC execution graph. `generic_tile` forms one multi-bit partial sum and one ADC conversion per row tile. `jia_bpbs` decomposes two's-complement W/A codes, applies an unsigned ADC to every binary population count, and reconstructs with integer BPBS shift-add. A downstream-aware hardware-configuration search selects only supported knobs, while a matched-clean/hardware dual forward optimizes mean task loss plus CVaR of hardware-induced excess loss. Vision and LLM entry points share tracing, coverage and full-data acceptance gates, but hardware instances never share an incorrect ADC placement or codebook.

**Tech Stack:** Python 3.12, PyTorch, Transformers, torchvision, Triton/CUDA, pytest, pandas, LaTeX/AAAI template.

**Design reference:** `docs/plans/2026-07-22-aaai-low-bit-adc-qat-design.md`

**Repository note:** This workspace currently has no `.git` directory. The commit commands below are required checkpoints once the project is attached to a Git repository; do not initialize Git or claim commits without user authorization.

**2026-07-22 architecture revision:** The paper remains hardware-general; Jia BPBS is a separate CUDA-enabled case study. Any older task text below saying “one ADC per tile partial sum” applies only to `generic_tile`. It must not be used to describe `jia_bpbs`. The Jia 2022 chip uses an 8-bit SAR ADC; lower ADC widths are counterfactual low-bit ADC configurations on the same dataflow, not measured chip operating points.

**2026-07-22 execution status:** Reference/CUDA parity, static/dynamic random-state contracts, ADC telemetry, generic/BPBS Linear and Conv execution graphs, full-coverage LLM LoRA-QAT, per-token activation scaling, and exact-count BPBS CUDA acceleration are implemented. TinyLlama full-data BPBS runs are in the formal matrix; Qwen/Gemma and the selected generic full-data configuration remain in progress. `results/formal/llm_summary.csv` is the authoritative claim-gated aggregate and never pools hardware instances. The task-by-task text below is retained as the implementation audit trail, not as current status.

---

## Phase I: Establish a Correct Measurement Instrument

### Task 1: Lock the ADC Codebook and Error Semantics

**Files:**
- Create: `tests/test_adc_quantization.py`
- Modify: `src/imc_challenge/quantization.py:53-85`
- Modify: `tests/test_qat_cim.py:37-61`

**Step 1: Write failing signed-codebook tests**

Add tests that independently construct the expected integer codes instead of calling the implementation under test:

```python
import torch

from imc_challenge.quantization import adc_quantize


def test_fixed_adc_exposes_twos_complement_codebook_and_saturation():
    x = torch.tensor([-5.0, -2.0, -0.49, 0.49, 1.0, 2.0, 4.0])
    result = adc_quantize(x, bits=3, mode="fixed", step=1.0, ste=False)

    assert torch.equal(result.codes, torch.tensor([-4, -2, 0, 0, 1, 2, 3]))
    assert torch.equal(result.value, result.codes.float())
    assert torch.equal(
        result.saturated,
        torch.tensor([True, False, False, False, False, False, True]),
    )
    assert result.qmin == -4
    assert result.qmax == 3


def test_power_of_two_gain_changes_effective_step_without_changing_bits():
    x = torch.tensor([0.24, 0.51, 1.4])
    base = adc_quantize(x, bits=4, mode="fixed", step=0.25, gain_shift=0, ste=False)
    fine = adc_quantize(x, bits=4, mode="fixed", step=0.25, gain_shift=1, ste=False)

    assert base.qmax == fine.qmax == 7
    assert torch.allclose(fine.effective_step, torch.tensor(0.125))
    assert not torch.equal(base.codes, fine.codes)
```

`saturated` must mark actual clipping of the rounded integer code, not merely values equal to the endpoint.

**Step 2: Run the focused tests and confirm failure**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_adc_quantization.py
```

Expected: collection/import failure because `adc_quantize` and its structured result do not yet exist.

**Step 3: Implement one authoritative ADC primitive**

In `quantization.py`, add:

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class ADCQuantizationResult:
    value: torch.Tensor
    codes: torch.Tensor
    step: torch.Tensor
    effective_step: torch.Tensor
    saturated: torch.Tensor
    qmin: int
    qmax: int


def adc_quantize(
    x: torch.Tensor,
    bits: int,
    mode: Literal["dynamic", "fixed"] = "dynamic",
    clip: float | torch.Tensor | None = None,
    step: float | torch.Tensor | None = None,
    gain_shift: int = 0,
    ste: bool = True,
) -> ADCQuantizationResult:
    if bits <= 1:
        raise ValueError("bits must be greater than one")
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    if mode == "dynamic":
        if clip is not None or step is not None:
            raise ValueError("dynamic ADC derives its own step")
        base_step = (x.detach().abs().amax() / max(qmax, 1)).clamp_min(1e-12)
    elif mode == "fixed":
        if step is None and clip is None:
            raise ValueError("fixed ADC quantization requires clip or step")
        base_step = (
            torch.as_tensor(step, device=x.device, dtype=x.dtype)
            if step is not None
            else torch.as_tensor(clip, device=x.device, dtype=x.dtype) / max(qmax, 1)
        ).clamp_min(1e-12)
    else:
        raise ValueError(f"unsupported adc quantization mode: {mode}")

    gain = float(2**gain_shift)
    analog = x * gain
    raw_codes = torch.round(analog / base_step)
    saturated = (raw_codes < qmin) | (raw_codes > qmax)
    codes = raw_codes.clamp(qmin, qmax).to(torch.int32)
    quantized = codes.to(x.dtype) * base_step / gain
    value = x + (quantized - x).detach() if ste else quantized
    return ADCQuantizationResult(
        value=value,
        codes=codes,
        step=base_step,
        effective_step=base_step / gain,
        saturated=saturated,
        qmin=qmin,
        qmax=qmax,
    )
```

Keep `adc_fake_quantize(...)` as a compatibility wrapper returning `adc_quantize(...).value`. Ensure `clip` means the positive endpoint `qmax * step`, matching current implementation and the design document.

**Step 4: Run focused and legacy tests**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_adc_quantization.py tests/test_qat_cim.py
```

Expected: all tests pass; existing fixed/dynamic behavior is preserved except for explicitly invalid dynamic `clip/step` combinations.

**Step 5: Commit checkpoint**

```bash
git add src/imc_challenge/quantization.py tests/test_adc_quantization.py tests/test_qat_cim.py
git commit -m "fix: define authoritative low-bit ADC codebook"
```

### Task 2: Remove Linear Double ADC and Enforce Bias Placement

**Files:**
- Modify: `tests/test_qat_cim.py`
- Modify: `src/imc_challenge/qat.py:109-120`
- Modify: `src/imc_challenge/cim_simulator.py:57-109`

**Step 1: Write a test that distinguishes one ADC from two**

```python
def test_qat_linear_quantizes_each_tile_once_and_adds_bias_digitally():
    layer = nn.Linear(2, 1, bias=True)
    with torch.no_grad():
        layer.weight.fill_(1.0)
        layer.bias.fill_(0.25)
    wrapper = QATWrapper(
        layer,
        QATConfig(
            input_bits=8,
            weight_bits=8,
            backend="aimc",
            tile_rows=1,
            adc_bits=2,
            adc_mode="fixed",
            adc_step=1.0,
        ),
        "linear",
    ).eval()

    output = wrapper(torch.tensor([[0.8, 0.8]]))

    assert torch.allclose(output, torch.tensor([[2.25]]))
    assert not torch.allclose(output, torch.tensor([[1.0]]))
```

Each 0.8 tile rounds to 1, digital accumulation gives 2, then bias gives 2.25. A second ADC would clip the result.

**Step 2: Confirm the test fails on the current wrapper**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_qat_cim.py::test_qat_linear_quantizes_each_tile_once_and_adds_bias_digitally
```

Expected: FAIL because `QATWrapper.forward()` applies `adc_fake_quantize()` again after `analog_tile_linear()`.

**Step 3: Make ADC ownership explicit**

Change the Linear branch to return `analog_tile_linear()` directly for AIMC. Apply layer-output fake ADC only to the legacy non-AIMC/fake backend if that diagnostic behavior is explicitly requested; otherwise leave ADC disabled there.

```python
if cfg.backend == "aimc":
    return analog_tile_linear(xq, wq, self.module.bias, self._cim_config())
y = F.linear(xq, wq, self.module.bias)
return adc_fake_quantize(...)
```

Document in `analog_tile_linear()` that it owns partial-sum ADC and post-accumulation bias.

**Step 4: Run regression tests**

```bash
PYTHONPATH=src pytest -q tests/test_qat_cim.py tests/test_run_imagenet_qat.py
```

Expected: all pass, including the new single-ADC test.

**Step 5: Commit checkpoint**

```bash
git add src/imc_challenge/qat.py src/imc_challenge/cim_simulator.py tests/test_qat_cim.py
git commit -m "fix: apply ADC once per linear tile"
```

### Task 3: Add Tile-Faithful Conv2d ADC

**Files:**
- Modify: `src/imc_challenge/cim_simulator.py`
- Modify: `src/imc_challenge/qat.py:121-149`
- Modify: `tests/test_qat_cim.py`

**Step 1: Write reference tests for single-tile and multi-tile Conv2d**

Use a 1x1 convolution so the expected tile sums are hand-computable, then a 3x3 grouped convolution compared with a slow im2col reference.

```python
def test_analog_tile_conv2d_adc_precedes_digital_tile_sum():
    x = torch.tensor([[[[0.8]], [[0.8]]]])
    weight = torch.ones(1, 2, 1, 1)
    bias = torch.tensor([0.25])
    cfg = CIMConfig(
        tile_rows=1,
        input_bits=8,
        weight_bits=8,
        adc_bits=2,
        adc_mode="fixed",
        adc_step=1.0,
    )

    actual = analog_tile_conv2d(x, weight, bias, cfg)

    assert torch.allclose(actual, torch.tensor([[[[2.25]]]]))
```

Add a separate test that `groups=2`, stride, padding and dilation match a pure-PyTorch reference when ADC is disabled.

**Step 2: Confirm missing implementation**

```bash
PYTHONPATH=src pytest -q tests/test_qat_cim.py -k analog_tile_conv2d
```

Expected: import or name failure.

**Step 3: Implement a correctness-first im2col reference**

Add `analog_tile_conv2d(...)` that:

1. uses `F.unfold` to obtain `[batch, K, spatial]` patches;
2. handles groups by slicing the corresponding input patch and output-channel groups;
3. transposes patches to `[batch, spatial, K_group]`;
4. calls `analog_tile_linear(..., bias=None)` for each group;
5. concatenates output groups and reshapes to NCHW;
6. adds Conv bias once after digital accumulation.

Do not call `adc_fake_quantize()` on the final Conv output. Keep this path as the numerical reference even after adding a faster CUDA path.

**Step 4: Route AIMC Conv2d through the new primitive**

The AIMC Conv branch should quantize W/A once and call `analog_tile_conv2d`. Non-AIMC fake quantization may continue using `F.conv2d` but must be labeled as a digital diagnostic.

**Step 5: Run tests**

```bash
PYTHONPATH=src pytest -q tests/test_qat_cim.py
```

Expected: all Linear and Conv reference tests pass on CPU.

**Step 6: Commit checkpoint**

```bash
git add src/imc_challenge/cim_simulator.py src/imc_challenge/qat.py tests/test_qat_cim.py
git commit -m "feat: quantize conv partial sums per tile"
```

### Task 4: Make Unsupported Operator Semantics Fail Closed

**Files:**
- Modify: `src/imc_challenge/qat.py:150-179`
- Modify: `src/imc_challenge/instrumentation.py:11-12`
- Modify: `tests/test_qat_cim.py`
- Modify: `tests/test_instrumentation.py`

**Step 1: Add a test for ConvTranspose2d with ADC enabled**

Until a tile-faithful transpose-convolution implementation exists, require a clear error instead of silently quantizing the whole output:

```python
def test_conv_transpose_adc_fails_closed_until_tile_mapping_exists():
    wrapper = QATWrapper(
        nn.ConvTranspose2d(2, 2, 3),
        QATConfig(backend="aimc", adc_bits=6, adc_mode="fixed", adc_clip=4.0),
        "decoder",
    )
    with pytest.raises(NotImplementedError, match="tile-faithful ConvTranspose2d"):
        wrapper(torch.randn(1, 2, 4, 4))
```

**Step 2: Confirm the current implementation incorrectly succeeds**

```bash
PYTHONPATH=src pytest -q tests/test_qat_cim.py::test_conv_transpose_adc_fails_closed_until_tile_mapping_exists
```

Expected: FAIL because the existing implementation applies one ADC after the full operator.

**Step 3: Remove false eligibility from formal coverage**

For formal paper paths, set target types to `(nn.Linear, nn.Conv2d)`. Preserve a separate legacy tuple for diagnostics. Raise `NotImplementedError` only when AIMC ADC is enabled for `ConvTranspose2d`; ADC-off legacy nonlinearity tests may remain functional.

**Step 4: Run instrumentation tests**

```bash
PYTHONPATH=src pytest -q tests/test_qat_cim.py tests/test_instrumentation.py
```

Expected: coverage excludes unsupported operators and no formal path silently uses an invalid ADC placement.

**Step 5: Commit checkpoint**

```bash
git add src/imc_challenge/qat.py src/imc_challenge/instrumentation.py tests/test_qat_cim.py tests/test_instrumentation.py
git commit -m "fix: fail closed for unsupported tiled ADC operators"
```

### Task 4A: Add a Jia AND/BPBS Reference and CUDA-Vectorized Path

**Status:** Core implementation and operator tests completed on 2026-07-22; model-scale telemetry and full experiments remain pending.

**Files:**
- Create: `src/imc_challenge/bpbs.py`
- Create: `tests/test_bpbs.py`
- Create: `scripts/benchmark_bpbs.py`
- Modify: `src/imc_challenge/cim_simulator.py`
- Modify: `src/imc_challenge/qat.py`
- Modify: `scripts/run_imagenet_qat.py`

**Required numerical contract:**

1. Decode signed W/A integers into LSB-first two's-complement planes with a negative MSB coefficient.
2. For each row tile, input bit `i` and weight bit `j`, compute the binary AND population count `c_tij`.
3. Quantize `c_tij` with an unsigned codebook `0..2^b_adc-1` over configured `N_FS`; do not reuse the generic signed ADC primitive.
4. Perform BPBS weighting and accumulation on integer ADC codes, then apply `N_FS/(2^b_adc-1)` once per tile. This matches the digital SIMD path and avoids float summation-order drift.
5. Add bias only after all tile and bit-plane reconstruction.
6. Use the ideal quantized Linear/Conv as the STE surrogate gradient while retaining BPBS values in the forward pass.
7. Reject generic cubic/input-noise/IR-drop options in `jia_bpbs`; JSSC transfer-curve, residual INL and LSB-referenced read noise require separate parameters.

**Acceptance tests:**

- bit-plane reconstruction returns every representable signed code;
- `N_FS=2^b_adc-1` exactly reproduces binary counts;
- coarse ADC changes a hand-computable plane before digital weighting;
- reference and vectorized implementations agree exactly after integer shift-add;
- grouped Conv lowering matches dequantized integer Conv with ADC disabled;
- CPU/CUDA parity passes before timing;
- chunked vectorization respects a configured temporary-plane memory budget.

**Current benchmark evidence:**

On a clean NVIDIA RTX 6000 Ada, shape `[8,16,128] x [128,128]`, W8A8, a 6-bit low-bit ADC operating point, 64-row tiles and 64-row ADC full scale, the reference loop took `16.661 ms` and vectorized CUDA took `0.672 ms` (`24.79x` operator speedup), with zero numerical difference. Source artifact: `results/benchmarks/bpbs_cuda_8x16x128x128_w8a8_adc6.json`. This is a microbenchmark only and must not be described as end-to-end QAT speedup.

TinyLlama model wiring was smoke-tested with `155/155` eligible Linear modules wrapped by `jia_bpbs` (`results/runs_smoke/20260722-120428-llm-ppl-aimc-eb9c1961`). The run used only three predicted tokens and an intentionally coarse diagnostic configuration; it proves routing/coverage and memory viability only, not PPL quality.

DeiT-Tiny model wiring was likewise smoke-tested on one ImageNet sample with `74/74` eligible Conv/Linear modules wrapped (`results/runs_smoke/20260722-120551-imagenet-qat-ptq_eval-aimc-6012968e`). Its top-k result is not an accuracy estimate; the evidence is limited to Conv/Linear routing, full module coverage and successful CUDA execution.

### Task 5: Separate Static Hardware State From Dynamic Read Noise

**Files:**
- Create: `src/imc_challenge/random_state.py`
- Create: `tests/test_random_state.py`
- Modify: `src/imc_challenge/cim_simulator.py`
- Modify: `src/imc_challenge/qat.py`
- Modify: `src/imc_challenge/backends.py`

**Step 1: Write lifecycle tests**

Test these invariants:

- two forwards through one layer share static mismatch but draw different dynamic noise;
- two layers with the same base seed have different streams because `layer_name` is part of seed derivation;
- recreating the same model and seed reproduces both streams;
- `noise_std=0` is bitwise deterministic.

```python
def test_layer_stream_repeats_static_state_but_advances_dynamic_state():
    stream = LayerRandomStream(base_seed=7, layer_name="block.0.fc1")
    static_a = stream.randn_static((4,), device=torch.device("cpu"), dtype=torch.float32, tag="gain")
    static_b = stream.randn_static((4,), device=torch.device("cpu"), dtype=torch.float32, tag="gain")
    dynamic_a = stream.randn_dynamic((4,), device=torch.device("cpu"), dtype=torch.float32, tag="read")
    dynamic_b = stream.randn_dynamic((4,), device=torch.device("cpu"), dtype=torch.float32, tag="read")

    assert torch.equal(static_a, static_b)
    assert not torch.equal(dynamic_a, dynamic_b)
```

**Step 2: Confirm failure**

```bash
PYTHONPATH=src pytest -q tests/test_random_state.py
```

Expected: missing module failure.

**Step 3: Implement stable per-layer seed derivation**

Use `hashlib.sha256(f"{base_seed}:{layer_name}:{tag}")`, never Python's randomized `hash()`. Cache static tensors by `(tag, shape, device, dtype)` and maintain a monotonically increasing dynamic counter. Keep the random stream owned by each wrapper, not recreated inside every forward.

**Step 4: Thread the stream through the simulator**

Pass explicit static tensors or generators into `analog_tile_linear/conv2d`. Remove `_generator(...).manual_seed(seed)` from each forward. Keep static mismatch separate from zero-mean read noise in configuration and metrics.

**Step 5: Run deterministic and stochastic tests**

```bash
PYTHONPATH=src pytest -q tests/test_random_state.py tests/test_qat_cim.py tests/test_backends.py
```

Expected: all lifecycle invariants pass.

**Step 6: Commit checkpoint**

```bash
git add src/imc_challenge/random_state.py src/imc_challenge/cim_simulator.py src/imc_challenge/qat.py src/imc_challenge/backends.py tests/test_random_state.py
git commit -m "fix: model static and dynamic hardware randomness separately"
```

### Task 6: Use the Same Tile Operator for LLM ADC Evaluation

**Files:**
- Modify: `scripts/run_llm_ppl.py`
- Modify: `src/imc_challenge/instrumentation.py`
- Modify: `src/imc_challenge/qat.py`
- Modify: `tests/test_run_llm_ppl.py`
- Modify: `tests/test_instrumentation.py`

**Step 1: Add an LLM-wrapper placement test**

Construct a toy causal LM with an `nn.Linear`, wrap it through the formal mode, and assert its output matches manual per-tile ADC rather than input quantization followed by ideal `F.linear`.

**Step 2: Add explicit protocol modes**

Introduce:

```text
--imc-forward legacy-input
--imc-forward tile
```

Default new runs to `tile`; retain `legacy-input` only so old result directories remain interpretable. Add `formal_adc_valid=false` to legacy metrics and `formal_adc_valid=true` only for the tile path.

**Step 3: Wrap LLM Linear modules with the unified QAT/tile wrapper**

Add W/A bit arguments to `run_llm_ppl.py`, construct `QATConfig`, and use `wrap_qat_model(..., target_types=(nn.Linear,))`. Do not call `AIMCBackend.apply_input()` for formal ADC runs. Preserve module-specific attributes through `QATWrapper.__getattr__` so Transformers modules continue to work.

**Step 4: Run unit and a tiny local-model smoke test**

```bash
PYTHONPATH=src pytest -q tests/test_run_llm_ppl.py tests/test_qat_cim.py tests/test_instrumentation.py
python scripts/run_llm_ppl.py --model-path ~/models/TinyLlama_v1.1 --text-file data/llm/wikitext2_test.txt --backend aimc --imc-forward tile --activation-bits 8 --weight-bits 8 --adc-bits 8 --adc-mode fixed --adc-clip 8 --max-tokens 512 --chunk-size 128 --device cuda:0
```

Expected: tests pass; smoke run is finite and records `formal_adc_valid=true`, uniform ADC bits and full Linear coverage.

Before the GPU command, invoke `gpu-empty-card-guard` and select a currently empty card; do not assume GPU 0 is free.

**Step 5: Commit checkpoint**

```bash
git add scripts/run_llm_ppl.py src/imc_challenge/instrumentation.py src/imc_challenge/qat.py tests/test_run_llm_ppl.py tests/test_instrumentation.py
git commit -m "fix: place LLM ADC on tile partial sums"
```

### Task 7: Inject DIMC Faults During QAT, Not Only Evaluation

**Files:**
- Modify: `src/imc_challenge/qat.py:109-120`
- Modify: `src/imc_challenge/cim_simulator.py:138-161`
- Modify: `tests/test_qat_cim.py`

**Step 1: Write train/eval parity tests**

With identical deterministic fault state and `bit_flip_prob=1`, require train and eval to execute the same code-level perturbation semantics. Gradients in train mode must remain finite through an STE dequantization path.

**Step 2: Confirm current train branch omits bit faults**

```bash
PYTHONPATH=src pytest -q tests/test_qat_cim.py -k dimc_training_fault
```

Expected: FAIL because `digital_bitserial_linear()` is only called when `not self.training`.

**Step 3: Add an STE-enabled DIMC path**

Make `digital_bitserial_linear()` optionally return `x + (x_faulted - x).detach()` and equivalent weight STE values during training. Use the same operator in train and eval; only gradient handling differs.

**Step 4: Run tests**

```bash
PYTHONPATH=src pytest -q tests/test_qat_cim.py
```

Expected: faulted train/eval numerics agree and gradients are finite.

**Step 5: Commit checkpoint**

```bash
git add src/imc_challenge/qat.py src/imc_challenge/cim_simulator.py tests/test_qat_cim.py
git commit -m "fix: inject DIMC code faults during QAT"
```

## Phase II: Add Method Components and Evidence Instrumentation

### Task 8: Record ADC Mechanism Metrics Per Layer

**Files:**
- Create: `src/imc_challenge/adc_observer.py`
- Create: `tests/test_adc_observer.py`
- Modify: `src/imc_challenge/qat.py`
- Modify: `src/imc_challenge/trace.py`
- Modify: `scripts/run_imagenet_qat.py`
- Modify: `scripts/run_llm_ppl.py`

**Step 1: Write aggregation tests**

Test exact counts for code histogram, saturation, element count, squared signal/error, P99/P99.9/P99.99 and positive/negative clipping. Ensure `reset()` clears all state and aggregation does not retain full tensors after update.

**Step 2: Implement streaming observers**

`ADCObserver.update(pre_adc, result)` should accumulate scalar moments and a bounded histogram/reservoir. `summary()` should return:

```text
layer_name, adc_bits, qmin, qmax, effective_step,
num_values, saturation_ratio, positive_saturation_ratio,
negative_saturation_ratio, code_utilization, sqnr_db, nmse,
p99_abs, p999_abs, p9999_abs
```

**Step 3: Attach observers at the partial-sum callsite**

Observers must see every tile before digital accumulation. Do not infer saturation from final layer outputs.

**Step 4: Save `adc_layer_metrics.csv` in each run directory**

Include an aggregate row and preserve layer rows. Add its SHA-256 to the run manifest.

**Step 5: Verify**

```bash
PYTHONPATH=src pytest -q tests/test_adc_observer.py tests/test_trace.py tests/test_qat_cim.py
```

Expected: exact observer tests and existing trace tests pass.

**Step 6: Commit checkpoint**

```bash
git add src/imc_challenge/adc_observer.py src/imc_challenge/qat.py src/imc_challenge/trace.py scripts/run_imagenet_qat.py scripts/run_llm_ppl.py tests/test_adc_observer.py
git commit -m "feat: trace layerwise ADC clipping and code use"
```

### Task 9: Add Parameter- and MAC-Weighted Coverage

**Files:**
- Modify: `src/imc_challenge/instrumentation.py:86-147`
- Modify: `tests/test_instrumentation.py`
- Modify: `scripts/run_imagenet_qat.py`
- Modify: `scripts/run_llm_ppl.py`

**Step 1: Write a toy-model coverage test**

Build two Linear layers with intentionally different sizes, wrap only the small one, and assert module coverage differs from parameter and MAC coverage. Profile one known input so exact MAC values are deterministic.

**Step 2: Implement static parameter coverage and profiled MAC coverage**

Add `coverage_profile(model, example_args, wrapper_types, target_types)` using temporary forward hooks. For each invocation compute:

- Linear MACs: `output.numel() * in_features`;
- Conv2d MACs: `output.numel() * (in_channels/groups) * kernel_h * kernel_w`.

Remove all hooks in a `finally` block. Report eligible/wrapped counts and ratios for modules, parameters and MACs.

**Step 3: Save a layer coverage ledger**

Write `coverage_layers.csv` with layer name, type, wrapped flag, parameters and profiled MACs. Headline coverage must derive from this ledger.

**Step 4: Verify**

```bash
PYTHONPATH=src pytest -q tests/test_instrumentation.py tests/test_run_imagenet_qat.py tests/test_run_llm_ppl.py
```

Expected: exact toy ratios pass and CLI metrics include all three coverage measures.

**Step 5: Commit checkpoint**

```bash
git add src/imc_challenge/instrumentation.py scripts/run_imagenet_qat.py scripts/run_llm_ppl.py tests/test_instrumentation.py
git commit -m "feat: report module parameter and MAC IMC coverage"
```

### Task 10: Implement Downstream-Aware Power-of-Two Range Calibration

**Files:**
- Create: `src/imc_challenge/range_calibration.py`
- Create: `tests/test_range_calibration.py`
- Modify: `src/imc_challenge/qat.py`
- Modify: `scripts/run_imagenet_qat.py`
- Create: `scripts/calibrate_adc_ranges.py`

**Step 1: Write synthetic candidate-selection tests**

Create a toy layer where one gain shift has lower local MSE but projects strongly onto the supplied downstream gradient, while another has slightly higher MSE but lower projected error. Require downstream-aware calibration to choose the second candidate. Add a second case where the saturation penalty changes the choice.

```python
def test_gradient_projected_range_can_differ_from_local_mse():
    clean = torch.tensor([[1.0, 0.0]])
    candidates = {
        -1: torch.tensor([[0.8, 0.0]]),
        0: torch.tensor([[1.0, 0.3]]),
    }
    grad = torch.tensor([[1.0, 0.01]])
    choice = choose_gain_shift(clean, candidates, grad, saturation={-1: 0.0, 0: 0.0})
    assert choice.gain_shift == 0
```

**Step 2: Implement the pure scoring API**

Provide:

```python
@dataclass(frozen=True)
class RangeScore:
    gain_shift: int
    projected_error: float
    local_mse: float
    saturation_ratio: float
    objective: float


def choose_gain_shift(
    clean: torch.Tensor,
    candidates: Mapping[int, torch.Tensor],
    grad: torch.Tensor,
    saturation: Mapping[int, float],
    saturation_weight: float = 1.0,
) -> RangeScore:
    ...
```

Score per sample using squared inner products, average across samples, and use local MSE only as a deterministic tie breaker.

**Step 3: Add per-wrapper deployment state**

Each `QATWrapper` owns an integer `adc_gain_shift`, serialized in `state_dict`. Do not encode a layer map into the frozen global `QATConfig`. Add setters/getters and ensure checkpoint reload preserves shifts.

**Step 4: Implement calibration capture**

On train/calibration data only:

1. run matched clean-q forward/backward and capture layer inputs, clean outputs and output gradients;
2. evaluate candidate shifts, default `{-3,-2,-1,0,1,2,3}`;
3. select shifts with projected error plus saturation penalty;
4. save all candidates to `adc_range_search.csv` and selected shifts to `adc_ranges.json`;
5. reload the JSON and verify identical model output.

Use bounded calibration batches and release captured tensors layer by layer to control memory.

**Step 5: Add CLI arguments**

```text
--adc-range-map PATH
--calibrate-adc-ranges
--adc-gain-shifts=-3,-2,-1,0,1,2,3
--adc-saturation-weight FLOAT
--adc-range-sharing global|operator_family|layer
```

Do not add a per-layer ADC bit map.

**Step 6: Verify**

```bash
PYTHONPATH=src pytest -q tests/test_range_calibration.py tests/test_qat_cim.py tests/test_run_imagenet_qat.py
```

Expected: synthetic selection, state serialization and CLI tests pass.

**Step 7: Commit checkpoint**

```bash
git add src/imc_challenge/range_calibration.py src/imc_challenge/qat.py scripts/calibrate_adc_ranges.py scripts/run_imagenet_qat.py tests/test_range_calibration.py
git commit -m "feat: calibrate downstream-aware power-of-two ADC ranges"
```

### Task 11: Implement Hardware-Excess CVaR Loss

**Files:**
- Create: `src/imc_challenge/robust_loss.py`
- Create: `tests/test_robust_loss.py`
- Modify: `scripts/run_imagenet_qat.py`
- Modify: `tests/test_run_imagenet_qat.py`

**Step 1: Write exact loss tests**

```python
def test_empirical_cvar_averages_the_worst_tail():
    losses = torch.tensor([0.0, 1.0, 2.0, 9.0], requires_grad=True)
    value = empirical_cvar(losses, tau=0.5)
    assert torch.allclose(value, torch.tensor(5.5))
    value.backward()
    assert torch.equal(losses.grad, torch.tensor([0.0, 0.0, 0.5, 0.5]))


def test_hardware_excess_subtracts_detached_matched_clean_loss():
    hardware = torch.tensor([2.0, 4.0], requires_grad=True)
    clean = torch.tensor([1.5, 3.5], requires_grad=True)
    excess = hardware_excess(hardware, clean)
    excess.sum().backward()
    assert torch.equal(hardware.grad, torch.ones(2))
    assert clean.grad is None
```

**Step 2: Confirm failure**

```bash
PYTHONPATH=src pytest -q tests/test_robust_loss.py
```

Expected: missing module failure.

**Step 3: Implement empirical minibatch CVaR**

Validate `0 <= tau < 1`, flatten only the sample/token dimension supplied by the caller, choose `ceil((1-tau)*N)` worst values with `torch.topk`, and return their mean. Keep the matched-clean term detached to prevent the optimizer from increasing clean loss to reduce excess.

**Step 4: Add a dual-forward training helper**

Refactor `run_imagenet_qat.py` so each batch can execute:

1. `clean-q` config with identical W/A and wrappers but no ADC/nonideality;
2. `K` hardware states at the same `adc_bits`;
3. unreduced per-sample CE and KL;
4. mean hardware task loss plus `beta * empirical_cvar(excess, tau)`.

The CLI must include:

```text
--hardware-states-per-batch K
--cvar-weight BETA
--cvar-tau TAU
--hardware-state-range-jitter FLOAT
--static-hardware-seeds LIST
```

There must be no option that samples neighboring ADC bit widths in the proposed-method configuration. Retain BitAug only as a named RAOQ baseline mode.

**Step 5: Verify gradient and configuration behavior**

```bash
PYTHONPATH=src pytest -q tests/test_robust_loss.py tests/test_run_imagenet_qat.py
```

Expected: exact CVaR gradients pass; all sampled hardware configs retain the target ADC bit width.

**Step 6: Commit checkpoint**

```bash
git add src/imc_challenge/robust_loss.py scripts/run_imagenet_qat.py tests/test_robust_loss.py tests/test_run_imagenet_qat.py
git commit -m "feat: optimize CVaR of hardware-induced excess loss"
```

### Task 12: Add a True LLM QAT/Adapter Training Path

**Files:**
- Create: `scripts/run_llm_qat.py`
- Create: `tests/test_run_llm_qat.py`
- Modify: `scripts/run_llm_ppl.py`
- Modify: `src/imc_challenge/robust_loss.py`
- Modify: `src/imc_challenge/qat.py`

**Step 1: Add parser and token-loss tests**

Test that token CE uses `reduction="none"`, masks ignored/padding tokens, and passes hardware-minus-clean token losses to CVaR. Test that all hardware samples retain one requested ADC bit width.

**Step 2: Add full-data and pilot split handling**

Require explicit files:

```text
--train-text-file data/llm/wikitext2_train.txt
--validation-text-file data/llm/wikitext2_validation.txt
--test-text-file data/llm/wikitext2_test.txt
```

Pilot runs may set `--max-train-tokens`; formal runs must set `--formal-full-data`, which rejects token limits and records file hashes.

**Step 3: Add parameter-efficient training without a digital inference bypass**

Use PEFT LoRA if installed. Train adapters on the wrapped model, then:

1. merge adapter weights into base Linear weights;
2. remove adapter modules;
3. re-wrap all eligible merged Linear layers through W/A quantization and tile ADC;
4. verify no `LoraLayer` remains;
5. compute and save module/parameter/MAC coverage.

If PEFT is unavailable, fail with an actionable dependency message; do not silently train only `lm_head`.

**Step 4: Reuse raw-first PPL evaluation**

Call the same sliding-window evaluator as `run_llm_ppl.py`. Save raw PPL, NLL delta, PPL ratio, chunk diagnostics and ADC layer metrics. Trimming remains diagnostic only.

**Step 5: Verify on a toy LM and TinyLlama smoke run**

```bash
PYTHONPATH=src pytest -q tests/test_run_llm_qat.py tests/test_run_llm_ppl.py
python scripts/run_llm_qat.py --model-path ~/models/TinyLlama_v1.1 --train-text-file data/llm/wikitext2_train.txt --validation-text-file data/llm/wikitext2_validation.txt --test-text-file data/llm/wikitext2_test.txt --max-train-tokens 4096 --max-eval-tokens 2048 --weight-bits 8 --activation-bits 8 --adc-bits 8 --adc-mode fixed --adc-clip 8 --cvar-weight 0.1 --cvar-tau 0.9 --device cuda:0
```

Expected: unit tests pass; smoke run produces finite loss/PPL and confirms adapters were merged before formal evaluation. Select a free GPU through `gpu-empty-card-guard` first.

**Step 6: Commit checkpoint**

```bash
git add scripts/run_llm_qat.py scripts/run_llm_ppl.py src/imc_challenge/robust_loss.py src/imc_challenge/qat.py tests/test_run_llm_qat.py
git commit -m "feat: add full-coverage low-bit ADC QAT for LLMs"
```

## Phase III: Make the Correct Path Fast Enough to Train

### Task 13: Vectorize Tile Linear and Add a CUDA ADC Kernel

**Files:**
- Modify: `src/imc_challenge/cim_simulator.py`
- Modify: `src/imc_challenge/fast_ops.py`
- Modify: `tests/test_fast_ops.py`
- Modify: `tests/test_qat_cim.py`
- Modify: `scripts/benchmark_fast_ops.py`

**Step 1: Add numerical parity tests**

Compare a slow loop reference with a vectorized implementation across odd input dimensions, tile sizes, bias/no-bias, ADC bits 4/6/8, clipping and saturation. Require forward parity and STE gradient parity within declared tolerances on CPU and CUDA.

**Step 2: Implement vectorized partial sums**

Pad the input dimension to `num_tiles * tile_rows`, reshape input to `[..., T, M]` and weight to `[O, T, M]`, then compute partials with a batched matmul/einsum. Apply ADC to the `[... , T, O]` partial tensor and reduce over `T`. Keep a chunked output-channel option to bound temporary memory for LLMs.

Do not fuse across the digital tile-sum boundary in a way that changes one-ADC-per-partial semantics.

**Step 3: Add a Triton fixed-ADC elementwise kernel**

Fuse gain, round, clamp, de-scale and saturation-count generation. Keep PyTorch fallback authoritative. Backward uses STE for the value path and no gradients for integer stats.

**Step 4: Benchmark microkernel and end-to-end separately**

Extend the benchmark to report:

- slow reference partial-sum path;
- vectorized PyTorch CUDA;
- vectorized + Triton ADC;
- full QAT train step with teacher and `K=1/2` hardware states;
- peak allocated CUDA memory.

Use representative DeiT and LLM shapes. Warm up, synchronize, report median and interquartile range, and save CSV.

**Step 5: Verify speed without weakening semantics**

```bash
PYTHONPATH=src pytest -q tests/test_fast_ops.py tests/test_qat_cim.py
python scripts/benchmark_fast_ops.py --device cuda:0 --output results/benchmarks/low_bit_adc_ops.csv
```

Expected: parity tests pass. Only claim a speedup for rows where output and gradients pass tolerance.

**Step 6: Commit checkpoint**

```bash
git add src/imc_challenge/cim_simulator.py src/imc_challenge/fast_ops.py scripts/benchmark_fast_ops.py tests/test_fast_ops.py tests/test_qat_cim.py
git commit -m "perf: vectorize tile ADC QAT operators"
```

### Task 14: Optimize Conv Memory and End-to-End QAT Throughput

**Files:**
- Modify: `src/imc_challenge/cim_simulator.py`
- Modify: `src/imc_challenge/fast_ops.py`
- Modify: `scripts/benchmark_fast_ops.py`
- Modify: `tests/test_fast_ops.py`

**Step 1: Add a peak-memory regression test/benchmark**

Use the ResNet-50 first 3x3 Conv shape and assert the optimized implementation does not materialize an unbounded full `[N, spatial, K, O]` tensor.

**Step 2: Implement spatial/output chunking**

Keep the im2col reference, but process bounded spatial chunks or use grouped convolution per input-channel tile where mapping is equivalent. Verify exact parity before selecting the optimized path.

**Step 3: Add automatic backend selection**

Use reference mode for tests/small tensors and optimized mode for supported CUDA shapes. Unsupported layouts must fall back, not silently change mapping.

**Step 4: Run parity and benchmark suites**

```bash
PYTHONPATH=src pytest -q tests/test_fast_ops.py tests/test_qat_cim.py
python scripts/benchmark_fast_ops.py --device cuda:0 --include-conv --output results/benchmarks/low_bit_adc_ops.csv
```

Expected: all parity checks pass and end-to-end ResNet/DeiT throughput is reported independently of microkernel speed.

**Step 5: Commit checkpoint**

```bash
git add src/imc_challenge/cim_simulator.py src/imc_challenge/fast_ops.py scripts/benchmark_fast_ops.py tests/test_fast_ops.py
git commit -m "perf: bound tiled conv QAT memory"
```

## Phase IV: Run the Evidence Program

### Task 15: Add Reproducible Experiment Matrices and Formal-Run Guards

**Files:**
- Create: `configs/paper/vision_pilot.json`
- Create: `configs/paper/vision_formal.json`
- Create: `configs/paper/llm_pilot.json`
- Create: `configs/paper/llm_formal.json`
- Create: `scripts/run_paper_matrix.py`
- Create: `tests/test_run_paper_matrix.py`
- Modify: `src/imc_challenge/trace.py`

**Step 1: Test matrix expansion and invariants**

Require each proposed-method row to satisfy:

```python
assert config["adc_bits"] in {4, 5, 6, 7, 8}
assert "adc_bits_by_layer" not in config
assert config["adc_mode"] == "fixed"
assert config["compensate"] is False
assert config["protected_patterns"] == ""
assert config["imc_forward"] == "tile"
```

Formal vision rows must reject `train_limit` or `val_limit`; formal LLM rows must reject max-token limits.

**Step 2: Encode the staged matrix**

Pilot vision: DeiT-Tiny, W8A8, ADC 4/6/8, one seed, 2,048 train and separate 2,048 validation samples. Include naive, local-MSE range, downstream range, mean QAT and full method.

Formal vision: DeiT-Tiny, ResNet-50, DeiT-Small and Swin-Tiny; W8A8 main, W6A6 secondary; ADC 4/6/8 main and 5/7 trend; complete ImageNet train/validation; three training seeds for primary models.

Formal LLM: TinyLlama plus at least one local base 7B model; W8A8 main; ADC 6/8 main and ADC4 boundary; full declared train and WikiText-2 test; no clean transformer blocks.

**Step 3: Add resumable run orchestration**

Generate a deterministic run key from canonical JSON. Skip only runs whose directory contains a complete status, matching config hash and expected artifacts. Never treat an interrupted metrics file as completion.

**Step 4: Add preflight checks**

Verify data/model paths, free disk, available GPU memory, formal guards and code revision metadata before launch. Invoke `gpu-empty-card-guard` before every GPU batch and assign only currently empty cards.

**Step 5: Verify matrix generation without launching full jobs**

```bash
PYTHONPATH=src pytest -q tests/test_run_paper_matrix.py tests/test_trace.py
python scripts/run_paper_matrix.py --config configs/paper/vision_pilot.json --dry-run
```

Expected: deterministic rows, no mixed ADC maps, and no formal-data violations.

**Step 6: Commit checkpoint**

```bash
git add configs/paper scripts/run_paper_matrix.py src/imc_challenge/trace.py tests/test_run_paper_matrix.py
git commit -m "feat: define reproducible low-bit ADC paper experiments"
```

### Task 16: Run Correctness Gate and Pilot Experiments

**Files:**
- Generated: `results/paper/correctness_gate.json`
- Generated: `results/paper/pilot_manifest.csv`
- Generated: `results/runs/*`
- Modify: `docs/plans/2026-07-22-aaai-low-bit-adc-qat-design.md` only if evidence forces a design revision

**Step 1: Run all CPU tests**

```bash
PYTHONPATH=src pytest -q
```

Expected: all tests pass.

**Step 2: Run CUDA parity tests on an empty GPU**

```bash
PYTHONPATH=src pytest -q tests/test_fast_ops.py tests/test_qat_cim.py -m cuda
```

Expected: all supported CPU/CUDA paths agree within tolerance.

**Step 3: Run reference-equation and external cross-checks**

Reproduce a small RAOQ ADC equation case exactly. If AIHWKit/CrossSim is available, compare a small linear layer under a matched codebook; otherwise record the missing external validation as a limitation, not a pass.

**Step 4: Freeze the correctness gate**

Write a machine-readable artifact containing test commands, exit codes, code hash, codebook convention, supported operators and cross-check status. Formal matrix launch must read this file and refuse to proceed if stale.

**Step 5: Run the pilot matrix**

```bash
python scripts/run_paper_matrix.py --config configs/paper/vision_pilot.json
python scripts/run_paper_matrix.py --config configs/paper/llm_pilot.json
```

Expected: every row has config, environment, data hashes, metrics, coverage ledger and ADC layer metrics.

**Step 6: Apply pilot go/no-go gates**

Advance only methods that beat naive ADC and local-MSE calibration on task metric without increasing saturation or violating coverage. Do not choose candidates on ImageNet full validation or WikiText-2 test labels.

### Task 17: Run Full-Data Vision and LLM Experiments

**Files:**
- Generated: `results/paper/formal_manifest.csv`
- Generated: `results/paper/vision_summary.csv`
- Generated: `results/paper/llm_summary.csv`
- Generated: `results/paper/ablation_summary.csv`
- Generated: `results/paper/efficiency_summary.csv`

**Step 1: Lock formal configurations**

Copy selected hyperparameters into formal JSON, record a config hash and mark it locked. Any later change creates a new analysis version rather than overwriting results.

**Step 2: Run full ImageNet training and validation**

Use the complete train split for QAT and all 50,000 validation images for final metrics. Run required seeds and preserve failed runs. Never relabel an old 2,048-sample-trained checkpoint as a formal full-data QAT result.

**Step 3: Run full LLM training and PPL evaluation**

Train on the complete declared text split, merge adapters, and evaluate all WikiText-2 test tokens with a standard sliding window. Run the clean baseline with exactly the same tokenizer/window settings.

**Step 4: Run ablations and hardware seeds**

Evaluate range-only, tail-only and full method, plus the named baselines. For stochastic hardware, run at least five hardware seeds for each primary checkpoint.

**Step 5: Summarize without cherry-picking**

Aggregate every locked row, including divergence and failed gates. Compute mean/std, confidence intervals, FP gap, clean-q gap, NLL delta, PPL ratio, saturation and all coverage metrics.

**Step 6: Check headline gates**

Write `claim_status` fields such as `near_baseline_pass`, `gap_reduction_only` or `diverged`. The manuscript generator must consume these fields so wording cannot exceed evidence.

## Phase V: Build the AAAI Paper Around Verified Evidence

### Task 18: Create an AAAI Manuscript Scaffold Without Overwriting the Challenge Report

**Files:**
- Create: `paper/main.tex`
- Create: `paper/sections/abstract.tex`
- Create: `paper/sections/introduction.tex`
- Create: `paper/sections/related_work.tex`
- Create: `paper/sections/problem.tex`
- Create: `paper/sections/method.tex`
- Create: `paper/sections/analysis.tex`
- Create: `paper/sections/experiments.tex`
- Create: `paper/sections/conclusion.tex`
- Create: `paper/references.bib`
- Create: `paper/README.md`

**Step 1: Obtain and verify the official AAAI template**

Use the official conference source for the target year. Record the source URL and template hash in `paper/README.md`. Do not fabricate or restyle the template.

**Step 2: Add a seven-page content budget**

Create section files with comment-only outlines derived from the design document. Keep the challenge report in `report/` intact as an evidence archive.

**Step 3: Add anonymous metadata and reproducibility placeholders**

No team name, institution or identifying local paths may appear in the review PDF. Replace `/home/...` and `/data/...` with abstract dataset/model descriptions.

**Step 4: Compile the empty scaffold**

```bash
cd paper
latexmk -pdf -interaction=nonstopmode main.tex
```

Expected: compilation succeeds using the official style.

**Step 5: Commit checkpoint**

```bash
git add paper
git commit -m "docs: scaffold anonymous AAAI low-bit ADC paper"
```

### Task 19: Write the Method and Theory Before Results Prose

**Files:**
- Modify: `paper/sections/problem.tex`
- Modify: `paper/sections/method.tex`
- Modify: `paper/sections/analysis.tex`
- Create: `paper/appendix/proofs.tex`

**Step 1: Invoke `scientific-writing` and write section outlines**

Use full paragraphs in final prose. Preserve the exact codebook, tile ADC placement, hardware contract and no-compensation/no-mixed-ADC definitions from the design.

**Step 2: State propositions at the supported strength**

Include cubic bound, ADC rounding/clipping decomposition, tile accumulation, first-order propagation, margin condition and token NLL bound. Label approximations and assumptions explicitly.

**Step 3: Add complete appendix proofs**

Check each inequality symbolically or numerically with dedicated tests where appropriate. Do not say the theory proves baseline accuracy.

**Step 4: Compile and inspect warnings**

```bash
cd paper
latexmk -pdf -interaction=nonstopmode main.tex
```

Expected: no undefined references/citations and no material overfull boxes.

**Step 5: Commit checkpoint**

```bash
git add paper/sections paper/appendix
git commit -m "docs: formalize low-bit ADC method and analysis"
```

### Task 20: Generate Evidence-Linked Tables and Figures

**Files:**
- Create: `scripts/build_paper_artifacts.py`
- Create: `tests/test_build_paper_artifacts.py`
- Create: `paper/generated/main_results.tex`
- Create: `paper/generated/ablations.tex`
- Create: `paper/generated/robustness.tex`
- Create: `paper/figures/*.pdf`
- Modify: `paper/sections/experiments.tex`

**Step 1: Test claim-gated table generation**

Feed synthetic summary rows where one passes and one fails the near-baseline gate. Require generated captions/text to use “near-baseline” only for the passing row and “reduces the gap” for the failing row.

**Step 2: Generate tables directly from locked CSVs**

Every table row must include a hidden/commented run key or a machine-readable provenance sidecar. Do not hand-copy metrics into LaTeX.

**Step 3: Generate the three required scientific figures**

Create:

1. a vector method schematic showing tile ADC placement and dual-forward QAT;
2. a rounding/clipping/saturation versus task-gap plot across ADC bit widths;
3. a hardware-excess loss tail/CCDF plot across methods and seeds.

Use accessible colors, readable two-column fonts and PDF/vector output. Do not use AI-generated decorative art.

**Step 4: Verify artifact provenance and rendering**

```bash
PYTHONPATH=src pytest -q tests/test_build_paper_artifacts.py
python scripts/build_paper_artifacts.py --results-dir results/paper --paper-dir paper
cd paper
latexmk -pdf -interaction=nonstopmode main.tex
```

Expected: tests pass, every plotted point maps to a locked result row, and PDF compiles.

**Step 5: Commit checkpoint**

```bash
git add scripts/build_paper_artifacts.py tests/test_build_paper_artifacts.py paper/generated paper/figures paper/sections/experiments.tex
git commit -m "docs: generate evidence-linked paper results"
```

### Task 21: Write Introduction, Related Work, Abstract and Conclusion

**Files:**
- Modify: `paper/sections/introduction.tex`
- Modify: `paper/sections/related_work.tex`
- Modify: `paper/sections/abstract.tex`
- Modify: `paper/sections/conclusion.tex`
- Modify: `paper/references.bib`

**Step 1: Complete a primary-source literature audit**

Search 2024--2026 work on low-bit ADC IMC, sensitivity-aware range selection, CVaR/tail-risk quantization and LLM outliers. Prefer official proceedings, publisher pages and author papers. Record a novelty matrix in the appendix or project notes.

**Step 2: Write introduction and related work from the verified gap**

Use one problem and three contributions. Cite RAOQ components as prior work. Do not present simulator breadth, protected layers, inverse compensation or CUDA kernels as equal headline contributions.

**Step 3: Write abstract last**

Insert only full-data, claim-gated results. State uniform ADC precision, full eligible-layer coverage and no inverse compensation in the method sentence.

**Step 4: Write limitations and conclusion**

Disclose simulator-to-silicon gap, range-control hardware assumptions, unsupported operators and any ADC4 failure boundary.

**Step 5: Compile and commit checkpoint**

```bash
cd paper
latexmk -pdf -interaction=nonstopmode main.tex
git add paper/sections paper/references.bib
git commit -m "docs: complete evidence-bounded AAAI narrative"
```

### Task 22: Final Verification and Claim-Evidence Audit

**Files:**
- Create: `paper/claim_evidence_matrix.csv`
- Create: `paper/reproducibility_checklist.md`
- Modify: any paper/code file whose claim or behavior fails audit

**Step 1: Invoke `superpowers:verification-before-completion`**

Treat every requested constraint and every manuscript claim as unproven until checked against current artifacts.

**Step 2: Run the full test and formatting suite**

```bash
PYTHONPATH=src pytest -q
ruff check src scripts tests
ruff format --check src scripts tests
cd paper
latexmk -C
latexmk -pdf -interaction=nonstopmode main.tex
```

Expected: all commands succeed. If Ruff is not configured, use the repository's actual formatter and record that command instead of introducing unrelated tooling.

**Step 3: Audit every formal run invariant**

Programmatically assert:

- formal data limits are absent;
- ADC mode is hardware-static;
- one ADC bit width is used across every eligible layer in a run;
- no inverse compensation or protected clean block is enabled;
- tile forward is used and formal ADC validity is true;
- module, parameter and MAC coverage meet the written claim;
- all required seeds and models are present;
- raw PPL, not trimmed PPL, appears in headline tables.

**Step 4: Audit every manuscript number and sentence**

For each quantitative or novelty claim, record section, claim text, run IDs/source, gate status and reviewer risk. Remove or weaken any claim lacking direct evidence.

**Step 5: Inspect the rendered PDF**

Check anonymity, page count, font size, clipped figures, unreadable legends, overfull text, table width and citation completeness. The first page should identify the actual low-bit ADC problem and method immediately.

**Step 6: Record residual limitations**

Explicitly list missing silicon validation, unsupported ConvTranspose mapping, hardware gain assumptions and any model/bit-width failure. Do not convert missing evidence into future-tense claims in the abstract.

**Step 7: Commit final checkpoint**

```bash
git add src scripts tests configs paper docs/plans
git commit -m "feat: validate full-coverage QAT for low-bit ADCs"
```

---

## Execution Order and Stop Conditions

Tasks 1--7 are a hard correctness gate. Do not run or cite new ADC accuracy/PPL experiments before they pass. Tasks 8--12 establish the method and its observability. Tasks 13--14 are permitted only after numerical reference tests exist. Task 16 must pass before any formal full-data job in Task 17. Paper prose may be scaffolded earlier, but Abstract/Results claims must wait for locked full-data summaries.

Stop and revise the research design when any of these occurs:

- corrected simulation reverses the expected method ranking;
- per-layer power-of-two gain is incompatible with the target chip contract;
- downstream-aware range does not beat local-MSE calibration on independent pilot data;
- CVaR improves only a diagnostic metric while worsening raw task metrics outside the declared Pareto trade-off;
- formal full-coverage or uniform-ADC guards fail;
- literature audit finds the proposed combination is already materially identical to prior work.
