# Feasible Graph Configuration Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add a constrained graph-configuration selector that minimizes downstream projected error only among candidates meeting explicit local-NMSE and ADC-saturation budgets.

**Architecture:** Extend `RangeScore` with feasibility telemetry and keep the existing weighted selector backward compatible. A new selection mode applies a lexicographic key over feasibility, normalized worst constraint violation, projected error, and deterministic ties; the ImageNet entry point validates and forwards the new controls.

**Tech Stack:** Python 3.12, PyTorch, pytest, Ruff, existing AIMC range-calibration pipeline.

---

### Task 1: Constrained Selection Semantics

**Files:**
- Modify: `tests/test_range_calibration.py`
- Modify: `src/imc_challenge/range_calibration.py`

**Step 1: Write the failing tests**

Add tests showing that `choose_gain_shift(..., selection_mode="feasible_projected")`:

1. rejects the smallest projected-error candidate when it exceeds the
   saturation budget;
2. chooses the smallest projected error among feasible candidates;
3. chooses the smallest normalized worst violation when all candidates are
   infeasible.

Use small explicit tensors and assert `gain_shift`, `feasible`, and
`constraint_violation`.

**Step 2: Verify RED**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_range_calibration.py -k feasible_projected
```

Expected: failures because the mode, budgets, and score fields do not exist.

**Step 3: Implement the minimal selector**

Add `feasible: bool` and `constraint_violation: float` to `RangeScore`. Extend
the objective application with:

```python
violation = max(
    max(score.local_nmse / local_nmse_budget - 1.0, 0.0),
    max(score.saturation_ratio / saturation_budget - 1.0, 0.0),
)
```

For constrained mode, set `objective=score.projected_error`, populate the new
fields, and sort by `(not feasible, constraint_violation, objective,
local_mse, abs(gain_shift), gain_shift)`. Preserve the current weighted
objective and ordering when `selection_mode="weighted"`.

**Step 4: Verify GREEN**

Run the same targeted test command and expect all selected tests to pass.

### Task 2: Model Calibration And Artifact Propagation

**Files:**
- Modify: `tests/test_range_calibration.py`
- Modify: `src/imc_challenge/range_calibration.py`

**Step 1: Write the failing test**

Extend the model calibration test to request constrained mode and assert every
CSV row has `feasible` and `constraint_violation`, with exactly one selected
candidate per layer.

**Step 2: Verify RED**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_range_calibration.py
```

Expected: artifact-field assertions fail.

**Step 3: Propagate controls**

Add keyword arguments to `calibrate_model_gain_shifts`, pass them through the
shared score function, and write the two feasibility fields into every row.

**Step 4: Verify GREEN**

Run the full range-calibration test file and expect it to pass.

### Task 3: ImageNet CLI And Validation

**Files:**
- Modify: `tests/test_run_imagenet_qat.py`
- Modify: `scripts/run_imagenet_qat.py`

**Step 1: Write the failing tests**

Test parsing of:

```text
--range-selection-mode feasible_projected
--range-local-nmse-budget 0.01
--range-saturation-budget 0.001
```

Add direct validation tests showing constrained mode rejects zero or missing
budgets, while weighted mode remains valid without them.

**Step 2: Verify RED**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_run_imagenet_qat.py -k range_selection
```

Expected: parser or validation failures because the controls do not exist.

**Step 3: Implement CLI wiring**

Add the three parser arguments, a small `validate_range_selection(args)`
helper, call it before calibration, and forward the mode and budgets into
`calibrate_model_gain_shifts`.

**Step 4: Verify GREEN**

Run both targeted test files and expect all tests to pass.

### Task 4: Format, Verify, And Commit

**Files:**
- Modify: `src/imc_challenge/range_calibration.py`
- Modify: `scripts/run_imagenet_qat.py`
- Modify: `tests/test_range_calibration.py`
- Modify: `tests/test_run_imagenet_qat.py`

**Step 1: Format**

```bash
/home/wyj24/.codex/skills/run-code-formatters/scripts/format_code.py \
  src/imc_challenge/range_calibration.py scripts/run_imagenet_qat.py \
  tests/test_range_calibration.py tests/test_run_imagenet_qat.py
```

**Step 2: Run full verification**

```bash
PYTHONPATH=src pytest -q
ruff check src/imc_challenge/range_calibration.py scripts/run_imagenet_qat.py \
  tests/test_range_calibration.py tests/test_run_imagenet_qat.py
git diff --check
```

**Step 3: Commit**

```bash
git add src/imc_challenge/range_calibration.py scripts/run_imagenet_qat.py \
  tests/test_range_calibration.py tests/test_run_imagenet_qat.py
git commit -m "feat: constrain graph configuration search"
```

### Task 5: V1 Cross-Architecture Falsification

Run configuration-only pilots from the same locked clean-Q checkpoints on
ResNet-50 and DeiT-Small using the same candidate set, `0.01` NMSE budget, and
`0.001` saturation budget. Reevaluate Base-FP, Adapted-FP, Clean-Q, and five
hardware seeds. Compare against the existing Local-NMSE and weighted-hybrid
runs. Do not promote the selector if it fails to beat Local-NMSE on either
architecture.
