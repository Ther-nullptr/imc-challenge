# Dual-Track Challenge and AAAI Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Split the project into an evidence-isolated CNN/ViT noise challenge track and a narrow execution-graph-exact low-bit-ADC AAAI track while retaining one shared simulator.

**Architecture:** Shared code remains under `src/imc_challenge`; each track owns its front door, experiment matrix, claim matrix, result namespace, and formal gates. A new distribution profiler supplies weight/activation-tail evidence to the challenge, while deterministic matrix orchestration and correctness-gate freshness prevent pilot, challenge, and paper evidence from being pooled.

**Tech Stack:** Python 3.12, PyTorch, Transformers, torchvision/timm, pytest, CSV/JSON, CUDA/Triton, AAAI 2027 LaTeX.

**Design reference:** `docs/plans/2026-07-25-dual-track-challenge-aaai-design.md`

---

### Task 1: Add Two Explicit Project Front Doors

**Files:**
- Create: `challenge/README.md`
- Create: `challenge/experiment_matrix.md`
- Create: `challenge/claim_evidence_matrix.csv`
- Create: `configs/challenge/vision_pilot.json`
- Create: `configs/challenge/vision_formal.json`
- Create: `configs/paper/vision_pilot.json`
- Create: `configs/paper/vision_formal.json`
- Create: `tests/test_track_boundaries.py`
- Modify: `README.md`
- Modify: `paper/README.md`

**Step 1: Write failing boundary tests**

Create tests that parse every new JSON and CSV artifact. Require:

```python
def test_challenge_and_paper_use_distinct_result_roots():
    challenge = load_json("configs/challenge/vision_pilot.json")
    paper = load_json("configs/paper/vision_pilot.json")
    assert challenge["track"] == "challenge"
    assert paper["track"] == "paper"
    assert challenge["results_root"] == "results/challenge"
    assert paper["results_root"] == "results/paper"


def test_paper_scope_excludes_noncore_instances():
    matrix = load_json("configs/paper/vision_pilot.json")
    assert matrix["base"]["aimc_datapath"] == "generic_tile"
    assert matrix["base"]["backend"] == "aimc"
    assert "llm" not in matrix["base"]["task"]
```

Also require unique claim IDs and the fields
`claim_id,section,claim,evidence,status,reviewer_risk` in both claim matrices.
The boundary test intentionally inspects raw JSON; Cartesian expansion is added
and tested in Task 2.

**Step 2: Run the tests and confirm failure**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_track_boundaries.py
```

Expected: FAIL because the track files and matrix loader do not yet exist.

**Step 3: Create minimal front doors and matrices**

The root README must explain:

- `challenge/` answers architecture sensitivity and mitigation;
- `paper/` answers generic tiled ADC placement and graph-exact QAT;
- `src/imc_challenge/` is shared;
- historical `report/` and `results/runs*` are archives, not pooled evidence.

Challenge pilot rows use ResNet-50 and DeiT-Small with 2,048 validation images
and named one-factor perturbations. Paper pilot rows use the same pair, W8A8,
one fixed ADC width per run, generic tiled AIMC, and no compensation or
protected patterns.

Formal matrices set all sample limits to `null`, declare complete ImageNet
training/validation, and record required software and hardware seed counts.

**Step 4: Run the focused test**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_track_boundaries.py
```

Expected: PASS.

**Step 5: Commit**

```bash
git add README.md challenge configs/challenge configs/paper paper/README.md tests/test_track_boundaries.py
git commit -m "docs: add challenge and paper project boundaries"
```

### Task 2: Implement Deterministic Matrix Expansion and Guards

**Files:**
- Create: `src/imc_challenge/experiment_matrix.py`
- Create: `tests/test_experiment_matrix.py`
- Modify: `tests/test_track_boundaries.py`

**Step 1: Write failing matrix tests**

Test canonical expansion, deterministic keys, and guards:

```python
def test_expand_matrix_is_deterministic():
    matrix = {
        "track": "paper",
        "base": {"task": "vision", "adc_mode": "fixed"},
        "axes": {"model_id": ["resnet50", "deit_small"], "adc_bits": [6, 8]},
    }
    first = expand_matrix(matrix)
    second = expand_matrix(matrix)
    assert first == second
    assert len({row["run_key"] for row in first}) == 4


def test_paper_guard_rejects_mixed_adc_and_bypass():
    with pytest.raises(ValueError, match="uniform ADC"):
        validate_row({"track": "paper", "adc_bits_by_layer": {"x": 8}})
    with pytest.raises(ValueError, match="protected"):
        validate_row({"track": "paper", "protect_layer_patterns": "block.0"})
```

Formal vision rows must reject non-null `train_limit` or `val_limit`, dynamic
ADC range, inverse compensation, missing MAC-coverage requirements, and fewer
than three software seeds. Challenge rows may include diagnostics but must
carry `evidence_scope=diagnostic`.

**Step 2: Run tests and confirm failure**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_experiment_matrix.py
```

Expected: import failure.

**Step 3: Implement the loader**

Provide:

```python
def canonical_json(payload: Mapping[str, object]) -> str: ...
def deterministic_run_key(row: Mapping[str, object]) -> str: ...
def expand_matrix(matrix: Mapping[str, object]) -> list[dict[str, object]]: ...
def load_matrix(path: str | Path) -> dict[str, object]: ...
def validate_row(row: Mapping[str, object]) -> None: ...
```

Expansion uses the Cartesian product of sorted axis names while preserving
axis-value order. `run_key` is the first 16 hex digits of SHA-256 over canonical
JSON without `run_key`.

**Step 4: Run focused tests**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_experiment_matrix.py tests/test_track_boundaries.py
```

Expected: PASS.

**Step 5: Commit**

```bash
git add src/imc_challenge/experiment_matrix.py tests/test_experiment_matrix.py tests/test_track_boundaries.py
git commit -m "feat: validate deterministic track matrices"
```

### Task 3: Add Weight and Activation Distribution Statistics

**Files:**
- Create: `src/imc_challenge/distribution_analysis.py`
- Create: `tests/test_distribution_analysis.py`

**Step 1: Write failing scalar-statistic tests**

Use a hand-computable tensor and independently calculate:

```python
def test_distribution_summary_reports_tail_and_range_metrics():
    values = torch.tensor([-4.0, -1.0, 0.0, 1.0, 4.0])
    row = summarize_tensor(values)
    assert row["num_values"] == 5
    assert row["zero_fraction"] == pytest.approx(0.2)
    assert row["absmax"] == 4.0
    assert row["std"] == pytest.approx(values.std(unbiased=False).item())
    assert row["kurtosis"] == pytest.approx(expected_population_kurtosis(values))
```

Test constant and all-zero tensors without NaN, deterministic bounded
subsampling, `q99_9_over_q50`, tail mass beyond three population standard
deviations, top-one-percent energy share, and channel-range coefficient of
variation.

**Step 2: Run and confirm failure**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_distribution_analysis.py
```

Expected: import failure.

**Step 3: Implement tensor summaries**

Implement:

```python
@dataclass(frozen=True)
class DistributionSummary:
    num_values: int
    mean: float
    std: float
    absmax: float
    kurtosis: float
    zero_fraction: float
    tail_mass_3sigma: float
    q99_9_over_q50: float
    top_1pct_energy_share: float
    group_range_cv: float | None


def deterministic_sample(values: Tensor, max_values: int) -> Tensor: ...
def summarize_tensor(values: Tensor, group_axis: int | None = None) -> dict[str, int | float | None]: ...
```

Use population moments. Ratios with a zero denominator return `None` and a
separate denominator-zero flag rather than infinity.

**Step 4: Run focused tests**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_distribution_analysis.py
```

Expected: PASS.

**Step 5: Commit**

```bash
git add src/imc_challenge/distribution_analysis.py tests/test_distribution_analysis.py
git commit -m "feat: measure model distribution tails"
```

### Task 4: Add Model-Level Distribution Profiling

**Files:**
- Modify: `src/imc_challenge/distribution_analysis.py`
- Create: `scripts/profile_imagenet_distributions.py`
- Create: `tests/test_profile_imagenet_distributions.py`
- Modify: `src/imc_challenge/trace.py`

**Step 1: Write failing hook and artifact tests**

Create a two-layer model and verify:

- one weight row per eligible `Linear`/`Conv2d`;
- activation rows preserve layer names and `module_type`;
- hooks are removed after profiling;
- repeated profiling with the same batches is deterministic;
- `weight_distributions.csv`, `activation_distributions.csv`, and
  `distribution_manifest.json` are required artifacts.

**Step 2: Run and confirm failure**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_profile_imagenet_distributions.py
```

Expected: missing API/script failure.

**Step 3: Implement the profiler**

Add:

```python
def profile_weight_distributions(
    model: nn.Module,
    eligible_types: tuple[type[nn.Module], ...] = (nn.Linear, nn.Conv2d),
) -> list[dict[str, object]]: ...


@contextmanager
def activation_distribution_hooks(
    model: nn.Module,
    accumulator: ActivationDistributionAccumulator,
): ...
```

The accumulator stores bounded deterministic samples per layer rather than all
activations. For transformers, it reports token-axis and hidden-channel range
heterogeneity when the tensor rank permits; for CNNs, it reports channel-axis
heterogeneity.

The CLI reuses the audited ImageNet dataset and model-loading conventions,
accepts only a training/calibration split for activations, and writes through
`RunTrace` under `results/challenge/distributions`.

**Step 4: Run tests and one CPU smoke**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_distribution_analysis.py tests/test_profile_imagenet_distributions.py tests/test_trace.py
PYTHONPATH=src python scripts/profile_imagenet_distributions.py --help
```

Expected: tests pass and help exits zero.

**Step 5: Commit**

```bash
git add src/imc_challenge/distribution_analysis.py src/imc_challenge/trace.py scripts/profile_imagenet_distributions.py tests/test_profile_imagenet_distributions.py
git commit -m "feat: profile CNN and ViT distributions"
```

### Task 5: Build Track-Specific Matrix Runners

**Files:**
- Create: `src/imc_challenge/matrix_runner.py`
- Create: `scripts/run_challenge_matrix.py`
- Create: `scripts/run_paper_matrix.py`
- Create: `tests/test_matrix_runner.py`
- Modify: `src/imc_challenge/trace.py`

**Step 1: Write failing command and resume tests**

Test that a matrix row becomes an argv list without shell interpolation, that
booleans map to flags, `None` values are omitted, and the runner never emits
`adc_bits_by_layer`.

Create temporary run directories and require skip only when:

- `status.json` says `complete`;
- stored `run_key` matches;
- every expected artifact exists;
- artifact SHA-256 matches its manifest.

Interrupted, failed, stale, or incomplete runs must not be skipped.

**Step 2: Run and confirm failure**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_matrix_runner.py
```

Expected: import failure.

**Step 3: Implement dry-run and resumable execution**

Provide:

```python
def build_command(row: Mapping[str, object]) -> list[str]: ...
def inspect_completion(run_dir: Path, row: Mapping[str, object]) -> CompletionState: ...
def plan_matrix(matrix_path: Path) -> list[PlannedRun]: ...
def execute_matrix(..., dry_run: bool, max_parallel: int = 1) -> None: ...
```

Initial execution is serial and fail-closed. Parallel scheduling is a later
performance feature. Each wrapper sets a fixed result root and writes a
track-level manifest containing every planned, skipped, completed, and failed
run. A failed child process remains in the manifest and does not abort summary
generation.

**Step 4: Run tests and dry runs**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_matrix_runner.py tests/test_experiment_matrix.py
PYTHONPATH=src python scripts/run_challenge_matrix.py --config configs/challenge/vision_pilot.json --dry-run
PYTHONPATH=src python scripts/run_paper_matrix.py --config configs/paper/vision_pilot.json --dry-run
```

Expected: deterministic commands and distinct result roots.

**Step 5: Commit**

```bash
git add src/imc_challenge/matrix_runner.py src/imc_challenge/trace.py scripts/run_challenge_matrix.py scripts/run_paper_matrix.py tests/test_matrix_runner.py
git commit -m "feat: orchestrate isolated experiment tracks"
```

### Task 6: Freeze a Freshness-Checked Correctness Gate

**Files:**
- Create: `src/imc_challenge/correctness_gate.py`
- Create: `scripts/build_correctness_gate.py`
- Create: `tests/test_correctness_gate.py`
- Modify: `src/imc_challenge/matrix_runner.py`
- Modify: `configs/paper/vision_formal.json`

**Step 1: Write failing fingerprint tests**

Build a temporary source tree and verify that the fingerprint changes when any
tracked simulator, quantizer, QAT, or matrix-runner source changes. It must not
depend on timestamps or generated results.

Test that formal paper runs reject:

- missing correctness gate;
- failed required command;
- stale source fingerprint;
- missing generic reference/CUDA parity result;
- a gate generated from a dirty tree unless explicitly marked diagnostic.

**Step 2: Run and confirm failure**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_correctness_gate.py
```

Expected: import failure.

**Step 3: Implement gate generation and validation**

The gate JSON records:

- schema version and track;
- Git commit and dirty state;
- SHA-256 source fingerprint;
- exact commands and exit codes;
- ADC codebook/rounding convention;
- supported mapped operators;
- CPU suite result;
- CUDA parity result;
- external cross-check status (`passed`, `unavailable`, or `failed`);
- creation time for provenance only.

Freshness compares source fingerprints, not wall-clock age.

**Step 4: Run tests and build a diagnostic gate**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_correctness_gate.py tests/test_matrix_runner.py
PYTHONPATH=src python scripts/build_correctness_gate.py --track paper --diagnostic --output results/paper/correctness_gate.json
```

Expected: tests pass; the diagnostic gate is created but remains ineligible for
formal launch while the worktree is dirty.

**Step 5: Commit**

```bash
git add src/imc_challenge/correctness_gate.py src/imc_challenge/matrix_runner.py scripts/build_correctness_gate.py configs/paper/vision_formal.json tests/test_correctness_gate.py
git commit -m "feat: gate formal runs on fresh correctness evidence"
```

### Task 7: Summarize CNN/ViT Sensitivity Without Pseudoreplication

**Files:**
- Create: `src/imc_challenge/sensitivity_analysis.py`
- Create: `scripts/summarize_challenge_sensitivity.py`
- Create: `tests/test_sensitivity_analysis.py`
- Modify: `challenge/experiment_matrix.md`

**Step 1: Write failing statistical-summary tests**

Use synthetic layer rows from two models per family. Require the summary to:

- retain model as the unit for family-level claims;
- report within-model Spearman correlations;
- report a family interaction estimate only when both families have enough
  models;
- refuse a universal family claim from one model per family;
- distinguish weight, activation, conversion, and task sensitivity metrics.

**Step 2: Run and confirm failure**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_sensitivity_analysis.py
```

Expected: import failure.

**Step 3: Implement scoped summaries**

Provide deterministic rank correlation with tie handling, bootstrap confidence
intervals over images or seeds where raw units exist, and explicit
`claim_scope` values:

- `model_pair_only`;
- `within_family_multi_model`;
- `cross_family_supported`;
- `insufficient_evidence`.

The CLI joins rows only by model ID, layer name, run key, and declared noise
unit. It rejects accidental joins across different ADC widths or range
contracts.

**Step 4: Run tests**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_sensitivity_analysis.py
```

Expected: PASS.

**Step 5: Commit**

```bash
git add src/imc_challenge/sensitivity_analysis.py scripts/summarize_challenge_sensitivity.py tests/test_sensitivity_analysis.py challenge/experiment_matrix.md
git commit -m "feat: summarize architecture noise sensitivity"
```

### Task 8: Rewrite the AAAI Draft Around One Generic Graph

**Files:**
- Modify: `paper/sections/abstract.tex`
- Modify: `paper/sections/introduction.tex`
- Modify: `paper/sections/related_work.tex`
- Modify: `paper/sections/problem.tex`
- Modify: `paper/sections/method.tex`
- Modify: `paper/sections/analysis.tex`
- Modify: `paper/sections/experiments.tex`
- Modify: `paper/sections/conclusion.tex`
- Modify: `paper/appendix/proofs.tex`
- Modify: `paper/claim_evidence_matrix.csv`
- Modify: `paper/experiment_matrix.md`
- Modify: `paper/novelty_and_claims.md`
- Modify: `paper/aaai_submission_readiness.md`
- Test: `tests/test_track_boundaries.py`

**Step 1: Add failing manuscript-scope tests**

Extract section text and require:

```python
assert r"\sum_t Q_{\mathrm{ADC}}" in analysis
assert "generic tiled" in abstract.lower()
```

More importantly, main sections must not contain quantitative BPBS, TinyLlama,
perplexity, DIMC, or mixed-ADC claims. `RAOQ` must be labeled prior/baseline.
The abstract must state that full-data effectiveness remains pending until
formal rows exist.

**Step 2: Run and confirm failure**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_track_boundaries.py -k manuscript
```

Expected: FAIL on current broad manuscript.

**Step 3: Rewrite in two stages**

First write section outlines in `paper/aaai_submission_readiness.md`. Then
convert each main section to complete prose:

- Introduction: deployment constraint, placement gap, exact-forward method,
  three scoped contributions.
- Problem: generic tile only, fixed ADC, state lifecycle, coverage.
- Method: matched Base-FP/Adapted-FP/Clean-Q/HW paths and the projected
  loss-excess constrained objective.
- Analysis: placement noncommutation, tile error accumulation, four-state gap
  audit, positive scale feasibility.
- Experiments: placement construct, full-data CNN/ViT comparison, transfer,
  cost.

Move BPBS and LLM proofs/results out of the main source rather than merely
renaming them.

**Step 4: Validate claims and compile**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_track_boundaries.py
python -c "import csv; list(csv.DictReader(open('paper/claim_evidence_matrix.csv')))"
```

Then run BibTeX and `pdflatex` to convergence. Search the log for undefined
references, multiply defined labels, and overfull boxes.

Expected: seven technical pages plus references, no forbidden scope and no TeX
errors.

**Step 5: Commit**

```bash
git add paper tests/test_track_boundaries.py
git commit -m "docs: narrow AAAI paper to graph-exact ADC QAT"
```

### Task 9: Create the Focused Challenge Report

**Files:**
- Create: `challenge/report/main.tex`
- Create: `challenge/report/references.bib`
- Create: `challenge/report/sections/problem.tex`
- Create: `challenge/report/sections/method.tex`
- Create: `challenge/report/sections/experiments.tex`
- Create: `challenge/report/sections/results.tex`
- Create: `challenge/report/sections/conclusion.tex`
- Create: `challenge/report/figures/README.md`
- Modify: `challenge/README.md`
- Modify: `challenge/claim_evidence_matrix.csv`

**Step 1: Add report-structure checks**

Extend `tests/test_track_boundaries.py` to require the challenge report to
contain:

- separate continuous, ADC/code, and DIMC fault factors;
- weight and activation distribution methods;
- CNN/ViT sensitivity with scoped wording;
- mitigation ladder and coverage;
- no claim that pilot data prove a universal family ordering.

**Step 2: Run and confirm failure**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_track_boundaries.py -k challenge_report
```

Expected: missing report failure.

**Step 3: Write the report skeleton in full prose**

The results section contains evidence-linked placeholders rather than copied
legacy numbers. Historical protected-layer and compensation rows appear only
in a clearly labeled diagnostic subsection. Every quantitative sentence maps
to the challenge claim matrix.

**Step 4: Compile and validate**

Run the challenge claim parser and compile `challenge/report/main.tex`. Inspect
the generated PDF pages that contain the sensitivity framework and experiment
matrix.

**Step 5: Commit**

```bash
git add challenge
git commit -m "docs: scaffold CNN and ViT noise challenge report"
```

### Task 10: Run V0/V1 Evidence and Lock the Next Formal Batch

**Files:**
- Generate: `results/challenge/distributions/*`
- Generate: `results/challenge/manifests/*`
- Generate: `results/paper/manifests/*`
- Modify: `challenge/claim_evidence_matrix.csv`
- Modify: `paper/claim_evidence_matrix.csv`
- Modify: `challenge/experiment_matrix.md`
- Modify: `paper/experiment_matrix.md`

**Step 1: Run final CPU verification**

Run:

```bash
PYTHONPATH=src pytest -q
ruff check src scripts tests
```

Expected: all tests and lint pass.

**Step 2: Guard and run CUDA parity**

Before every GPU process, run the two required `nvidia-smi` inventory commands.
Use an empty card. Run generic reference/vectorized forward and gradient parity
for floor ADC.

**Step 3: Run distribution V0**

Profile ResNet-50 and DeiT-Small weights plus a small training-only activation
calibration subset. Verify complete eligible-layer coverage and inspect
distribution artifacts for finite values.

**Step 4: Dry-run both matrices**

Generate deterministic challenge and paper manifests. Confirm that the paper
manifest contains only generic tiled vision rows and that the challenge
manifest never labels pilot rows formal.

**Step 5: Update only construct claims**

Add evidence rows for routing, artifact completeness, and distribution
profiling. Do not add family sensitivity or method-effectiveness claims until
V1/full-data gates pass.

**Step 6: Commit source and small manifests**

Do not commit model checkpoints or large result directories. Commit locked
configs, claim updates, and compact machine-readable manifests.

```bash
git add challenge paper configs results/challenge/manifests results/paper/manifests
git commit -m "test: lock dual-track experiment manifests"
```

## Completion Criteria

The restructuring phase is complete only when:

1. both tracks have parseable front doors, matrices, claims, and distinct
   result namespaces;
2. matrix guards make pilot/formal and challenge/paper pooling impossible;
3. CNN/ViT distribution profiling is tested and produces finite artifacts;
4. the AAAI main paper contains only the generic graph-exact QAT thesis;
5. the challenge report contains the sensitivity/distribution/mitigation
   program without universal unsupported claims;
6. CPU tests, CUDA parity, lint, CSV validation, and both document builds pass;
7. no formal accuracy or robustness claim is added from V0/V1 evidence.
