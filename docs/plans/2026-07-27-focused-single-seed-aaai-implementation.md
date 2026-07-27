# Focused Single-Seed AAAI Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Replace the 48-run paper protocol with one predeclared full-data
ResNet-18/DeiT-Small seed, finish the one missing GEC-QAT row, and rewrite the
AAAI paper around the strongest evidence-supported graph-exact low-bit-ADC
result.

**Architecture:** Keep the simulator and formal runner unchanged. Narrow the
paper matrix and fail-closed summary gates, select only software seed 0 from
historical formal artifacts, aggregate four-path and ADC telemetry
deterministically, and generate claims only after the eight focused cells have
been audited. The challenge track remains evidence-isolated and is not launched
as part of this paper plan.

**Tech Stack:** Python 3.12, PyTorch, pytest, JSON/CSV, CUDA, AAAI LaTeX.

---

### Task 1: Lock the Focused Formal Matrix

**Files:**
- Modify: `tests/test_track_boundaries.py`
- Modify: `tests/test_experiment_matrix.py`
- Modify: `src/imc_challenge/experiment_matrix.py`
- Modify: `configs/paper/vision_formal.json`

**Step 1: Write the failing protocol tests**

Change the paper-matrix assertions to require:

```python
assert len(rows) == 8
assert {row["model_id"] for row in rows} == {"resnet18", "deit_small"}
assert {row["method_id"] for row in rows} == {
    "layer_output_qat",
    "vanilla_graph_qat",
    "raoq_g",
    "gec_qat",
}
assert {row["software_seed"] for row in rows} == {0}
```

Keep the challenge matrix test independent. Change the generic formal guard so
one declared software seed is valid and zero seeds fail.

**Step 2: Run the focused tests and verify failure**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_experiment_matrix.py tests/test_track_boundaries.py
```

Expected: FAIL because the paper matrix still has 48 rows and the guard
requires three seeds.

**Step 3: Implement the focused contract**

Set `matrix_id` to `paper-vision-formal-v6-focused`, retain only the
ResNet-18 and DeiT-Small four-method cases, and set:

```json
"software_seed": [0]
```

Change `validate_row` to require at least one declared software seed. Do not
weaken full-data, fixed-range, uniform-ADC, no-bypass, or 100%-coverage guards.

**Step 4: Run the focused tests**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_experiment_matrix.py tests/test_track_boundaries.py
```

Expected: PASS.

**Step 5: Commit**

```bash
git add configs/paper/vision_formal.json src/imc_challenge/experiment_matrix.py tests/test_experiment_matrix.py tests/test_track_boundaries.py
git commit -m "refactor: focus paper matrix on one full-data model pair"
```

### Task 2: Make Formal Summaries Single-Seed and Telemetry-Aware

**Files:**
- Modify: `tests/test_summarize_formal_vision_qat.py`
- Modify: `scripts/summarize_formal_vision_qat.py`

**Step 1: Write failing summary tests**

Require the summarizer to:

- admit only seed 0 to the focused aggregate even when seed 1/2 artifacts
  exist;
- require eight cells: two models by four methods;
- reject missing full validation, dirty provenance, wrong hardware seed, or
  incomplete MAC coverage;
- retain exact Base-FP, Adapted-FP, Clean-Q, and HW top-1 values;
- compute global ADC saturation as
  `sum(num_saturated) / sum(num_values)`;
- compute a conversion-count-weighted mean of the reported per-layer SQNR and
  name it `conversion_weighted_layer_sqnr_db` rather than a global energy
  ratio;
- report the three most saturated layers without changing the claim gate.

Use hand-written temporary CSV fixtures with known weighted results.

**Step 2: Run the tests and verify failure**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_summarize_formal_vision_qat.py
```

Expected: FAIL because the summarizer requires four models and seeds 0/1/2
and does not collect ADC telemetry.

**Step 3: Implement the focused summary**

Set:

```python
REQUIRED_MODELS = ("ResNet-18", "DeiT-Small")
REQUIRED_SOFTWARE_SEEDS = frozenset((0,))
```

Ignore nonselected software seeds in `collect_runs`. Read
`adc_layer_metrics_seed_101.csv` beside each reevaluation and add deterministic
aggregate telemetry fields. Replace the transfer gate with
`architecture_pair_complete`. Keep the strict method-gain gate separate from
the integrity gate so a negative result cannot be relabeled as a win.

**Step 4: Run the tests**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_summarize_formal_vision_qat.py
```

Expected: PASS.

**Step 5: Commit**

```bash
git add scripts/summarize_formal_vision_qat.py tests/test_summarize_formal_vision_qat.py
git commit -m "feat: summarize focused low-bit ADC evidence"
```

### Task 3: Align Claims and Manuscript Protocol Before the Final Run

**Files:**
- Modify: `tests/test_track_boundaries.py`
- Modify: `paper/experiment_matrix.md`
- Modify: `paper/novelty_and_claims.md`
- Modify: `paper/aaai_submission_readiness.md`
- Modify: `paper/README.md`
- Modify: `paper/claim_evidence_matrix.csv`
- Modify: `paper/sections/experiments.tex`
- Modify: `paper/sections/abstract.tex`
- Modify: `paper/sections/introduction.tex`
- Modify: `paper/sections/conclusion.tex`

**Step 1: Write failing manuscript-boundary tests**

Require the manuscript to contain `single predeclared software seed`, the two
focused model names, and an explicit no-cross-seed-statistics limitation.
Reject `48 full-data`, `three software seeds`, and the old four-model
completion claim.

**Step 2: Run the boundary test and verify failure**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_track_boundaries.py
```

Expected: FAIL on the stale protocol prose.

**Step 3: Rewrite the protocol and pending claims**

Describe one representative CNN/ViT pair, full ImageNet data, exact single-run
values, and deterministic hardware replay. Keep the GEC effectiveness claim
pending until DeiT-Small completes. State that ResNet-50/Swin-Tiny profiles are
supplementary and do not support a universal family claim.

**Step 4: Run tests and compile**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_track_boundaries.py
cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Expected: tests PASS and `paper/main.pdf` builds.

**Step 5: Commit**

```bash
git add paper tests/test_track_boundaries.py
git commit -m "docs: narrow AAAI protocol to focused full-data evidence"
```

### Task 4: Rebuild the Gate and Run Only DeiT-Small GEC-QAT

**Files:**
- Update artifact: `results/paper/correctness_gate.json`
- Produce: `results/paper/runs/<run-key>/`

**Step 1: Run the complete CPU and CUDA correctness gate**

Run the repository's gate builder for the current clean commit. It must record
the full CPU suite, exact generic-tile reference/CUDA parity, a clean source
tree, and the current commit.

Expected: all tests pass and exact CUDA parity has zero forward error.

**Step 2: Dry-run the single selected row**

Run:

```bash
PYTHONPATH=src python scripts/run_paper_matrix.py \
  --config configs/paper/vision_formal.json \
  --model-id deit_small --method-id gec_qat --seed 0 --dry-run
```

Expected: exactly one planned row.

**Step 3: Record both required GPU preflights**

Immediately before launch, run:

```bash
nvidia-smi --query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv,noheader
```

Use GPU 0 or 1 and leave GPU 3 unassigned.

**Step 4: Launch the one full-data row**

Run the selected matrix row with `CUDA_VISIBLE_DEVICES` bound to the chosen
card. Do not launch other paper seeds or methods. Poll only near the expected
training/reevaluation transition.

Expected: 1,281,167 training samples, 50,000 validation samples, hardware seed
101, and 100% mapped-MAC coverage.

### Task 5: Generate the Focused Evidence Table

**Files:**
- Produce: `results/paper/formal/vision_runs.csv`
- Produce: `results/paper/formal/vision_summary.csv`
- Produce: `results/paper/formal/vision_summary.json`
- Create: `paper/generated/focused_results.tex`
- Create: `paper/figures/adc_failure_mechanism.pdf`

**Step 1: Run the formal summarizer**

Run:

```bash
PYTHONPATH=src python scripts/summarize_formal_vision_qat.py \
  --runs-dir results/paper/runs \
  --output-dir results/paper/formal
```

Expected: eight eligible aggregate rows or an explicit list of failed/missing
cells.

**Step 2: Audit method positioning**

Use the predeclared rule:

- if GEC-QAT is strictly stronger than vanilla graph QAT on both models, make
  GEC-QAT the main method;
- otherwise make graph-exact QAT the main method and present the path
  constraints as an audit/stability ablation;
- never launch a validation-selected hyperparameter sweep to reverse the
  outcome.

**Step 3: Generate table and mechanism figure**

Generate a booktabs table with exact B/A/Q/G top-1, hardware gap, saturation,
SQNR, and MAC coverage. Generate one data-driven figure comparing the most
saturated CNN convolution stages with ViT attention/MLP projections. Captions
must state the observed conclusion first.

**Step 4: Verify generated artifacts**

Check that every table number links to one source reevaluation directory and
that plotted values equal the CSV source.

### Task 6: Rewrite and Audit the Final AAAI Story

**Files:**
- Modify: `paper/sections/*.tex`
- Modify: `paper/appendix/proofs.tex`
- Modify: `paper/claim_evidence_matrix.csv`
- Modify: `paper/novelty_and_claims.md`
- Modify: `paper/aaai_submission_readiness.md`
- Modify: `paper/main.tex`

**Step 1: Replace pending prose with evidence-backed results**

Use the result-first order: headline recovery, physical-placement cause,
graph-exact method, decision-path audit, RAOQ dynamic-range failure, and
limitations. Do not claim cross-seed robustness, statistical significance, or
universal CNN/ViT ordering.

**Step 2: Run manuscript and source consistency tests**

Run:

```bash
PYTHONPATH=src pytest -q
```

Expected: the complete suite passes.

**Step 3: Compile and inspect the paper**

Run:

```bash
cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
pdfinfo paper/main.pdf
```

Inspect all pages for table overflow, missing references, unreadable plots, and
claim/caption inconsistencies.

**Step 4: Complete the evidence audit**

For each claim-matrix row, verify the artifact path, source commit, full-data
manifests, mapped coverage, and exact manuscript wording. Mark unsupported
claims as failed or limited rather than pending once execution is over.

**Step 5: Commit**

```bash
git add paper results/paper/formal
git commit -m "docs: present focused graph-exact low-bit ADC evidence"
```
