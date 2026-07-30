# Concise Challenge Report Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a concise Chinese competition report whose tables and figures are generated from audited full-ImageNet evidence.

**Architecture:** A deterministic report-artifact builder reads the existing formal vision summary plus four complete distribution profiles, validates their data and mapping contracts, and emits one committed evidence snapshot and one generated TeX fragment. `report/main.tex` becomes the single competition report and consumes that fragment; challenge-facing documentation records the focused single-seed protocol and explicitly retires the unexecuted 84-run plan.

**Tech Stack:** Python standard library, pytest, Ruff, XeLaTeX, TikZ/PGFPlots.

---

### Task 1: Add the audited report-artifact builder

**Files:**
- Create: `scripts/build_challenge_report_artifacts.py`
- Create: `tests/test_build_challenge_report_artifacts.py`

**Step 1: Write failing validation tests**

Cover these cases:

- exactly one row for each of two models and four methods;
- every row uses complete validation, one declared software seed, deterministic
  replay, and 100% mapped operators/MACs;
- all four distribution profiles use all 1,281,167 training images;
- duplicate or incomplete cells fail closed;
- the aggregate ADC pseudo-layer cannot appear in report evidence.

**Step 2: Run tests and verify failure**

Run:

```bash
PYTHONPATH=src pytest -q tests/test_build_challenge_report_artifacts.py
```

Expected: failure because the builder does not exist.

**Step 3: Implement minimal deterministic generation**

The CLI reads:

```text
results/paper/formal/vision_summary.json
results/challenge/runs/**/distribution_manifest.json
```

It writes:

```text
challenge/report_evidence.json
report/challenge_results.tex
```

The JSON stores hardware contract, exact metrics, source trace paths, source
hashes, distribution medians, and validation flags. The TeX fragment defines
plot coordinates and the main accuracy, ADC telemetry, and distribution
tables. Do not embed generation timestamps.

**Step 4: Run focused checks**

```bash
PYTHONPATH=src pytest -q tests/test_build_challenge_report_artifacts.py
ruff check scripts/build_challenge_report_artifacts.py tests/test_build_challenge_report_artifacts.py
ruff format --check scripts/build_challenge_report_artifacts.py tests/test_build_challenge_report_artifacts.py
```

Expected: all pass.

**Step 5: Generate real artifacts and commit**

```bash
PYTHONPATH=src python scripts/summarize_formal_vision_qat.py \
  --runs-dir results/paper/runs --output-dir results/paper/formal
PYTHONPATH=src python scripts/build_challenge_report_artifacts.py
git add scripts/build_challenge_report_artifacts.py \
  tests/test_build_challenge_report_artifacts.py \
  challenge/report_evidence.json report/challenge_results.tex
git commit -m "feat: generate audited challenge report evidence"
```

### Task 2: Replace the obsolete challenge protocol

**Files:**
- Modify: `challenge/README.md`
- Modify: `challenge/experiment_matrix.md`
- Modify: `challenge/claim_evidence_matrix.csv`
- Modify: `README.md`
- Test: `tests/test_track_boundaries.py`

**Step 1: Write failing documentation-boundary tests**

Require the challenge entry point to state:

- focused ResNet-18/DeiT-Small full-data task-quality pair;
- four complete methods and one software seed;
- four-model full-training-set distribution profiles;
- no multi-seed significance claim;
- no AAAI, LLM, protected-layer, mixed-ADC, or inverse-compensation headline.

**Step 2: Run the focused test and verify failure**

```bash
PYTHONPATH=src pytest -q tests/test_track_boundaries.py
```

**Step 3: Rewrite the challenge front door**

Replace the planned 84-run matrix with the completed eight-cell task-quality
matrix. Mark the old unexecuted broad matrix as superseded rather than
completed. Update the claim matrix only for evidence that exists; keep
universal CNN-versus-ViT and silicon-transfer claims explicitly out of scope.

**Step 4: Run focused checks and commit**

```bash
PYTHONPATH=src pytest -q tests/test_track_boundaries.py
git diff --check
git add README.md challenge tests/test_track_boundaries.py
git commit -m "docs: focus challenge protocol on completed evidence"
```

### Task 3: Rewrite the competition report

**Files:**
- Replace: `report/main.tex`
- Consume: `report/challenge_results.tex`

**Step 1: Write the report outline**

Use seven short sections: abstract, modeling, method, setup, results,
CNN/Transformer comparison, conclusion/limitations. Remove all LLM, AAAI,
subset-accuracy, pending-run, protected-layer, and inverse-compensation prose.

**Step 2: Write concise full-paragraph prose**

Include:

- the generic tile equation and fixed-range ADC error decomposition;
- `Q(sum p_t) != sum Q(p_t)` as the graph-placement motivation;
- AIMC continuous versus AIMC code-level versus DIMC bit-level taxonomy;
- graph-exact QAT as the main method;
- GEC-QAT as a mixed-result ablation and RAOQ-G as a scoped transferred baseline;
- exact full-data accuracy and telemetry;
- a scoped explanation of CNN sparsity/heavier weight tails versus Transformer
  token/channel heterogeneity;
- explicit single-seed and measured-silicon limitations.

**Step 3: Compile and inspect**

```bash
cd report
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
pdfinfo main.pdf
pdftotext main.pdf -
```

Expected: a readable 6--8 page PDF with no undefined references, overfull
content, stale AAAI text, or missing generated table.

**Step 4: Commit**

```bash
git add report/main.tex
git commit -m "docs: rewrite concise competition experiment report"
```

### Task 4: Verify the complete submission

**Files:**
- Modify if required: `challenge/report_evidence.json`
- Modify if required: `report/challenge_results.tex`
- Modify if required: `report/main.tex`

**Step 1: Run source verification**

```bash
PYTHONPATH=src pytest -q
ruff check scripts src tests
ruff format --check scripts src tests
git diff --check
```

**Step 2: Rebuild and compare generated artifacts**

Regenerate into a temporary directory and byte-compare both committed outputs.
Check that every reported score, saturation value, mapped coverage, and sample
count matches the evidence JSON.

**Step 3: Inspect every PDF page**

Render all pages to PNG, inspect the montage, and correct clipping, overlap,
tiny labels, awkward page breaks, or excessive whitespace.

**Step 4: Audit requirements**

Verify:

- all three competition tasks are answered;
- low-bit ADCs are named generically, with the evaluated six-bit instance only
  in the setup;
- full-data CNN and ViT results are clearly identified;
- no unsupported baseline-recovery or architecture-family claim remains;
- no GPU job was launched and one card remains unassigned.

**Step 5: Commit final corrections**

```bash
git add report challenge README.md scripts tests
git commit -m "chore: finalize challenge report audit"
```
