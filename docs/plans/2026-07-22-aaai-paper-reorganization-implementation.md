# AAAI Paper Reorganization Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Reorganize the manuscript around execution-graph-conditioned IMC-QAT, align every claim with available evidence, and specify CNN-, ViT-, and LLM-based full-data experiments required for an AAAI submission.

**Architecture:** The execution graph is the sole paper-level abstraction. Hardware-constrained configuration selection and matched hardware-excess risk are algorithmic layers on that abstraction; generic tiled AIMC on a CNN/ViT headline pair is the primary method instance, LLMs are a token-tail transfer study, and Jia-style BPBS is a separate case study. The rewrite keeps current scoped evidence but prevents ideal exact-count, LLM-only, or operator benchmarks from substituting for generic full-data CNN/ViT results.

**Tech Stack:** AAAI 2027 LaTeX template, BibTeX, Markdown design documents, CSV claim-evidence matrix, system TeX Live 2019.

**Workspace note:** This workspace has no `.git` directory. Preserve explicit verification checkpoints but do not run or claim commits.

---

### Task 1: Lock the paper thesis and claim vocabulary

**Files:**
- Create: `docs/plans/2026-07-22-aaai-paper-reorganization-design.md`
- Modify: `paper/README.md`
- Modify: `paper/claim_evidence_matrix.csv`

**Step 1:** Record the one-sentence thesis, innovation hierarchy, supported/pending/forbidden claim ladder, research questions, and experiment gates in the design document.

**Step 2:** Add the design document as the paper's narrative source of truth in `paper/README.md`.

**Step 3:** Split the current broad pending claim into separately auditable claims for graph-conditioned method effectiveness, tail-objective effectiveness, and multi-model near-baseline performance.

**Step 4:** Run `python - <<'PY'` with `csv.DictReader` to verify unique claim IDs, valid statuses, and existing evidence paths for every verified row.

### Task 2: Rewrite title, abstract, and introduction

**Files:**
- Modify: `paper/main.tex`
- Modify: `paper/sections/abstract.tex`
- Modify: `paper/sections/introduction.tex`

**Step 1:** Rename the paper to `Execution-Graph-Conditioned QAT for In-Memory Computing with Low-Bit ADCs`.

**Step 2:** Rewrite the abstract in five moves: deployment problem, modeling gap, method, scoped evidence, limitation. Remove any implication that ideal BPBS evidence validates CVaR.

**Step 3:** Rewrite the introduction as four paragraphs: motivation, layer-output-surrogate failure, graph-conditioned method, and three evidence-linked contributions.

**Step 4:** Search the three files for `tail-robust`, `reaches`, `across models`, and unqualified `hardware-faithful`; inspect every match.

### Task 3: Reframe related work around assumptions

**Files:**
- Modify: `paper/sections/related_work.tex`
- Modify: `paper/references.bib`

**Step 1:** Group prior work into W/A and outlier quantization, ADC/output QAT, analog adaptation, and architecture/simulator contracts.

**Step 2:** Add recent primary references for general gradient sensitivity and loss-aware quantizer calibration so the range score is not presented as an isolated first use of task sensitivity.

**Step 3:** End every related-work paragraph with the exact assumption left unresolved by that group.

**Step 4:** Run BibTeX after the rewrite and verify no undefined citations.

### Task 4: Align problem, method, and analysis

**Files:**
- Modify: `paper/sections/problem.tex`
- Modify: `paper/sections/method.tex`
- Modify: `paper/sections/analysis.tex`
- Modify: `paper/appendix/proofs.tex`

**Step 1:** Keep all execution-graph, generic tiled, BPBS, codebook, noise-lifetime, and coverage definitions in the problem section.

**Step 2:** Present the method only as graph-constrained configuration selection, matched forward construction, hardware-excess risk, and scalable exact execution.

**Step 3:** Add the physical-placement non-equivalence statement `sum Q(p_t) != Q(sum p_t)` and connect it to a required experiment.

**Step 4:** Add the exact language-model identity `PPL_hw/PPL_cq = exp(mean d)` and the empirical-CVaR upper-surrogate relation, including assumptions and a no-performance-guarantee caveat.

**Step 5:** Keep BPBS exact-count and read-noise analysis architecture-specific; never use it to infer generic tiled-AIMC performance.

### Task 5: Reorganize experiments by research question

**Files:**
- Modify: `paper/sections/experiments.tex`
- Create: `paper/experiment_matrix.md`

**Step 1:** Create an executable experiment matrix with stages, explicit CNN/ViT/LLM roles, data, baselines, ablations, metrics, seeds, gates, and expected artifact paths.

**Step 2:** Structure the manuscript experiments as RQ0 construct validity, RQ1 CNN/ViT generic full-data effectiveness, RQ2 mechanism ablation, RQ3 visual/LLM transfer, RQ4 BPBS transfer, and RQ5 cost.

**Step 3:** Keep current simulator/CUDA/BPBS results in their correct RQs and label the generic small-data results as development diagnostics rather than main evidence.

**Step 4:** Add explicit result slots for generic full-data and method ablations without fabricating numbers. State in internal manuscript language that broad empirical claims remain unavailable until those slots are populated.

**Step 5:** Ensure every quantitative statement has one matching claim-matrix row and evidence path.

### Task 6: Rewrite conclusion and manuscript status

**Files:**
- Modify: `paper/sections/conclusion.tex`
- Modify: `paper/README.md`

**Step 1:** Conclude with the graph-conditioned formulation and current scoped validation, not a broad near-baseline claim.

**Step 2:** Separate `structurally organized` from `empirically submission-ready` in the README.

**Step 3:** List the remaining required full-data evidence in one authoritative location and link to `paper/experiment_matrix.md`.

### Task 7: Build and audit the paper

**Files:**
- Verify: `paper/main.pdf`
- Verify: `paper/main.log`
- Verify: all files referenced by `paper/claim_evidence_matrix.csv`

**Step 1:** Format modified source files with the repository formatter where supported.

**Step 2:** Build with:

```bash
cd paper
TEXMFHOME=/home/wyj24/.texmf /usr/bin/pdflatex -interaction=nonstopmode -halt-on-error main.tex
TEXMFHOME=/home/wyj24/.texmf /usr/bin/bibtex main
TEXMFHOME=/home/wyj24/.texmf /usr/bin/pdflatex -interaction=nonstopmode -halt-on-error main.tex
TEXMFHOME=/home/wyj24/.texmf /usr/bin/pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

Expected: all commands exit zero.

**Step 3:** Search `paper/main.log` for undefined citations/references, multiply-defined labels, and overfull boxes.

**Step 4:** Extract PDF text and verify the title, contribution wording, RQ structure, exact-count scope, and low-bit terminology.

**Step 5:** Run the claim-matrix verifier and report structural readiness separately from the outstanding empirical matrix.
