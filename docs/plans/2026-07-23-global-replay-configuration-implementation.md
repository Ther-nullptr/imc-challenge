# Global Replay Configuration Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add deterministic whole-network accept/reject replay for graph-aware gain proposals initialized from Local-NMSE choices.

**Architecture:** A pure greedy helper owns reversible coordinate decisions and monotonic-loss checks. Model calibration reuses its bounded training batches, derives Local-NMSE baseline and weighted proposals from existing streaming statistics, and evaluates the actual deterministic hardware graph before accepting each proposal.

**Tech Stack:** Python 3.12, PyTorch, pytest, Ruff, existing QAT wrappers and range calibration.

---

### Task 1: Pure Greedy Replay Helper

**Files:**
- Modify: `tests/test_range_calibration.py`
- Modify: `src/imc_challenge/range_calibration.py`

1. Write failing tests for accepted improvement, rejected proposal restoration,
   stable no-op proposals, nonnegative tolerance, and non-finite loss rejection.
2. Run `PYTHONPATH=src pytest -q tests/test_range_calibration.py -k global_replay`
   and confirm RED.
3. Implement `greedy_global_replay` over ordered baseline/proposal mappings,
   an apply callback, and a scalar evaluator. Return final shifts plus one
   history row per layer.
4. Rerun the targeted tests and confirm GREEN.

### Task 2: Model-Level Integration And Audit Rows

**Files:**
- Modify: `tests/test_range_calibration.py`
- Modify: `src/imc_challenge/range_calibration.py`

1. Extend the toy model calibration test with `selection_mode="global_replay"`.
   Assert one final selection per layer, non-increasing accepted losses,
   reversible rejected proposals, evaluation count, and elapsed-time fields.
2. Confirm the test fails before integration.
3. Materialize the bounded calibration iterable once. Derive Local-NMSE
   baseline and weighted proposal scores from the existing statistics. Apply
   the baseline graph, evaluate deterministic hardware CE, and invoke the pure
   helper. Record baseline/proposal/final shifts, before/trial/after losses,
   acceptance, evaluation count, and replay seconds in every candidate row.
4. Run all `tests/test_range_calibration.py` tests.

### Task 3: ImageNet CLI

**Files:**
- Modify: `tests/test_run_imagenet_qat.py`
- Modify: `scripts/run_imagenet_qat.py`

1. Write failing parser and validation tests for
   `--range-selection-mode global_replay` and
   `--range-global-min-improvement`.
2. Add the mode, nonnegative tolerance argument, validation, and call-site
   forwarding.
3. Run the targeted ImageNet tests and both range-calibration test files.

### Task 4: Full Verification And Commit

1. Format all four modified Python files with the repository formatter.
2. Run `PYTHONPATH=src pytest -q`, targeted Ruff checks, and `git diff --check`.
3. Commit as `feat: add global replay range search`.

### Task 5: Cross-Architecture Gate

Run configuration-only ResNet-50 and DeiT-Small pilots from the same locked
clean-Q checkpoints, ADC6 graph, candidate set, and calibration split used for
Local-NMSE and weighted hybrid. Reevaluate all four controls and verify the
recorded calibration loss is monotonic. Promote the mode only if it exceeds
Local-NMSE on both models; otherwise retain it as a negative result and remove
independent configuration search from the headline contribution list.

### Task 6: Separate Proposal And Full-Graph Objectives

1. Add a failing unit test showing that local replay uses `loss_closure` once
   per calibration batch while global evaluations use an independent
   `global_loss_closure`.
2. Add parser and numerical tests for
   `--range-global-objective matched_kl` and its temperature.
3. Cache Clean-Q logits on the bounded training calibration batches, then use
   the same batches and weights for deterministic HW replay.
4. Keep labeled cross-entropy as the backward-compatible ablation.
5. Record the objective and temperature through the existing run config, run
   the focused and full suites, and commit before GPU gates.
