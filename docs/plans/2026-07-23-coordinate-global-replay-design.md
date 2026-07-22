# Candidate-Complete Global Coordinate Replay

## Problem

The first global replay implementation starts from local-NMSE gains and tests
only one local downstream-weighted proposal per layer. It is globally audited,
but it is not candidate complete: a hardware-supported gain rejected by both
local proxies is never evaluated in the deployed execution graph. The pilot
results show that local rankings are not reliably compositional across CNNs and
ViTs, so one proposal per layer is too restrictive to support the configuration
claim.

RAOQ remains the algorithmic baseline for static codebooks, A-shift,
W-reshape, BitAug, and staged QAT. This search is an EGC configuration method:
it changes only which member of the declared finite hardware set is selected,
not the operand precision, ADC precision, mapped-layer coverage, or deployed
forward.

## Search

Let the hardware expose a finite candidate set `H_l` for each mapped layer and
let `J(h_1, ..., h_L)` be a deterministic full-graph calibration objective. We
initialize every coordinate either with its local-NMSE choice for PTQ or with
the loaded checkpoint configuration for post-QAT refinement. A checkpoint
anchor must be a member of the declared candidate set; replay fails closed
rather than silently projecting it to a smaller set. During a coordinate visit,
all candidates in `H_l` are evaluated while every other layer remains at its
currently accepted setting. The best candidate is accepted only when it reduces
`J` by more than `epsilon`. Sweeps repeat up to a declared budget; a full sweep
with no accepted update marks convergence.

The primary objective is matched Clean-Q-to-hardware KL. Cross-entropy remains
an ablation. Calibration examples come only from the training split and are
deterministically divided into disjoint search and guard batches. Candidates
are ranked only on search batches. The guard split does not choose among
candidates: it supplies one acceptance query for the search-selected candidate,
which must improve both empirical objectives. All static states are frozen
before validation, and the hardware graph is deterministic during search.

## Guarantees And Limits

Every accepted update satisfies

```text
J_search(h^(t+1)) < J_search(h^t) - epsilon,
J_guard(h^(t+1))  < J_guard(h^t)  - epsilon.
```

Thus both recorded calibration objectives are monotone. Because the joint
hardware configuration set is finite, strict descent cannot revisit a
configuration and must terminate after finitely many accepted updates. Without
a guard split, a complete no-update sweep gives an `epsilon`-coordinate local
optimum of the search objective. With a guard split, termination means no
search-selected one-coordinate update passes the independent acceptance gate;
it is deliberately a stricter condition, not ordinary coordinate optimality.

This is not a global-optimality or held-out-accuracy guarantee. Coordinate
interactions can trap the search, and sequential acceptance repeatedly queries
the same guard split, so guard overfitting remains possible. The method is
promoted only if separate four-state validation improves over local-NMSE,
single-proposal replay, vanilla graph QAT, and matched-budget RAOQ-G.

## Audit And Cost

Artifacts record both initial/final objectives, all search candidate losses,
guard queries, accepted updates, separate evaluation counts, completed sweeps,
convergence flag, and wall time. Without a guard split, one sweep costs

```text
1 + sum_l (|H_l| - 1)
```

full-graph objective evaluations. Experiments must therefore report calibration
cost separately and compare single-proposal replay at both its native cost and
a matched full-forward budget. A guard split adds one guard query only when the
search-selected candidate clears the search threshold; it does not evaluate all
candidates on guard. CUDA accelerates the graph evaluations but does not change
the search semantics.
