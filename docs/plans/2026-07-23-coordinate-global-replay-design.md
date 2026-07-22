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

The primary objective is matched Clean-Q-to-hardware KL on the same calibration
examples. Cross-entropy remains an ablation. Calibration examples come only
from the training split, all static states are frozen before validation, and
the hardware graph is deterministic during search.

## Guarantees And Limits

Every accepted update satisfies

```text
J(h^(t+1)) < J(h^t) - epsilon,
```

so the recorded calibration objective is monotone. Because the joint hardware
configuration set is finite, strict descent cannot revisit a configuration and
must terminate after finitely many accepted updates. If termination follows a
complete no-update sweep rather than the sweep cap, the result is an
`epsilon`-coordinate local optimum: changing any one layer to any supported
candidate cannot improve the objective by more than `epsilon`.

This is not a global-optimality or held-out-accuracy guarantee. Coordinate
interactions can trap the search, and calibration KL can overfit. The method is
promoted only if full four-state validation improves over local-NMSE,
single-proposal replay, vanilla graph QAT, and matched-budget RAOQ-G.

## Audit And Cost

Artifacts record the initial/final objective, all candidates and losses for
each coordinate visit, accepted updates, number of evaluations, completed
sweeps, convergence flag, and wall time. One sweep costs

```text
1 + sum_l (|H_l| - 1)
```

full-graph objective evaluations. Experiments must therefore report calibration
cost separately and compare single-proposal replay at both its native cost and
a matched full-forward budget. CUDA accelerates the graph evaluations but does
not change the search semantics.
