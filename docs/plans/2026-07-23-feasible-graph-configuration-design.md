# Feasible Graph Configuration Design

## Problem

The current weighted range selector normalizes projected error, local NMSE, and
saturation independently over each layer's candidate set. This removes units,
but it also makes a physically small saturation change span the full interval
from zero to one. In the locked-range ResNet-50 V1 pilot, the weighted selector
therefore preferred lower-gain candidates and reached 48.44% top-1, while the
local-NMSE selector reached 52.25%. The same local selector reached only 72.51%
on DeiT-Small, versus 75.78% for the graph-aware weighted selector. Neither
criterion transfers across both architectures.

## Alternatives

1. Retune soft weights per model. This is inexpensive but does not transfer and
   would use validation behavior to repair an under-specified objective.
2. Search layer configurations jointly against task loss. This captures layer
   interactions but has a large combinatorial calibration cost and increases
   calibration-set overfitting risk.
3. Apply absolute local feasibility budgets, then rank feasible hardware states
   by downstream projected error. This retains task sensitivity while preventing
   a noisy gradient estimate from selecting a locally destructive state.

We choose alternative 3. The weighted selector remains available as an
ablation; no existing result is relabeled.

## Selection Rule

For layer `l` and supported hardware candidate `h`, calibration records
projected error `p_l(h)`, local normalized MSE `n_l(h)`, and ADC saturation
`r_l(h)`. With predeclared budgets `epsilon_n` and `epsilon_r`, define

```text
feasible_l(h) = [n_l(h) <= epsilon_n] and [r_l(h) <= epsilon_r].
```

If at least one candidate is feasible, select the feasible candidate with the
smallest projected error. Raw and candidate-span projected errors induce the
same within-layer order, so this rule does not require cross-layer scale
tuning. Ties use local MSE, absolute gain shift, and signed gain shift.

If no candidate is feasible, select the candidate minimizing

```text
max(max(n_l(h) / epsilon_n - 1, 0),
    max(r_l(h) / epsilon_r - 1, 0)),
```

then projected error and the normal deterministic ties. This fallback exposes
an infeasible layer instead of silently pretending that its constraint passed.

The V1 screening budgets are fixed before evaluation at
`epsilon_n = 0.01` (at least 20 dB local SQNR) and
`epsilon_r = 0.001` (at most 0.1% conversion saturation). These are method
hyperparameters, not claims about every ADC. V2 must test their sensitivity on
a training-only calibration split before the formal run manifest is locked.

## Interface And Artifacts

`run_imagenet_qat.py` gains:

```text
--range-selection-mode weighted|feasible_projected
--range-local-nmse-budget FLOAT
--range-saturation-budget FLOAT
```

The constrained mode requires positive budgets. Every candidate row records a
boolean `feasible` field and a nonnegative `constraint_violation`; therefore a
run can report how many mapped layers lacked any feasible hardware state.
Weighted mode preserves its existing selection behavior and records every
candidate as feasible with zero violation.

## Verification

Unit tests must first fail for the missing behavior, then verify:

1. a projected-error winner outside the local budget is rejected;
2. projected error ranks candidates within the feasible set;
3. an all-infeasible set chooses the minimum normalized worst violation;
4. CLI parsing and invalid-budget validation are explicit;
5. existing weighted-mode tests remain unchanged.

The V1 experiment compares Local-NMSE, the existing weighted hybrid, and the
feasible projected selector on the same locked clean-Q checkpoints for
ResNet-50 and DeiT-Small. It then applies the same one-ADC-width QAT protocol and
reports Base-FP, Adapted-FP, Clean-Q, HW, all three gaps, local NMSE,
saturation, and 100% eligible-MAC coverage. A selector is not promoted unless
it improves over Local-NMSE on both architectures without changing the data,
candidate set, or deployment graph.
