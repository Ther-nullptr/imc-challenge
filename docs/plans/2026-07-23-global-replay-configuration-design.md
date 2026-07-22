# Global Replay Configuration Design

## Falsified Assumption

Three independent per-layer selection rules have now failed to transfer across
the locked ResNet-50 and DeiT-Small V1 pilots:

| Selector | ResNet-50 PTQ | DeiT-Small PTQ |
|---|---:|---:|
| Local-NMSE | 52.25 | 72.51 |
| Weighted graph score | 48.44 | 75.78 |
| Feasible projected | 23.54 | 73.24 |

All runs use the same clean-Q checkpoint, ADC6 graph, candidate shifts,
training-only calibration split, validation subset, and 100% eligible mapping.
The feasible selector constrains every local choice but can still collapse the
CNN. Therefore the failed assumption is architectural: independently safe or
first-order-optimal layer choices do not compose into a safe whole-network
function when low-bit partial-sum errors change downstream inputs.

The constrained selector remains implemented and reported as a negative
ablation. Its failure is not repaired by tuning thresholds on validation data.

## Alternatives

1. **Architecture-specific soft weights.** This recovers individual pilots but
   is not a transferable method and creates validation-tuning risk.
2. **Differentiable categorical gains.** This can optimize all layers jointly,
   but adds a relaxed deployment mismatch and a substantially larger training
   method before the discrete baseline is understood.
3. **Training-split global replay.** Start from a strong Local-NMSE graph and
   accept graph-aware proposals only when the actual full hardware graph lowers
   calibration loss. This directly tests composition, uses only supported
   discrete states, and does not alter deployment.

We choose alternative 3 as the next falsifiable step.

## Algorithm

Local replay first computes every candidate's projected error, local NMSE, and
saturation exactly as before. For each layer, it derives:

- a baseline candidate minimizing local NMSE;
- a proposal candidate minimizing the predeclared weighted graph score.

All baseline candidates are applied simultaneously. The deterministic hardware
graph is evaluated on the same bounded training calibration batches, producing
`L_current`. Layers are then visited in stable module order. For layer `l`:

1. apply its proposal while retaining every previously accepted decision;
2. replay the complete hardware graph on the same calibration batches;
3. accept only if `L_trial < L_current - delta`;
4. otherwise restore the prior gain exactly.

`delta` is nonnegative and defaults to zero. The final graph can never have a
higher calibration loss than its Local-NMSE initialization, up to deterministic
numeric evaluation. This is a calibration-set monotonicity property, not a
validation or population guarantee.

The first implementation evaluates one graph-aware proposal per layer. It does
not claim to solve the combinatorial optimum. Exhaustive per-layer candidates,
multiple coordinate passes, beam search, and differentiable relaxation remain
future ablations only if this lower-cost rule passes V1.

## State And Reproducibility

Global replay is valid only on the deterministic calibration hardware graph:
read noise, random code faults, and sampled transfer mismatch are disabled.
The target ADC precision, ADC placement, digital reconstruction, static input
ranges, and current per-layer gains remain identical to deployment semantics.
Hardware random streams are reset before every trial. Validation data and
labels are never used.

Every candidate row records:

- Local-NMSE baseline gain;
- graph-aware proposal gain;
- final selected gain;
- loss before the trial;
- trial loss;
- loss after accept/reject;
- whether the proposal was accepted.

Runtime telemetry reports global-replay wall time separately from local replay.

## Interface

Extend the existing selector interface with:

```text
--range-selection-mode global_replay
--range-global-min-improvement FLOAT
```

The existing projected, reconstruction, saturation, cost, and normalization
controls define the proposal score. Local-NMSE initialization is fixed and does
not consume another tunable weight.

## Acceptance Test

Configuration-only V1 pilots must use the same locked clean-Q checkpoints as
the table above. Global replay must exceed Local-NMSE on both ResNet-50 and
DeiT-Small without reducing coverage or changing ADC precision. It must also
record non-increasing training calibration loss after every accepted decision.
If either model fails, independent range configuration is demoted from the
paper's headline contributions; later QAT uses Local-NMSE and focuses the claim
on the execution-graph contract and matched hardware-excess objective.
