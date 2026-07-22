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
--range-global-objective {cross_entropy,matched_kl}
--range-global-temperature FLOAT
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

## Pilot Finding And Objective Revision

The first labeled-CE replay gate used 64 training calibration images. It passed
the configuration-only threshold, but with sharply different margins:

| Model | Local-NMSE HW top-1 | CE global replay HW top-1 | Change |
|---|---:|---:|---:|
| ResNet-50 | 52.246 | 52.783 | +0.537 |
| DeiT-Small | 72.510 | 76.123 | +3.613 |

The replay traces were internally valid: ResNet accepted 4 of 19 evaluated
proposals and reduced calibration CE from 1.87139 to 1.76573; DeiT accepted 6
of 29 and reduced CE from 0.41662 to 0.27634. Every accepted step was
monotonic on the declared calibration objective.

The post-QAT diagnostic exposed a construct-validity problem. Replaying on the
same 64 labeled images reduced calibration CE by 0.07058 for ResNet and 0.06391
for DeiT, but changed held-out top-1 by 0.000 and -0.146 point respectively.
Therefore labeled CE is retained as an ablation, not assumed to be the final
configuration objective.

The revised primary proposal uses matched graph fidelity:

\[
J_{\mathrm{match}}(c)
=T^2 D_{\mathrm{KL}}\!\left(
  \operatorname{softmax}(z_{\mathrm{CQ}}/T)
  \;\|\;
  \operatorname{softmax}(z_{\mathrm{HW}}(c)/T)
\right).
\]

Clean-Q and HW share weights, operand quantization, static input ranges, and
coverage; only the deployed ADC execution graph is enabled in HW. The matched
objective therefore measures the graph error that configuration can actually
change, without fitting a small set of labels twice. By Pinsker's inequality,
the output-distribution total variation is at most
`sqrt(J_match / (2 T^2))`; if the Clean-Q probability margin exceeds twice
that bound, the predicted class is preserved. This is a sufficient condition,
not a claim that KL minimization guarantees full-precision accuracy.

The local CE-gradient score remains only a proposal generator. Full-graph
matched KL makes the discrete accept/reject decision. Formal evidence must
compare matched KL with labeled CE and Local-NMSE under identical calibration
sample and forward budgets. A gain on only one architecture is insufficient
for a general configuration claim.
