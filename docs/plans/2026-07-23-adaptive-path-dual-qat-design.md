# Adaptive Three-Path Dual QAT

## Motivation

The exact four-state decomposition exposes three different failure modes:
adaptation drift, operand-quantization drift, and execution-graph drift. Fixed
penalty sweeps found different apparent optima for ResNet-50 and DeiT-Small,
which is not a defensible locked cross-architecture method. The proposed
controller treats the three paired discrepancies as constraints and adapts
their Lagrange multipliers online.

RAOQ remains the direct algorithmic baseline for A-shift, W-reshape, BitAug,
and staged ADC QAT. The dual controller is an EGC-QAT component because every
constraint is evaluated between adjacent paths of the declared deployment
graph. It does not change ADC precision, tile mapping, layer coverage, or the
inference function.

## Exact Loss-Excess Constraints

Let `ell_B`, `ell_F`, `ell_Q`, and `ell_H(h)` be label cross-entropy on the
Base-FP, Adapted-FP, Clean-Q, and sampled hardware paths for the same batch.
The default signed constraints are

```text
c_FP    = ell_F - stopgrad(ell_B)
c_Clean = ell_Q - stopgrad(ell_F)
c_Graph = mean_h [ell_H(h) - stopgrad(ell_Q)].
```

The detach operations change gradients but not values. Therefore the three
measurements telescope exactly on every batch:

```text
c_FP + c_Clean + c_Graph = mean_h ell_H(h) - ell_B.
```

This identity aligns the controller with the reported four-state loss
decomposition and permits beneficial upstream adaptation to have a negative
increment. It avoids penalizing every predictive-distribution change merely
because it differs from the frozen teacher.

The paired model forwards use eval-mode module semantics while retaining
autograd, and every module's original training flag is restored afterward.
This covers explicit dropout as well as functional dropout keyed directly on a
parent module's `training` flag, and it prevents batch-normalization updates.
Otherwise an eval teacher versus a train-mode adapted path can create a false
path discrepancy even when parameters are identical. Hardware, Clean-Q, and
Adapted-FP therefore compare deterministic software states; declared hardware
randomness remains controlled by the execution-graph seed protocol.

The primal problem is

```text
min_theta E[L_task(HW)]
subject to E[c_j] <= epsilon_j,  j in {FP, Clean, Graph}.
```

Its stochastic Lagrangian is

```text
L(theta, lambda) = L_task(HW)
                 + sum_j lambda_j (c_j - epsilon_j),
lambda_j >= 0.
```

The constant `-lambda_j epsilon_j` is omitted from the model loss because it
has no gradient with respect to model parameters. After each primal update, the
controller performs projected dual ascent:

```text
lambda_j <- clip(lambda_j + eta * (stopgrad(c_j) - epsilon_j), 0, lambda_max).
```

This replaces architecture-specific fixed path weights. Hardware-excess CVaR
may remain as an orthogonal tail term; fixed FP/Clean/matched penalties are
mutually exclusive with the controller so that a reported multiplier has an
unambiguous meaning.

## Loss And Error Bound

If the three expected constraints satisfy their budgets, the telescoping
identity gives

```text
E[ell_H] <= E[ell_B] + epsilon_FP + epsilon_Clean + epsilon_Graph.
```

For multiclass top-1 prediction, every error has true-class probability at
most `1/2`, so its cross-entropy is at least `log(2)`. Consequently

```text
P(H is wrong) <= E[ell_H] / log(2)
              <= (E[ell_B] + sum_j epsilon_j) / log(2).
```

The bound is usually loose, but it makes the relationship between the
controlled quantity and task error explicit. It does not imply that a lower
finite-sample CE always improves top-1 accuracy; held-out four-state
evaluation remains mandatory. Averaging hardware states controls their mean,
not the worst state, so tail claims require CVaR or a maximum-state constraint.

## KL Ablation

For temperature `T`, an optional ablation replaces the signed CE increments
with adjacent predictive KL terms:

```text
c_FP    = T^2 KL(p_B || p_F)
c_Clean = T^2 KL(stopgrad(p_F) || p_Q)
c_Graph = mean_h T^2 KL(stopgrad(p_Q) || p_H(h)).
```

Pinsker's inequality gives

```text
||p - q||_1 <= sqrt(2 KL(p || q)).
```

Applying it to the three adjacent paths and using the triangle inequality gives

```text
||p_B - p_H||_1
  <= sqrt(2 c_FP) + sqrt(2 c_Clean) + sqrt(2 c_Graph)
```

for one deterministic hardware state and `T=1`. If the Base-FP top-1
probability margin is `gamma`, its class is preserved whenever the right-hand
side is below `gamma / 2`, since every class probability then moves by less
than half the margin. This is a sufficient per-example condition, not a claim
that batch-average KL guarantees accuracy. Multiple hardware states require
the condition per state or an explicitly stated worst-state bound.

Unlike loss excess, these KL terms do not telescope to task degradation and
can penalize a beneficial Adapted-FP change. They are retained under
`--path-constraint-metric kl` for controlled comparison, not used as the
default method.

## Hybrid Constraint

The cross-architecture pilots motivate a third, explicitly mixed controller:

```text
c_FP    = ell_F - stopgrad(ell_B)
c_Clean = T^2 KL(stopgrad(p_F) || p_Q)
c_Graph = mean_h T^2 KL(stopgrad(p_Q) || p_H(h)).
```

The signed FP term permits an adapted model to improve task NLL relative to the
frozen Base-FP teacher. The two downstream KL terms instead constrain
prediction drift introduced by operand quantization and graph execution. This
preserves the exact CE telescope as a separately reported diagnostic, but the
mixed constraints themselves do not telescope and must not be described as an
exact loss decomposition. The option is exposed as
`--path-constraint-metric hybrid` and requires direct comparison with both
single-metric controllers.

## Optimization Scope

Under the usual convexity, bounded-domain, and bounded stochastic-gradient
assumptions, projected primal-dual updates with diminishing step sizes give
the standard ergodic objective/constraint-violation convergence rate. Neural
network QAT violates the convexity premise, so the implementation claims only
a principled adaptive controller and auditable constraint trajectories. It
does not claim global convergence or full-precision accuracy without held-out
four-state evidence.

## State And Audit

The three dual weights live only during training. Every epoch records initial
targets, mean measured constraints, final projected weights, update count, and
the source checkpoint provenance. The deployed checkpoint contains only model
parameters, quantizer state, and the fixed execution-graph configuration. No
dual variable, teacher, clean path, mixed ADC precision, clean bypass, or
inverse compensation is used at inference.

## Evidence Gate

1. Unit tests verify exact CE telescoping, the KL ablation, Lagrangian
   composition, detached dual updates, nonnegative bounded projection, finite
   gradients, and primary-config restoration.
2. ResNet-50 and DeiT-Small use one shared target/update rule and matched
   differentiated-forward budget; architecture-specific dual hyperparameters
   are forbidden after lock.
3. Promotion requires improvement in held-out four-state gaps over fixed-weight
   EGC, vanilla graph QAT, and matched-budget RAOQ-G.
4. DeiT-Tiny/Swin-Tiny and an additional CNN test transfer before full-data
   execution. Small-set success remains a pilot, and any cross-architecture
   failure remains in the evidence table.
