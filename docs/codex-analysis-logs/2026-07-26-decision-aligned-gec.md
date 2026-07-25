# Decision-Aligned GEC-QAT Audit

## Trigger

The 65,536-image CE-constrained DeiT diagnostic reduced held-out
cross-entropy relative to Base-FP while losing 5.44 top-1 points. The exact CE
telescope is valid, but it does not establish classification-accuracy
recovery.

## Method Correction

The formal GEC-QAT constraint now uses an adjacent harmful-transition
surrogate. For a source-correct sample, let

```text
tau = max(stopgrad(source true-class margin), 1)
phi = relu(tau - destination true-class margin) / tau.
```

If the destination is wrong, `phi >= 1`. A first-error decomposition over
Base-FP, Adapted-FP, Clean-Q, and HW gives

```text
Err(HW) <= Err(Base-FP) + C_BA + C_AQ + C_QG.
```

The source path is detached and the unit margin floor bounds the destination
margin derivative by one.

## Negative Diagnostic

The initial numerical implementation used a `1e-6` floor. On 65,536 training
and 10,000 validation images:

- DeiT-Small: 57.70% HW top-1; mean constraints
  `103.08 / 2328.09 / 1958.65`; all duals saturated at 4.
- ResNet-50: 63.91% HW top-1; mean constraints
  `39.91 / 117.58 / 572.21`; two duals saturated at 4.

The apparent non-finite state entries were audited and are inactive RAOQ
placeholder buffers also present in vanilla checkpoints. Active parameters
were finite. The valid failure mechanism is near-zero margin normalization,
constraint amplification, and dual saturation.

## Bounded DeiT Diagnostic

The unit-floor version completed stably on the same 65,536/10,000 protocol:

- training evaluation HW top-1: 72.20%;
- direct batch-128 reevaluation HW top-1: 72.36%;
- Base-FP / Adapted-FP / Clean-Q: 77.52 / 77.77 / 75.99%;
- mean constraints: `0.0691 / 0.2487 / 0.4558`;
- final duals: `0.2547 / 0.2670 / 0.2811`.

The matched vanilla diagnostic is 77.52 / 77.44 / 75.43 / 72.39%. The bounded
constraint therefore preserves upstream adapted and clean paths, is within
0.03 top-1 point at HW, and does not establish a strict method gain. Full-data
claims remain pending all formal rows.

## Bounded ResNet-50 Diagnostic

The same unit-floor configuration, without architecture-specific tuning,
completed stably on the 65,536/10,000 protocol:

- training and direct reevaluation HW top-1: 73.06%;
- Base-FP / Adapted-FP / Clean-Q: 80.36 / 78.03 / 76.80%;
- mean constraints: `0.1484 / 0.1681 / 0.5060`;
- final duals: `0.2576 / 0.2586 / 0.2759`.

The matched vanilla training diagnostic is 72.87% HW top-1 and the earlier
CE-GEC diagnostic is 72.99%. The decision-aligned version is respectively
0.19 and 0.07 point higher, but this single diagnostic seed is not evidence
of a strict method gain.

## Method Lock

The cross-architecture diagnostics support only a stability and
non-inferiority decision. The formal GEC-QAT configuration is therefore
locked to `decision_flip` with a unit margin floor, zero constraint targets,
initial dual weight 0.25, dual learning rate `1e-4`, and maximum dual weight
4. No model-specific target, protected layer, mixed precision, or diagnostic
retuning is permitted. Accuracy and sensitivity claims remain pending the
predeclared full-data matrices.
