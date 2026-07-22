# Matched-Margin Execution-Graph QAT

## Motivation

Matched-KL replay and QAT reduce average logit-distribution mismatch, but the
10k DeiT pilot shows that a lower KL need not reduce the Clean-Q-to-hardware
Top-1 gap. The training objective therefore needs a term tied directly to
classification flips while preserving the same low-bit ADC execution graph.

The new term changes training only. Deployment still uses one ADC precision,
the configured row tiling, all eligible mapped operators, and no inverse
compensation or clean bypass.

## Objective

For sample `i`, let `y_i` be the label, `z_i^C` the Clean-Q logits, and
`z_i^H` the hardware logits. Define the true-class margins

```text
m_i^C = z_i^C[y_i] - max_{k != y_i} z_i^C[k]
m_i^H = z_i^H[y_i] - max_{k != y_i} z_i^H[k].
```

Only samples that Clean-Q classifies correctly are eligible. Their normalized
matched-margin surrogate is

```text
ell_i^margin = relu(stopgrad(m_i^C) - m_i^H)
               / max(stopgrad(m_i^C), epsilon).
```

The batch loss is the mean over eligible samples. A batch with no eligible
sample returns a differentiable zero. Clean-Q margins are detached, so this
term moves the hardware path toward the matched clean decision without moving
the target to make the loss artificially easy.

## Flip Bound

For a Clean-Q-correct sample, `m_i^C > 0`. If hardware flips that sample, then
`m_i^H <= 0`, and therefore

```text
ell_i^margin >= (m_i^C - 0) / m_i^C = 1.
```

Thus the clean-to-hardware flip indicator obeys

```text
1[m_i^H <= 0] <= ell_i^margin.
```

Averaging gives an empirical upper bound on the conditional flip rate among
Clean-Q-correct samples. Since

```text
Acc(Clean-Q) - Acc(HW)
  <= P(Clean-Q correct and HW wrong),
```

the surrogate controls the harmful direction of the graph-induced accuracy
gap. It does not guarantee a population bound, optimization success, or full
precision accuracy; those still require held-out four-state evaluation.

## Integration

`--matched-margin-weight` adds the surrogate to the existing hardware task,
Clean-Q, FP-preservation, matched-KL, and hardware-excess CVaR terms. It reuses
the paired Clean-Q forward and adds no inference metadata. Multiple hardware
states each receive their own margin term against the same matched Clean-Q
logits.

## Evidence Gate

1. Unit tests must verify that a Clean-Q-to-hardware flip has surrogate at
   least one, Clean-Q errors are ignored, gradients reach hardware logits, and
   the primary hardware configuration is restored.
2. ResNet-50 and DeiT-Small pilots must use the same data split and forward
   budget as their no-margin controls.
3. Promotion requires held-out improvement in HW Top-1 and the graph gap,
   without worsening Adapted-FP or Clean-Q beyond the declared gate.
4. Negative or architecture-specific outcomes remain in the experiment log;
   calibration loss alone is not evidence of effectiveness.

