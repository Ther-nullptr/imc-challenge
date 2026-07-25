# Challenge Experiment Matrix

## Research Questions

| ID | Question | Primary evidence |
|---|---|---|
| C-RQ1 | Where do CNN and ViT models lose accuracy under matched IMC perturbations? | One-layer perturbation and full-model sweeps |
| C-RQ2 | Which weight and activation distribution statistics explain sensitivity? | Within-model correlations and scoped family interactions |
| C-RQ3 | Which deployable mitigation reduces error without hiding mapped computation? | Matched-coverage mitigation ladder |

## Locked Comparison Rules

1. Change one native noise factor at a time before combined-noise tests.
2. Use the same ImageNet sample manifest, preprocessing, mapped operator set,
   perturbation unit, and seed schedule for every direct model comparison.
3. Calibrate activation ranges on training data only.
4. Report clean accuracy, mapped operator/MAC coverage, conversion telemetry,
   task degradation, and cost together.
5. Treat model and seed as replication units. Layers support within-model
   mechanism analysis but cannot create a universal family claim.

## Models

ResNet-50 and DeiT-Small form the primary pair. Swin-Tiny is the first transfer
model. A second CNN remains blocked until its local checkpoint, preprocessing,
complete ImageNet validation anchor, and eligible-MAC coverage pass the same
audit. The report must preserve this distinction.

## Noise Factors

| Family | Factor | Unit | Required controls |
|---|---|---|---|
| Continuous AIMC | cubic response, IR drop, programming variation | normalized model parameter | zero-factor control |
| ADC/code | precision, fixed range, clipping, rounding | bit or LSB | codebook and range hash |
| ADC transfer | gain, offset, INL, read noise | relative gain or LSB | static/dynamic state lifetime |
| DIMC | bit flip, stuck-at | probability per declared code bit | activation and weight bit width |

## Mitigation Ladder

`M0` fixed global range; `M1` supported training-calibrated layer range or row
partition; `M2` distribution-aware clipping/scale initialization; `M3`
graph-exact mean noise-aware QAT. Protected layers and inverse compensation are
diagnostic upper bounds and use `evidence_scope=diagnostic`.

## Evidence Stages

The pilot matrix is capped at 2,048 validation samples and cannot support
accuracy or architecture-family claims. The formal matrix uses complete
declared training and validation data, at least three software seeds, and at
least five direct hardware-noise states per checkpoint. A family-level
interaction requires at least two audited models in each family.

Every CNN and ViT number in the final comparison tables must come from complete
ImageNet validation. Every learned mitigation or QAT row must also use the
complete declared ImageNet training schedule. Pilot rows may appear only in an
engineering appendix labeled diagnostic; they cannot fill a missing formal
cell, select the reported winner, or be averaged with full-data results.
