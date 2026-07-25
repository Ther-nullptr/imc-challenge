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
   perturbation unit, and profile-specific seed schedule for every direct
   model comparison.
3. Calibrate activation ranges on training data only.
4. Report clean accuracy, mapped operator/MAC coverage, conversion telemetry,
   task degradation, and cost together.
5. Treat model and seed as replication units. Layers support within-model
   mechanism analysis but cannot create a universal family claim.

## Models

ResNet-50 and DeiT-Small form the primary pair. ResNet-18 and Swin-Tiny form
the transfer pair. All four local checkpoints, preprocessing contracts,
complete ImageNet validation anchors, and eligible-MAC coverage must pass the
same audit before their formal rows can support a claim.

## Noise Factors

| Family | Factor | Unit | Required controls |
|---|---|---|---|
| Continuous AIMC | cubic response, IR drop, programming variation | normalized model parameter | zero-factor control |
| ADC/code | precision, fixed range, clipping, rounding | bit or LSB | codebook and range hash |
| ADC transfer | gain, offset, INL, read noise | relative gain or LSB | static/dynamic state lifetime |
| DIMC | bit flip, stuck-at | probability per declared code bit | activation and weight bit width |

The locked formal AIMC protocol is evaluated on every model:

| Protocol | Purpose |
|---|---|
| `ideal_adc` calibrated PTQ | low-bit ADC control without added transfer or continuous error |
| four one-factor calibrated PTQ rows | isolate ADC/code, cubic response, IR drop, and programming variation |
| `combined_aimc` calibrated PTQ | untrained matched baseline for combined noise |
| `combined_aimc` noise-aware QAT | learned mitigation on the same physical graph |

## Mitigation Ladder

`M0` fixed global range; `M1` supported training-calibrated layer range or row
partition; `M2` distribution-aware clipping/scale initialization; `M3`
graph-exact mean noise-aware QAT. Protected layers and inverse compensation are
diagnostic upper bounds and use `evidence_scope=diagnostic`.

## Evidence Stages

The pilot matrix is capped at 2,048 validation samples and cannot support
accuracy or architecture-family claims. The formal matrix uses complete
declared training and validation data and three software seeds. A deterministic
hardware graph receives one complete replay; profiles with sampled ADC or
programming error receive five predeclared hardware-noise replays per
checkpoint. A family-level interaction requires at least two audited models in
each family.

Every CNN and ViT number in the final comparison tables must come from complete
ImageNet validation. Every learned mitigation or QAT row must also use the
complete declared ImageNet training schedule. Pilot rows may appear only in an
engineering appendix labeled diagnostic; they cannot fill a missing formal
cell, select the reported winner, or be averaged with full-data results.

With four models, seven protocols, and three software seeds, the formal matrix
contains 84 source runs. Every replay uses all 50,000 validation images:
`ideal_adc`, cubic response, and IR drop are seed invariant and execute once;
ADC code noise, programming variation, and combined AIMC execute five sampled
states. Calibration-only PTQ rows do not claim a training epoch; learned rows
must cover all 1,281,167 training images.
