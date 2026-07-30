# IMC Competition Report

The active deliverable is the concise competition report under
[`report/`](report/). It answers the three required cubic-nonlinearity tasks on
full ImageNet and then presents low-bit ADCs as one focused extension.

## Active Evidence

- [`configs/challenge/cubic_full.json`](configs/challenge/cubic_full.json):
  ResNet-18 and DeiT-Small sensitivity at `alpha=0,0.1,0.2`, including every
  eligible layer's output drift.
- [`configs/challenge/nonlinearity_aware_full.json`](configs/challenge/nonlinearity_aware_full.json):
  one full-data nonlinearity-aware training pass from pretrained and random
  initialization.
- [`configs/challenge/distribution_formal.json`](configs/challenge/distribution_formal.json):
  full-training-set distributions for two CNNs and two vision transformers.
- [`challenge/report_evidence.json`](challenge/report_evidence.json):
  the audited snapshot consumed by the report.

Active runs write to `results/challenge`. Small-data runs are diagnostics and
cannot fill a report cell.

## Historical Material

`paper/`, `results/paper`, and the broad challenge matrix remain historical
research artifacts. They are not current competition-report evidence. Shared
simulators, CUDA operators, tests, and provenance utilities remain under
[`src/imc_challenge/`](src/imc_challenge/).
