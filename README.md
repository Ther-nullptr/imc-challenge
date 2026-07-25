# IMC Noise and Low-Bit ADC QAT

This repository now has two evidence-isolated research tracks over one shared
simulator.

## Challenge Track

[`challenge/`](challenge/) studies how CNNs and ViTs respond to continuous
AIMC nonidealities, ADC/code errors, and digital bit faults. It connects
layerwise sensitivity to weight and activation distributions, then evaluates
deployable mitigation under matched perturbation units and mapped coverage.
Pilot experiments write only to `results/challenge`.

## AAAI Track

[`paper/`](paper/) studies one narrow question: low-bit ADC QAT on a generic
tiled AIMC accelerator must train the physical partial-sum conversion graph,
not a completed-layer output surrogate. The main comparison uses one uniform
ADC width per run, near-full mapped coverage, and RAOQ-G as a strong baseline.
Paper experiments write only to `results/paper`.

## Shared Core

[`src/imc_challenge/`](src/imc_challenge/) contains the common quantizers,
simulators, QAT wrappers, CUDA/vectorized paths, telemetry, and provenance
logic. Track-specific configurations, claims, and reports do not change the
meaning of this shared implementation.

## Evidence Boundary

- Small datasets are for routing, debugging, and method rejection only.
- Formal accuracy claims require complete declared training and complete
  ImageNet validation.
- Challenge and paper result roots are never pooled.
- `report/`, flat files under `configs/`, and legacy `results/runs*` are
  historical archives. They remain useful for audit but are not current
  challenge or paper evidence unless explicitly re-run under a locked matrix.

The project split and implementation order are specified in
[`docs/plans/2026-07-25-dual-track-challenge-aaai-design.md`](docs/plans/2026-07-25-dual-track-challenge-aaai-design.md)
and
[`docs/plans/2026-07-25-dual-track-challenge-aaai-implementation.md`](docs/plans/2026-07-25-dual-track-challenge-aaai-implementation.md).
