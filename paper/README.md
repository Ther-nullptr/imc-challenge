# AAAI-27 Draft

This directory is an anonymous manuscript draft spanning multiple declared
execution-graph contracts. It does not claim validity for unmodeled hardware.
The challenge report remains in `report/` as an evidence archive. Small-data
diagnostics may appear only when explicitly labeled as pilots and are excluded
from model-quality claims; quantitative prose must have a scoped row in
`claim_evidence_matrix.csv`.

The narrative source of truth is
`docs/plans/2026-07-22-aaai-paper-reorganization-design.md`, and the executable
CNN/ViT/LLM protocol is `paper/experiment_matrix.md`. CNN and ViT full-data
results are the primary method evidence; LLM experiments are a complementary
token-tail and scale-transfer study. The manuscript can be structurally
organized before it is empirically submission-ready, but those states must
never be conflated.

`paper/aaai_submission_readiness.md` is the concise current-state entry point:
it fixes the contribution hierarchy, argument chain, main/appendix split,
formal evidence gate, negative-result boundary, and next execution order.

## Current Evidence State

The manuscript is organized around execution-graph-conditioned QAT and builds
as a seven-page PDF including references. ResNet-50, DeiT-Small, and Swin-Tiny
V0 runs currently establish only complete routing and conversion-node
telemetry; the two-sample ResNet range calibration is likewise diagnostic.
Neither result is a task-quality claim.

Full 50,000-image FP anchors are available for ResNet-50 and DeiT-Small.
Generic low-bit-ADC QAT remains pilot-only. Local/projected/global range
selection, matched-margin training, and KL/CE/hybrid path-dual controllers all
have cross-architecture negative evidence and are retained as scoped
ablations. They must not be pooled into a positive `EGC-QAT` row. The fixed
main-method definition, coverage-matched RAOQ-G, and equal-forward controls
must be locked together before formal execution.

The RAOQ construct is now protocol-locked to one affine LSQ+ quantizer across
both stages, physical-row hardware-`k` ranges, floor rounding, and contract
hash continuity. Positive log-scale coordinates and zero-decay quantizer
optimizer groups keep the learned W/A steps feasible without being claimed as
a method contribution. A corrected 2,048-image ResNet-50 pilot quantizes all
54 eligible operators, maps 52 after the declared first/last exceptions, and
passes those construct checks but fails task recovery. It is negative screening
evidence; the published 512-row, 40+40-epoch full-ImageNet RAOQ-P row remains
pending.

The remaining submission gate is the complete ImageNet train/evaluation matrix
in `experiment_matrix.md`: three software seeds, at least five direct hardware
reevaluations per checkpoint, direct FP/CQ controls, and the declared CNN+ViT
accuracy gate. `scripts/reevaluate_imagenet_qat_checkpoint.py` and
`scripts/summarize_formal_vision_qat.py` enforce those conditions and keep
generic tiled AIMC separate from the BPBS case study.

## Official Template

- Conference page: `https://aaai.org/conference/aaai/aaai-27/`
- Official author kit redirect: `https://aaai.org/authorkit27/`
- Resolved archive: `https://aaai.org/wp-content/uploads/2026/05/AuthorKit27.zip`
- Download date: `2026-07-22`
- `AuthorKit27.zip` SHA-256: `e28c6ac9bc6eb3b4e2d849547d2cefb5162610ee39d0a12e0dc62d1126b44a7d`
- `aaai2027.sty` SHA-256: `391bce82815bf698b8e382dd3ae7e30c75d7ab46df140cb295b1266016bc8623`
- `aaai2027.bst` SHA-256: `5db7765ba99de5c1e4686f9b3940a0add9c5e702f2164514462bec130ccb6e3c`

The style and bibliography files are extracted verbatim from the official kit. Do not modify them. AAAI-27 permits seven pages of technical content plus references and the reproducibility checklist for the main technical track. The official single-source restriction means the section files are a development convenience and must be flattened before submission.

## Build

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

On the current host, the system TeX Live 2019 installation needs the local
`newtx` package and the compatibility shim already present in `main.tex`:

```bash
cd paper
TEXMFHOME=/home/wyj24/.texmf /usr/bin/pdflatex -interaction=nonstopmode -halt-on-error main.tex
TEXMFHOME=/home/wyj24/.texmf /usr/bin/bibtex main
TEXMFHOME=/home/wyj24/.texmf /usr/bin/pdflatex -interaction=nonstopmode -halt-on-error main.tex
TEXMFHOME=/home/wyj24/.texmf /usr/bin/pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The main paper intentionally omits local filesystem paths, team identity, and unverified near-baseline language. Any pilot table must state its token/sample budget and may support implementation diagnostics only. The JSSC BPBS study is a separate hardware case study; its lower ADC widths are counterfactual and must never be described as measurements from the physical 8-bit prototype.
