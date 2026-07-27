# AAAI-27: Graph-Exact Low-Bit ADC QAT

The paper track is intentionally narrow. It studies generic tiled AIMC with a
uniform low-bit ADC and asks whether QAT must reproduce conversion at every
physical partial-sum node. The core mismatch is
`sum_t Q_ADC(p_t) != Q_ADC(sum_t p_t)`: quantizing a completed layer is not the
same computation as quantizing and digitally accumulating tile outputs.

## Main Scope

- CNN and ViT ImageNet models;
- W8A8 operands and one uniform low-bit ADC width per run;
- the generic tiled partial-sum graph;
- 100% eligible-operator and eligible-MAC coverage;
- output-surrogate QAT, vanilla graph QAT, GEC-QAT, and RAOQ-G;
- reference/CUDA parity, conversion telemetry, and full-data evaluation.

The focused formal matrix uses ResNet-18 and DeiT-Small with one predeclared
software seed. Exact single-run values support model-level comparisons only;
they do not establish cross-seed robustness, statistical significance, or a
universal CNN/ViT ordering.

The main paper excludes DIMC faults, LLM perplexity, Jia BPBS, mixed ADC
precision, clean-layer protection, and nonlinear inverse compensation. Those
features remain in the repository as historical studies or simulator cases,
not evidence for the paper's central claim. RAOQ is prior work and a baseline,
not part of the proposed method.

## Evidence State

The manuscript structure and construct checks can be developed with pilot
data. Method-effectiveness claims remain pending until the eight-cell formal
matrix in `configs/paper/vision_formal.json` completes full training, full
ImageNet validation, and deterministic hardware replay. Seven cells are
currently complete; DeiT-Small GEC-QAT remains pending.

Every quantitative sentence must map to `claim_evidence_matrix.csv`.
`experiment_matrix.md` records the research questions, controls, and reporting
contract. Current runs belong under `results/paper`; legacy `results/runs*`
directories are not pooled into formal evidence.

## Build

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

On this host, the fallback sequence is:

```bash
cd paper
TEXMFHOME=/home/wyj24/.texmf /usr/bin/pdflatex -interaction=nonstopmode -halt-on-error main.tex
TEXMFHOME=/home/wyj24/.texmf /usr/bin/bibtex main
TEXMFHOME=/home/wyj24/.texmf /usr/bin/pdflatex -interaction=nonstopmode -halt-on-error main.tex
TEXMFHOME=/home/wyj24/.texmf /usr/bin/pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The AAAI style and bibliography files are vendor artifacts and must not be
modified. The submission source must contain no local paths, identities, or
claims that pilot accuracy reaches the full-precision baseline.
