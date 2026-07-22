# Formal Experiment Summaries

`vision_fp_baselines.csv` records direct full-data FP evaluations for the
headline CNN and ViT. Each row points to its finalized run directory and records
the source Git revision, sample count, task metrics, and execution-graph
coverage. These rows are comparison anchors, not evidence that low-bit-ADC QAT
matches FP.

Generate formal vision QAT summaries from independently reevaluated checkpoints
with:

```bash
PYTHONPATH=src python scripts/summarize_formal_vision_qat.py
```

The vision summarizer rejects incomplete validation sets, dirty provenance,
duplicate seeds, inconsistent hardware-seed sets, sub-99% eligible-MAC
coverage, and cross-datapath pooling.

## LLM QAT

Generate these files from finalized run artifacts with:

```bash
PYTHONPATH=src python scripts/summarize_formal_llm_qat.py
```

`llm_runs.csv` contains one row per completed full-data run.
`llm_summary.csv` aggregates only identical model and hardware-instance
configurations; `generic_tile` and `jia_bpbs` are grouping keys and therefore
cannot be pooled. A run directory is ignored until `artifact_manifest.json`
exists.

The candidate LLM gate is evaluated against the same merged weights with QAT
wrappers removed (`adapted_full_precision`), not only against the unadapted
base checkpoint. `formal_claim_ready` additionally requires at least three
training seeds. Jia-style ADC4--7 rows remain counterfactual configurations on
the published BPBS dataflow; the fabricated prototype uses an 8-bit ADC.
