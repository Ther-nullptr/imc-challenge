# Formal LLM QAT Summaries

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
