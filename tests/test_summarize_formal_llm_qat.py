import csv
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import summarize_formal_llm_qat


def write_run(root: Path, name: str, *, seed: int, datapath: str, complete: bool):
    run_dir = root / name
    run_dir.mkdir()
    config = {
        "model_path": "/home/wyj24/models/TinyLlama_v1.1",
        "seed": seed,
        "data_protocol": "formal_full",
        "formal_full_data": True,
        "evaluation_only": True,
        "evaluation_revision": "direct_no_grad_hardware_v2",
        "source_training_run": f"/runs/source-{name}",
        "max_train_tokens": 0,
        "max_eval_tokens": 0,
        "effective_hardware_config": {
            "aimc_datapath": datapath,
            "input_bits": 8,
            "weight_bits": 8,
            "adc_bits": 6,
            "tile_rows": 63,
            "bpbs_full_scale_rows": 63 if datapath == "jia_bpbs" else None,
        },
    }
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    metrics = {
        "train_tokens": 100,
        "validation_tokens": 50,
        "test_tokens_loaded": 60,
        "hardware_nll": 2.01,
        "hardware_ppl": 7.46,
        "hardware_eval_status": "ok",
        "adapted_clean_quant_nll": 2.005,
        "adapted_clean_quant_ppl": 7.43,
        "adapted_clean_quant_eval_status": "ok",
        "adapted_full_precision_nll": 2.0,
        "adapted_full_precision_ppl": 7.39,
        "adapted_full_precision_eval_status": "ok",
        "base_full_precision_nll": 2.2,
        "base_full_precision_ppl": 9.03,
        "base_full_precision_eval_status": "ok",
        "wrapped_mac_ratio": 1.0,
        "wrapped_module_ratio": 1.0,
        "wrapped_parameter_ratio": 1.0,
    }
    with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=metrics)
        writer.writeheader()
        writer.writerow(metrics)
    if complete:
        (run_dir / "artifact_manifest.json").write_text("{}", encoding="utf-8")


def test_formal_summary_ignores_active_runs_and_never_pools_datapaths(tmp_path):
    write_run(tmp_path, "bpbs-seed0", seed=0, datapath="jia_bpbs", complete=True)
    write_run(tmp_path, "bpbs-seed1", seed=1, datapath="jia_bpbs", complete=True)
    write_run(tmp_path, "generic-seed0", seed=0, datapath="generic_tile", complete=True)
    write_run(tmp_path, "active", seed=2, datapath="jia_bpbs", complete=False)

    rows = summarize_formal_llm_qat.collect_runs(tmp_path)
    aggregates = summarize_formal_llm_qat.aggregate_runs(rows)

    assert len(rows) == 3
    assert {row["aimc_datapath"] for row in rows} == {"jia_bpbs", "generic_tile"}
    bpbs = next(row for row in rows if row["run_name"] == "bpbs-seed0")
    assert bpbs["matched_fp_nll_delta"] == pytest.approx(0.01)
    assert bpbs["matched_fp_ppl_ratio"] == pytest.approx(7.46 / 7.39)
    assert bpbs["base_preservation_ppl_ratio"] == pytest.approx(7.39 / 9.03)
    assert bpbs["near_baseline_candidate"] is True
    assert bpbs["direct_hardware_evaluation"] is True

    assert len(aggregates) == 2
    bpbs_aggregate = next(
        row for row in aggregates if row["aimc_datapath"] == "jia_bpbs"
    )
    assert bpbs_aggregate["seed_count"] == 2
    assert bpbs_aggregate["base_full_precision_ppl_mean"] == pytest.approx(9.03)
    assert bpbs_aggregate["all_runs_pass_candidate_gate"] is True
    assert bpbs_aggregate["formal_claim_ready"] is False


def test_formal_summary_rejects_stale_surrogate_evaluation(tmp_path):
    write_run(tmp_path, "stale", seed=0, datapath="jia_bpbs", complete=True)
    config_path = tmp_path / "stale/config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.pop("evaluation_revision")
    config["evaluation_only"] = False
    config_path.write_text(json.dumps(config), encoding="utf-8")

    row = summarize_formal_llm_qat.collect_runs(tmp_path)[0]

    assert row["direct_hardware_evaluation"] is False
    assert row["near_baseline_candidate"] is False


def test_formal_summary_rejects_matching_hardware_on_destroyed_adapter(tmp_path):
    write_run(tmp_path, "collapsed", seed=0, datapath="jia_bpbs", complete=True)
    metrics_path = tmp_path / "collapsed/metrics.csv"
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        metrics = next(csv.DictReader(handle))
    metrics["hardware_nll"] = 5.01
    metrics["hardware_ppl"] = 150.0
    metrics["adapted_full_precision_nll"] = 5.0
    metrics["adapted_full_precision_ppl"] = 148.5
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=metrics)
        writer.writeheader()
        writer.writerow(metrics)

    row = summarize_formal_llm_qat.collect_runs(tmp_path)[0]

    assert row["matched_fp_nll_delta"] == pytest.approx(0.01)
    assert row["base_preservation_gate"] is False
    assert row["near_baseline_candidate"] is False
