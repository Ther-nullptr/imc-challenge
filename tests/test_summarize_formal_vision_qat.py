# ruff: noqa: E402
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import summarize_formal_vision_qat


def _write_run(
    root: Path,
    name: str,
    *,
    software_seed: int,
    datapath: str,
    model_path: str = "/models/resnet-18",
    method_id: str = "gec_qat",
    hardware_top1: float = 75.0,
    complete: bool = True,
) -> None:
    run_dir = root / name
    run_dir.mkdir(parents=True)
    config = {
        "model_path": model_path,
        "method_id": method_id,
        "seed": software_seed,
        "data_protocol": "formal_full",
        "formal_full_data": True,
        "evaluation_only": True,
        "evaluation_revision": "vision_direct_hardware_seed_protocol_v3",
        "source_training_run": f"/runs/source-{name}",
        "source_git_commit": "source123",
        "source_git_dirty": False,
        "effective_hardware_config": {
            "aimc_datapath": datapath,
            "input_bits": 8,
            "weight_bits": 8,
            "adc_bits": 6,
            "tile_rows": 128,
        },
    }
    (run_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (run_dir / "env.json").write_text(
        json.dumps({"git_commit": "eval123", "git_dirty": False}), encoding="utf-8"
    )
    metrics = {
        "num_samples": 50_000,
        "hardware_seed_count": 1,
        "hardware_top1_mean": hardware_top1,
        "hardware_top1_std": 0.0,
        "hardware_top1_worst": hardware_top1,
        "hardware_top5_mean": 92.0,
        "hardware_loss_mean": 1.1,
        "base_full_precision_top1": 75.2,
        "adapted_full_precision_top1": 75.1,
        "adapted_clean_quant_top1": 75.0,
        "wrapped_module_ratio": 1.0,
        "wrapped_parameter_ratio": 1.0,
        "wrapped_mac_ratio": 1.0,
    }
    with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=metrics)
        writer.writeheader()
        writer.writerow(metrics)
    hardware_rows = [
        {
            "hardware_seed": 101,
            "num_samples": 50_000,
            "loss": 1.1,
            "top1": hardware_top1,
            "top5": 92.0,
        }
    ]
    with (run_dir / "hardware_seed_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=hardware_rows[0])
        writer.writeheader()
        writer.writerows(hardware_rows)
    adc_rows = [
        {
            "layer_name": "layer.low",
            "num_values": 100,
            "num_saturated": 10,
            "saturation_ratio": 0.1,
            "sqnr_db": 20.0,
        },
        {
            "layer_name": "layer.high",
            "num_values": 300,
            "num_saturated": 60,
            "saturation_ratio": 0.2,
            "sqnr_db": 10.0,
        },
        {
            "layer_name": "__aggregate__",
            "num_values": 400,
            "num_saturated": 70,
            "saturation_ratio": 0.175,
            "sqnr_db": 99.0,
        },
    ]
    with (run_dir / "adc_layer_metrics_seed_101.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=adc_rows[0])
        writer.writeheader()
        writer.writerows(adc_rows)
    if complete:
        (run_dir / "artifact_manifest.json").write_text("{}", encoding="utf-8")


def test_collect_and_aggregate_never_pool_execution_graphs(tmp_path):
    _write_run(tmp_path, "generic-s0", software_seed=0, datapath="generic_tile")
    _write_run(tmp_path, "generic-s1", software_seed=1, datapath="generic_tile")
    _write_run(tmp_path, "bpbs-s0", software_seed=0, datapath="jia_bpbs")
    _write_run(
        tmp_path,
        "active",
        software_seed=2,
        datapath="generic_tile",
        complete=False,
    )

    rows = summarize_formal_vision_qat.collect_runs(tmp_path)
    aggregates = summarize_formal_vision_qat.aggregate_runs(rows)

    assert len(rows) == 2
    assert len(aggregates) == 2
    generic = next(row for row in aggregates if row["aimc_datapath"] == "generic_tile")
    assert generic["software_seed_count"] == 1
    assert generic["software_seed_set"] == "0"
    assert generic["hardware_evaluation_count"] == 1
    assert generic["near_baseline_candidate"] is True
    assert generic["formal_claim_ready"] is True


def test_collect_reports_exact_count_weighted_adc_telemetry(tmp_path):
    _write_run(tmp_path, "run", software_seed=0, datapath="generic_tile")

    row = summarize_formal_vision_qat.collect_runs(tmp_path)[0]

    assert row["adc_telemetry_complete"] is True
    assert row["adc_total_values"] == 400
    assert row["adc_total_saturated"] == 70
    assert row["adc_saturation_ratio"] == 0.175
    assert row["conversion_weighted_layer_sqnr_db"] == 12.5
    assert row["adc_top_saturated_layers"].startswith("layer.high:0.2")
    assert "__aggregate__" not in row["adc_top_saturated_layers"]


def test_aggregate_selects_latest_rerun_independently_of_score(tmp_path):
    _write_run(
        tmp_path,
        "old/artifacts/reevaluation/20260725-120000-imagenet-qat-reeval-old",
        software_seed=0,
        datapath="generic_tile",
        hardware_top1=76.0,
    )
    _write_run(
        tmp_path,
        "new/artifacts/reevaluation/20260726-120000-imagenet-qat-reeval-new",
        software_seed=0,
        datapath="generic_tile",
        hardware_top1=74.0,
    )

    aggregates = summarize_formal_vision_qat.aggregate_runs(
        summarize_formal_vision_qat.collect_runs(tmp_path)
    )

    assert len(aggregates) == 1
    assert aggregates[0]["hardware_top1_mean"] == 74.0
    assert aggregates[0]["superseded_run_count"] == 1
    assert "20260726-120000" in aggregates[0]["selected_run_names"]


def test_collect_rejects_incomplete_validation_and_stale_evaluation(tmp_path):
    _write_run(tmp_path, "run", software_seed=0, datapath="generic_tile")
    metrics_path = tmp_path / "run/metrics.csv"
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        metrics = next(csv.DictReader(handle))
    metrics["num_samples"] = "2048"
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=metrics)
        writer.writeheader()
        writer.writerow(metrics)
    config_path = tmp_path / "run/config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["evaluation_revision"] = "stale"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    row = summarize_formal_vision_qat.collect_runs(tmp_path)[0]

    assert row["full_validation"] is False
    assert row["direct_hardware_evaluation"] is False
    assert row["near_baseline_candidate"] is False


def test_collect_rejects_dirty_reevaluation_provenance(tmp_path):
    _write_run(tmp_path, "run", software_seed=0, datapath="generic_tile")
    env_path = tmp_path / "run/env.json"
    env = json.loads(env_path.read_text(encoding="utf-8"))
    env["git_dirty"] = True
    env_path.write_text(json.dumps(env), encoding="utf-8")

    row = summarize_formal_vision_qat.collect_runs(tmp_path)[0]

    assert row["clean_git_provenance"] is False
    assert row["near_baseline_candidate"] is False


def test_collect_rejects_an_undeclared_deterministic_hardware_seed(tmp_path):
    _write_run(tmp_path, "run", software_seed=0, datapath="generic_tile")
    hardware_path = tmp_path / "run/hardware_seed_metrics.csv"
    rows = list(csv.DictReader(hardware_path.open(encoding="utf-8", newline="")))
    rows[0]["hardware_seed"] = "999"
    with hardware_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    row = summarize_formal_vision_qat.collect_runs(tmp_path)[0]

    assert row["hardware_seed_set"] == (999,)
    assert row["near_baseline_candidate"] is False


def test_collect_rejects_hardware_score_that_hides_adaptation_drift(tmp_path):
    _write_run(tmp_path, "run", software_seed=0, datapath="generic_tile")
    metrics_path = tmp_path / "run/metrics.csv"
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        metrics = next(csv.DictReader(handle))
    metrics["adapted_full_precision_top1"] = "60.0"
    metrics["adapted_clean_quant_top1"] = "60.0"
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=metrics)
        writer.writeheader()
        writer.writerow(metrics)

    row = summarize_formal_vision_qat.collect_runs(tmp_path)[0]

    assert row["hardware_top1_mean"] >= row["base_full_precision_top1"] - 0.5
    assert row["adaptation_top1_gap"] > 10.0
    assert row["near_baseline_candidate"] is False


def test_collect_runs_recurses_into_formal_case_artifacts(tmp_path):
    nested = tmp_path / "runs/run-key/artifacts/reevaluation"
    _write_run(
        nested,
        "20260725-120000-imagenet-qat-reeval",
        software_seed=0,
        datapath="generic_tile",
        model_path="/models/resnet-18",
    )

    rows = summarize_formal_vision_qat.collect_runs(tmp_path)

    assert len(rows) == 1
    assert rows[0]["model"] == "ResNet-18"
    assert "run-key/artifacts/reevaluation" in rows[0]["run_dir"]


def test_complete_focused_model_pair_is_required_for_paper_claim_gate(tmp_path):
    models = {
        "ResNet-18": "/models/resnet-18",
        "DeiT-Small": "/models/deit-small-patch16-224",
    }
    methods = (
        "layer_output_qat",
        "vanilla_graph_qat",
        "raoq_g",
        "gec_qat",
    )
    for model, model_path in models.items():
        for method in methods:
            score = 75.0 if method == "gec_qat" else 74.5
            _write_run(
                tmp_path,
                f"{model}-{method}-s0",
                software_seed=0,
                datapath="generic_tile",
                model_path=model_path,
                method_id=method,
                hardware_top1=score,
            )

    aggregates = summarize_formal_vision_qat.aggregate_runs(
        summarize_formal_vision_qat.collect_runs(tmp_path)
    )
    gates = summarize_formal_vision_qat.evaluate_claim_gates(aggregates)

    assert gates["required_aggregate_rows"] == 8
    assert gates["observed_required_aggregate_rows"] == 8
    assert gates["formal_matrix_complete"] is True
    assert gates["primary_method_gain_gate"] is True
    assert gates["primary_method_noninferiority_gate"] is True
    assert gates["primary_full_precision_gate"] is True
    assert gates["architecture_pair_complete"] is True
    assert gates["paper_claim_ready"] is True

    incomplete = [
        row
        for row in aggregates
        if not (row["model"] == "DeiT-Small" and row["method_id"] == "layer_output_qat")
    ]
    incomplete_gates = summarize_formal_vision_qat.evaluate_claim_gates(incomplete)
    assert incomplete_gates["formal_matrix_complete"] is False
    assert incomplete_gates["paper_claim_ready"] is False


def test_paper_gate_does_not_require_an_unpromised_strict_baseline_win(tmp_path):
    models = {
        "ResNet-18": "/models/resnet-18",
        "DeiT-Small": "/models/deit-small-patch16-224",
    }
    methods = (
        "layer_output_qat",
        "vanilla_graph_qat",
        "raoq_g",
        "gec_qat",
    )
    scores = {
        "layer_output_qat": 74.8,
        "vanilla_graph_qat": 75.1,
        "raoq_g": 75.2,
        "gec_qat": 75.0,
    }
    for model, model_path in models.items():
        for method in methods:
            _write_run(
                tmp_path,
                f"{model}-{method}-s0",
                software_seed=0,
                datapath="generic_tile",
                model_path=model_path,
                method_id=method,
                hardware_top1=scores[method],
            )

    aggregates = summarize_formal_vision_qat.aggregate_runs(
        summarize_formal_vision_qat.collect_runs(tmp_path)
    )
    gates = summarize_formal_vision_qat.evaluate_claim_gates(aggregates)

    assert gates["primary_method_gain_gate"] is False
    assert gates["primary_method_noninferiority_gate"] is True
    assert gates["primary_full_precision_gate"] is True
    assert gates["paper_claim_ready"] is True
