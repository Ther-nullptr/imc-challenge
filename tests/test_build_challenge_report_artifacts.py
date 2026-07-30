# ruff: noqa: E402
import csv
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_challenge_report_artifacts as report_builder


METHODS = (
    "layer_output_qat",
    "vanilla_graph_qat",
    "raoq_g",
    "gec_qat",
)


def _accuracy_row(model: str, family: str, method: str) -> dict:
    base = 69.604 if model == "ResNet-18" else 77.140
    score = {
        ("ResNet-18", "layer_output_qat"): 66.206,
        ("ResNet-18", "vanilla_graph_qat"): 69.212,
        ("ResNet-18", "raoq_g"): 0.100,
        ("ResNet-18", "gec_qat"): 69.004,
        ("DeiT-Small", "layer_output_qat"): 69.912,
        ("DeiT-Small", "vanilla_graph_qat"): 73.632,
        ("DeiT-Small", "raoq_g"): 15.444,
        ("DeiT-Small", "gec_qat"): 74.122,
    }[(model, method)]
    saturation = 0.2638647 if model == "ResNet-18" and method == "raoq_g" else 0.001
    return {
        "model": model,
        "family": family,
        "method_id": method,
        "aimc_datapath": "generic_tile",
        "input_bits": 8,
        "weight_bits": 8,
        "adc_bits": 6,
        "tile_rows": 128,
        "software_seed_count": 1,
        "software_seed_set": "0",
        "selected_run_names": f"runs/{model}/{method}",
        "hardware_evaluation_count": 1,
        "hardware_seed_set": "101",
        "base_full_precision_top1_mean": base,
        "adapted_full_precision_top1_mean": base - 0.1,
        "adapted_clean_quant_top1_mean": base - 0.2,
        "hardware_top1_mean": score,
        "hardware_top1_gap_to_base_fp": base - score,
        "wrapped_module_ratio_min": 1.0,
        "wrapped_parameter_ratio_min": 1.0,
        "wrapped_mac_ratio_min": 1.0,
        "adc_telemetry_complete": True,
        "adc_saturation_ratio": saturation,
        "conversion_weighted_layer_sqnr_db": 21.5,
        "adc_top_saturated_layers": "layer.0:0.01;layer.1:0.005",
        "all_runs_full_validation": True,
        "all_runs_direct_hardware_evaluation": True,
        "all_runs_clean_git_provenance": True,
        "seed_requirement_met": True,
        "canonical_run_selection_ambiguous": False,
    }


def _write_accuracy_summary(path: Path) -> None:
    rows = []
    for model, family in (("ResNet-18", "CNN"), ("DeiT-Small", "ViT")):
        rows.extend(_accuracy_row(model, family, method) for method in METHODS)
    path.write_text(
        json.dumps(
            {
                "aggregates": rows,
                "claim_gates": {
                    "formal_matrix_complete": True,
                    "missing_cells": [],
                    "ambiguous_cells": [],
                },
            }
        ),
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_distribution_profile(root: Path, model_id: str) -> None:
    trace = root / model_id
    trace.mkdir(parents=True)
    layers = ("layer.0", "layer.1")
    (trace / "distribution_manifest.json").write_text(
        json.dumps(
            {
                "track": "challenge",
                "model_id": model_id,
                "data_protocol": "formal_full",
                "source_training_samples": 1_281_167,
                "num_calibration_samples": 1_281_167,
                "weight_layer_count": 2,
                "activation_layer_count": 2,
                "missing_activation_layers": [],
            }
        ),
        encoding="utf-8",
    )
    (trace / "env.json").write_text(
        json.dumps({"git_commit": "abc123", "git_dirty": False}),
        encoding="utf-8",
    )
    (trace / "artifact_manifest.json").write_text("{}", encoding="utf-8")
    _write_csv(
        trace / "weight_distributions.csv",
        [
            {
                "layer_name": layer,
                "tensor_kind": "weight",
                "kurtosis": value,
            }
            for layer, value in zip(layers, (4.0, 8.0), strict=True)
        ],
    )
    _write_csv(
        trace / "activation_distributions.csv",
        [
            {
                "layer_name": layer,
                "tensor_kind": "activation_input",
                "zero_fraction": zero,
                "top_1pct_energy_share": energy,
                "channel_range_cv": channel,
                "token_range_cv": token,
            }
            for layer, zero, energy, channel, token in (
                ("layer.0", 0.0, 0.1, 0.2, ""),
                ("layer.1", 0.5, 0.3, 0.4, 0.1),
            )
        ],
    )


def _write_all_distributions(root: Path) -> None:
    for model_id in (
        "resnet-18",
        "resnet-50",
        "deit-small-patch16-224",
        "swin-tiny-patch4-window7-224",
    ):
        _write_distribution_profile(root, model_id)


def test_build_evidence_accepts_only_the_complete_focused_matrix(tmp_path):
    summary = tmp_path / "vision_summary.json"
    distributions = tmp_path / "distributions"
    _write_accuracy_summary(summary)
    _write_all_distributions(distributions)

    evidence = report_builder.build_evidence(summary, distributions)
    tex = report_builder.render_tex(evidence)

    assert len(evidence["accuracy_results"]) == 8
    assert len(evidence["distribution_profiles"]) == 4
    assert evidence["derived_results"]["graph_gain_over_output_top1"] == {
        "DeiT-Small": pytest.approx(3.72),
        "ResNet-18": pytest.approx(3.006),
    }
    assert evidence["validation"]["all_full_validation"] is True
    assert evidence["validation"]["all_mapped_mac_coverage"] is True
    assert evidence["distribution_profiles"][0]["weight_kurtosis_median"] == 6.0
    assert "\\RNGraphTopOne{69.212}" in tex
    assert "__aggregate__" not in tex


def test_build_evidence_rejects_duplicate_accuracy_cell(tmp_path):
    summary = tmp_path / "vision_summary.json"
    distributions = tmp_path / "distributions"
    _write_accuracy_summary(summary)
    _write_all_distributions(distributions)
    payload = json.loads(summary.read_text(encoding="utf-8"))
    payload["aggregates"].append(payload["aggregates"][0])
    summary.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate accuracy cell"):
        report_builder.build_evidence(summary, distributions)


def test_build_evidence_rejects_subset_or_aggregate_telemetry(tmp_path):
    summary = tmp_path / "vision_summary.json"
    distributions = tmp_path / "distributions"
    _write_accuracy_summary(summary)
    _write_all_distributions(distributions)
    payload = json.loads(summary.read_text(encoding="utf-8"))
    payload["aggregates"][0]["all_runs_full_validation"] = False
    payload["aggregates"][1]["adc_top_saturated_layers"] = "__aggregate__:0.1"
    summary.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="full validation"):
        report_builder.build_evidence(summary, distributions)

    payload["aggregates"][0]["all_runs_full_validation"] = True
    summary.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="aggregate ADC pseudo-layer"):
        report_builder.build_evidence(summary, distributions)


def test_build_evidence_rejects_incomplete_distribution_profile(tmp_path):
    summary = tmp_path / "vision_summary.json"
    distributions = tmp_path / "distributions"
    _write_accuracy_summary(summary)
    _write_all_distributions(distributions)
    manifest = distributions / "resnet-18" / "distribution_manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["num_calibration_samples"] = 2048
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="complete training split"):
        report_builder.build_evidence(summary, distributions)
