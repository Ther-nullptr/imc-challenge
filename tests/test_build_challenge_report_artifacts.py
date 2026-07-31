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
                "absmax": absmax,
                "kurtosis": kurtosis,
                "zero_fraction": zero,
                "q99_9_abs": q99_9,
                "top_1pct_energy_share": energy,
                "channel_range_cv": channel,
                "token_range_cv": token,
            }
            for layer, absmax, kurtosis, zero, q99_9, energy, channel, token in (
                ("layer.0", 10.0, 3.0, 0.0, 5.0, 0.1, 0.2, ""),
                ("layer.1", 20.0, 5.0, 0.5, 2.0, 0.3, 0.4, 0.1),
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


def _write_sensitivity_run(
    root: Path,
    *,
    model_id: str,
    family: str,
    layer_count: int = 2,
) -> None:
    trace = root / model_id
    trace.mkdir(parents=True)
    model_path = {
        "ResNet-18": "/home/wyj24/models/resnet-18",
        "DeiT-Small": "/home/wyj24/models/deit-small-patch16-224",
    }[model_id]
    (trace / "config.json").write_text(
        json.dumps(
            {
                "model_path_resolved": model_path,
                "data_protocol": "formal_full",
                "dataset_size": 50_000,
                "formal_full_data": True,
                "limit": None,
                "alphas": "0,0.1,0.2",
                "backend": "aimc",
                "adc_bits": None,
                "compensate": False,
                "seed": 0,
                "drift_batches": 1,
                "max_drift_layers": None,
            }
        ),
        encoding="utf-8",
    )
    (trace / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "name": "imagenet-val-full",
                "num_samples": 50_000,
            }
        ),
        encoding="utf-8",
    )
    (trace / "env.json").write_text(
        json.dumps({"git_commit": "abc123", "git_dirty": False}),
        encoding="utf-8",
    )
    (trace / "artifact_manifest.json").write_text("{}", encoding="utf-8")
    top1 = {
        "ResNet-18": (69.6, 63.0, 35.0),
        "DeiT-Small": (77.1, 70.5, 43.0),
    }[model_id]
    _write_csv(
        trace / "metrics.csv",
        [
            {
                "backend": "aimc",
                "alpha": alpha,
                "seed": 0,
                "data_protocol": "formal_full",
                "quantizable_modules": layer_count,
                "wrapped_modules": layer_count,
                "unwrapped_modules": 0,
                "wrapped_module_ratio": 1.0,
                "num_samples": 50_000,
                "loss": 1.0 + alpha,
                "top1": score,
                "top5": score + 15.0,
            }
            for alpha, score in zip((0.0, 0.1, 0.2), top1, strict=True)
        ],
    )
    drift_rows = []
    cumulative = {0.0: 0.0, 0.1: 0.0, 0.2: 0.0}
    for alpha in (0.0, 0.1, 0.2):
        for layer_index in range(layer_count):
            mse = (alpha**2) * (layer_index + 1)
            cumulative[alpha] += mse
            drift_rows.append(
                {
                    "backend": "aimc",
                    "alpha": alpha,
                    "layer": f"layer.{layer_index}",
                    "clean_mean": 0.0,
                    "clean_std": 1.0,
                    "noisy_mean": alpha,
                    "noisy_std": 1.0 - alpha,
                    "mae": alpha * (layer_index + 1),
                    "mse": mse,
                    "cosine": 1.0 - alpha * (layer_index + 1) / 10.0,
                    "cumulative_mse": cumulative[alpha],
                }
            )
    _write_csv(trace / "layer_drift.csv", drift_rows)


def _write_training_run(
    root: Path,
    *,
    model_id: str,
    init: str,
    layer_count: int = 2,
) -> None:
    trace = root / f"{model_id}-{init}"
    trace.mkdir(parents=True)
    model_path = {
        "ResNet-18": "/home/wyj24/models/resnet-18",
        "DeiT-Small": "/home/wyj24/models/deit-small-patch16-224",
    }[model_id]
    teacher = init == "pretrained"
    (trace / "config.json").write_text(
        json.dumps(
            {
                "model_path_resolved": model_path,
                "data_protocol": "formal_full",
                "train_dataset_size": 1_281_167,
                "validation_dataset_size": 50_000,
                "formal_full_data": True,
                "train_limit": None,
                "val_limit": None,
                "mode": "aware",
                "init": init,
                "alpha": 0.1,
                "training_module_mode": "eval" if teacher else "train",
                "epochs": 1,
                "seed": 0,
                "clean_teacher": teacher,
                "quantizable_modules": layer_count,
                "wrapped_modules": layer_count,
                "unwrapped_modules": 0,
                "wrapped_module_ratio": 1.0,
            }
        ),
        encoding="utf-8",
    )
    for filename, name, count in (
        ("train_dataset_manifest.json", "imagenet-train-full", 1_281_167),
        (
            "validation_dataset_manifest.json",
            "imagenet-validation-full",
            50_000,
        ),
    ):
        (trace / filename).write_text(
            json.dumps({"name": name, "num_samples": count}),
            encoding="utf-8",
        )
    (trace / "env.json").write_text(
        json.dumps({"git_commit": "abc123", "git_dirty": False}),
        encoding="utf-8",
    )
    (trace / "artifact_manifest.json").write_text("{}", encoding="utf-8")
    hardware = {
        ("ResNet-18", "pretrained"): 68.0,
        ("ResNet-18", "random"): 0.2,
        ("DeiT-Small", "pretrained"): 74.0,
        ("DeiT-Small", "random"): 0.1,
    }[(model_id, init)]
    clean = hardware + (0.5 if init == "pretrained" else 0.0)
    _write_csv(
        trace / "metrics.csv",
        [
            {
                "evaluation_path": path,
                "backend": backend,
                "mode": "aware",
                "init": init,
                "alpha": alpha,
                "seed": 0,
                "data_protocol": "formal_full",
                "train_samples_per_epoch": 1_281_167,
                "train_samples_seen": 1_281_167,
                "epochs": 1,
                "train_loss": 1.0,
                "clean_teacher": teacher,
                "quantizable_modules": layer_count,
                "wrapped_modules": layer_count,
                "unwrapped_modules": 0,
                "wrapped_module_ratio": 1.0,
                "num_samples": 50_000,
                "loss": 1.0,
                "top1": score,
                "top5": score + 15.0,
            }
            for path, backend, alpha, score in (
                ("clean", "clean", 0.0, clean),
                ("hardware", "aimc", 0.1, hardware),
            )
        ],
    )
    _write_csv(
        trace / "training_curve.csv",
        [
            {
                "epoch": 0,
                "global_step": 0,
                "alpha": 0.1,
                "samples_seen": 128,
                "batch_loss": 2.0,
                "batch_ce_loss": 1.5,
                "batch_consistency_loss": 1.0 if teacher else 0.0,
                "running_train_loss": 2.0,
                "learning_rate": 1e-5,
            },
            {
                "epoch": 0,
                "global_step": 10009,
                "alpha": 0.1,
                "samples_seen": 1_281_167,
                "batch_loss": 1.0,
                "batch_ce_loss": 0.8,
                "batch_consistency_loss": 0.4 if teacher else 0.0,
                "running_train_loss": 1.0,
                "learning_rate": 0.0,
            },
        ],
    )


def _write_all_nonlinearity_runs(sensitivity_root: Path, training_root: Path) -> None:
    for model_id, family in (("ResNet-18", "CNN"), ("DeiT-Small", "ViT")):
        _write_sensitivity_run(
            sensitivity_root,
            model_id=model_id,
            family=family,
        )
        for init in ("pretrained", "random"):
            _write_training_run(training_root, model_id=model_id, init=init)


def test_build_evidence_accepts_only_the_complete_focused_matrix(tmp_path):
    summary = tmp_path / "vision_summary.json"
    distributions = tmp_path / "distributions"
    sensitivity = tmp_path / "sensitivity"
    training = tmp_path / "training"
    _write_accuracy_summary(summary)
    _write_all_distributions(distributions)
    _write_all_nonlinearity_runs(sensitivity, training)

    evidence = report_builder.build_evidence(
        summary,
        distributions,
        sensitivity,
        training,
    )
    tex = report_builder.render_tex(evidence)

    assert len(evidence["accuracy_results"]) == 8
    assert len(evidence["distribution_profiles"]) == 4
    assert len(evidence["cubic_sensitivity"]) == 2
    assert len(evidence["nonlinearity_aware_training"]) == 4
    assert evidence["derived_results"]["graph_gain_over_output_top1"] == {
        "DeiT-Small": pytest.approx(3.72),
        "ResNet-18": pytest.approx(3.006),
    }
    assert evidence["derived_results"]["nat_gain_over_raw_alpha_0_1_top1"] == {
        "DeiT-Small": pytest.approx(3.5),
        "ResNet-18": pytest.approx(5.0),
    }
    assert evidence["derived_results"]["nat_gap_to_full_precision_top1"] == {
        "DeiT-Small": pytest.approx(3.1),
        "ResNet-18": pytest.approx(1.6),
    }
    assert evidence["validation"]["all_full_validation"] is True
    assert evidence["validation"]["all_mapped_mac_coverage"] is True
    assert evidence["distribution_profiles"][0]["weight_kurtosis_median"] == 6.0
    assert evidence["distribution_profiles"][0][
        "activation_kurtosis_median"
    ] == pytest.approx(4.0)
    assert evidence["distribution_profiles"][0][
        "activation_active_fraction_median"
    ] == pytest.approx(0.75)
    assert evidence["distribution_profiles"][0][
        "activation_q99_9_compression_median"
    ] == pytest.approx(0.87)
    assert len(evidence["nonlinearity_aware_training"][0]["training_curve"]) == 2
    assert "\\RNGraphTopOne{69.212}" in tex
    assert "\\RNCubicCoordinates{(0.0,69.600) (0.1,63.000) (0.2,35.000)}" in tex
    assert "\\RNCubicAlphaOneTopFive{78.000}" in tex
    assert "\\RNCubicAlphaOneLoss{1.100}" in tex
    assert "\\RNPretrainedNATHardware{68.000}" in tex
    assert "\\RNPretrainedNATHardwareTopFive{83.000}" in tex
    assert "\\RNPretrainedNATTrainLoss{1.000}" in tex
    assert "\\DistRNActivationCompressionPct{87.0}" in tex
    assert "\\RNNATGapToFP{1.600}" in tex
    assert "__aggregate__" not in tex


def test_build_evidence_rejects_duplicate_accuracy_cell(tmp_path):
    summary = tmp_path / "vision_summary.json"
    distributions = tmp_path / "distributions"
    sensitivity = tmp_path / "sensitivity"
    training = tmp_path / "training"
    _write_accuracy_summary(summary)
    _write_all_distributions(distributions)
    _write_all_nonlinearity_runs(sensitivity, training)
    payload = json.loads(summary.read_text(encoding="utf-8"))
    payload["aggregates"].append(payload["aggregates"][0])
    summary.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate accuracy cell"):
        report_builder.build_evidence(
            summary,
            distributions,
            sensitivity,
            training,
        )


def test_build_evidence_rejects_subset_or_aggregate_telemetry(tmp_path):
    summary = tmp_path / "vision_summary.json"
    distributions = tmp_path / "distributions"
    sensitivity = tmp_path / "sensitivity"
    training = tmp_path / "training"
    _write_accuracy_summary(summary)
    _write_all_distributions(distributions)
    _write_all_nonlinearity_runs(sensitivity, training)
    payload = json.loads(summary.read_text(encoding="utf-8"))
    payload["aggregates"][0]["all_runs_full_validation"] = False
    payload["aggregates"][1]["adc_top_saturated_layers"] = "__aggregate__:0.1"
    summary.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="full validation"):
        report_builder.build_evidence(
            summary,
            distributions,
            sensitivity,
            training,
        )

    payload["aggregates"][0]["all_runs_full_validation"] = True
    summary.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="aggregate ADC pseudo-layer"):
        report_builder.build_evidence(
            summary,
            distributions,
            sensitivity,
            training,
        )


def test_build_evidence_rejects_incomplete_distribution_profile(tmp_path):
    summary = tmp_path / "vision_summary.json"
    distributions = tmp_path / "distributions"
    sensitivity = tmp_path / "sensitivity"
    training = tmp_path / "training"
    _write_accuracy_summary(summary)
    _write_all_distributions(distributions)
    _write_all_nonlinearity_runs(sensitivity, training)
    manifest = distributions / "resnet-18" / "distribution_manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["num_calibration_samples"] = 2048
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="complete training split"):
        report_builder.build_evidence(
            summary,
            distributions,
            sensitivity,
            training,
        )


def test_build_evidence_rejects_subset_sensitivity_run(tmp_path):
    summary = tmp_path / "vision_summary.json"
    distributions = tmp_path / "distributions"
    sensitivity = tmp_path / "sensitivity"
    training = tmp_path / "training"
    _write_accuracy_summary(summary)
    _write_all_distributions(distributions)
    _write_all_nonlinearity_runs(sensitivity, training)
    config_path = sensitivity / "ResNet-18" / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["data_protocol"] = "pilot_or_diagnostic"
    config["formal_full_data"] = False
    config["dataset_size"] = 2048
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="formal full-data sensitivity"):
        report_builder.build_evidence(
            summary,
            distributions,
            sensitivity,
            training,
        )


def test_build_evidence_rejects_incomplete_training_matrix(tmp_path):
    summary = tmp_path / "vision_summary.json"
    distributions = tmp_path / "distributions"
    sensitivity = tmp_path / "sensitivity"
    training = tmp_path / "training"
    _write_accuracy_summary(summary)
    _write_all_distributions(distributions)
    _write_all_nonlinearity_runs(sensitivity, training)
    missing = training / "DeiT-Small-random"
    for path in missing.iterdir():
        path.unlink()
    missing.rmdir()

    with pytest.raises(ValueError, match="missing nonlinearity-aware training"):
        report_builder.build_evidence(
            summary,
            distributions,
            sensitivity,
            training,
        )


def test_build_evidence_rejects_progressive_candidate_as_formal_winner(tmp_path):
    summary = tmp_path / "vision_summary.json"
    distributions = tmp_path / "distributions"
    sensitivity = tmp_path / "sensitivity"
    training = tmp_path / "training"
    _write_accuracy_summary(summary)
    _write_all_distributions(distributions)
    _write_all_nonlinearity_runs(sensitivity, training)
    config_path = training / "ResNet-18-pretrained" / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["mode"] = "progressive"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="training contract"):
        report_builder.build_evidence(
            summary,
            distributions,
            sensitivity,
            training,
        )


def test_build_evidence_rejects_unfair_scratch_module_mode(tmp_path):
    summary = tmp_path / "vision_summary.json"
    distributions = tmp_path / "distributions"
    sensitivity = tmp_path / "sensitivity"
    training = tmp_path / "training"
    _write_accuracy_summary(summary)
    _write_all_distributions(distributions)
    _write_all_nonlinearity_runs(sensitivity, training)
    config_path = training / "ResNet-18-random" / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["training_module_mode"] = "eval"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="training module mode"):
        report_builder.build_evidence(
            summary,
            distributions,
            sensitivity,
            training,
        )


def test_report_body_does_not_expose_person_named_config_labels():
    source = (ROOT / "report/main.tex").read_text(encoding="utf-8")
    body = source.split(r"\begin{thebibliography}", maxsplit=1)[0].lower()

    for forbidden in ("jia_bpbs", "jia-style", "jia bpbs"):
        assert forbidden not in body


def test_report_avoids_evidence_boundary_boilerplate():
    report_sources = (
        (ROOT / "report/main.tex").read_text(encoding="utf-8"),
        (ROOT / "report/report_docx_source.html").read_text(encoding="utf-8"),
    )
    forbidden_phrases = (
        "证据等级",
        "旧协议",
        "不混入统一排名",
        "不作统一排名",
        "初期小数据",
        "最终主表",
        "证据边界与局限",
    )

    for source in report_sources:
        for forbidden in forbidden_phrases:
            assert forbidden not in source
