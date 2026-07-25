# ruff: noqa: E402
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import summarize_formal_challenge_vision


MODELS = {
    "resnet50": "/models/resnet-50",
    "deit_small": "/models/deit-small-patch16-224",
    "resnet18": "/models/resnet-18",
    "swin_tiny": "/models/swin-tiny-patch4-window7-224",
}
PROTOCOLS = (
    ("calibrated_ptq", "ideal_adc"),
    ("calibrated_ptq", "adc_code_noise"),
    ("calibrated_ptq", "cubic_response"),
    ("calibrated_ptq", "ir_drop"),
    ("calibrated_ptq", "programming_variation"),
    ("calibrated_ptq", "combined_aimc"),
    ("noise_aware_qat", "combined_aimc"),
)
DETERMINISTIC_PROFILES = {"ideal_adc", "cubic_response", "ir_drop"}


def _write_distribution(root: Path, model_id: str) -> None:
    trace_dir = root / f"distribution-{model_id}/trace"
    trace_dir.mkdir(parents=True)
    model_path = MODELS[model_id]
    (trace_dir / "env.json").write_text(
        json.dumps({"git_commit": "dist123", "git_dirty": False}),
        encoding="utf-8",
    )
    (trace_dir / "distribution_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "track": "challenge",
                "model_id": Path(model_path).name,
                "data_protocol": "formal_full",
                "source_training_samples": 1_281_167,
                "num_calibration_samples": 1_281_167,
                "weight_layer_count": 1,
                "activation_layer_count": 1,
                "missing_activation_layers": [],
            }
        ),
        encoding="utf-8",
    )
    for name, kind in (
        ("weight_distributions.csv", "weight"),
        ("activation_distributions.csv", "activation_input"),
    ):
        with (trace_dir / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["layer_name", "tensor_kind", "num_values_seen"],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "layer_name": "layer",
                    "tensor_kind": kind,
                    "num_values_seen": 1024,
                }
            )
    (trace_dir / "artifact_manifest.json").write_text(
        json.dumps(
            {
                "artifacts": [
                    {"path": "weight_distributions.csv"},
                    {"path": "activation_distributions.csv"},
                    {"path": "distribution_manifest.json"},
                ]
            }
        ),
        encoding="utf-8",
    )


def _write_case(
    root: Path,
    *,
    model_id: str,
    method_id: str,
    profile: str,
    software_seed: int,
) -> None:
    case_dir = root / f"{model_id}-{method_id}-{profile}-s{software_seed}"
    reeval_dir = case_dir / "reevaluation/trace"
    reeval_dir.mkdir(parents=True)
    effective_method = f"challenge_{method_id}__{profile}"
    hardware_top1 = 75.0 if method_id == "noise_aware_qat" else 74.5
    config = {
        "method_id": effective_method,
        "model_path": MODELS[model_id],
        "seed": software_seed,
        "data_protocol": "formal_full",
        "formal_full_data": True,
        "evaluation_only": True,
        "evaluation_revision": "vision_direct_hardware_seed_protocol_v3",
        "reevaluation_scope": "formal",
        "source_git_commit": "source123",
        "source_git_dirty": False,
        "effective_hardware_config": {
            "aimc_datapath": "generic_tile",
            "input_bits": 8,
            "weight_bits": 8,
            "adc_bits": 6,
            "adc_rounding": "nearest",
            "adc_clip": 4.0,
            "tile_rows": 128,
        },
    }
    (reeval_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (reeval_dir / "env.json").write_text(
        json.dumps({"git_commit": "eval123", "git_dirty": False}),
        encoding="utf-8",
    )
    metrics = {
        "num_samples": 50_000,
        "hardware_top1_mean": hardware_top1,
        "hardware_top1_std": 0.1,
        "hardware_top1_worst": hardware_top1 - 0.2,
        "wrapped_module_ratio": 1.0,
        "wrapped_parameter_ratio": 1.0,
        "wrapped_mac_ratio": 1.0,
    }
    with (reeval_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=metrics)
        writer.writeheader()
        writer.writerow(metrics)
    hardware_seeds = (
        (101,) if profile in DETERMINISTIC_PROFILES else (101, 102, 103, 104, 105)
    )
    hardware_rows = [
        {
            "hardware_seed": seed,
            "num_samples": 50_000,
            "top1": hardware_top1 - 0.05 * index,
        }
        for index, seed in enumerate(hardware_seeds)
    ]
    with (reeval_dir / "hardware_seed_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=hardware_rows[0])
        writer.writeheader()
        writer.writerows(hardware_rows)
    summary = {
        "schema_version": 1,
        "track": "challenge",
        "method_id": method_id,
        "effective_method_id": effective_method,
        "perturbation_id": profile,
        "model_path": MODELS[model_id],
        "software_seed": software_seed,
        "formal_train_samples": (1_281_167 if method_id == "noise_aware_qat" else None),
        "formal_validation_samples": 50_000,
        "hardware_evaluation_seeds": list(hardware_seeds),
        "source": {
            "learned": method_id == "noise_aware_qat",
            "train_samples": (1_281_167 if method_id == "noise_aware_qat" else None),
            "validation_samples": 50_000,
            "mapped_mac_coverage": 1.0,
        },
        "reevaluation": {
            "trace_dir": str(reeval_dir),
            "hardware_seed_count": len(hardware_seeds),
            "validation_samples_per_seed": 50_000,
            "mapped_mac_coverage": 1.0,
            "hardware_top1_mean": hardware_top1,
        },
    }
    (case_dir / "formal_case_summary.json").write_text(
        json.dumps(summary),
        encoding="utf-8",
    )


def test_challenge_summary_requires_all_84_full_data_cases(tmp_path):
    for model_id in MODELS:
        _write_distribution(tmp_path, model_id)
    for model_id in MODELS:
        for method_id, profile in PROTOCOLS:
            for seed in (0, 1, 2):
                _write_case(
                    tmp_path,
                    model_id=model_id,
                    method_id=method_id,
                    profile=profile,
                    software_seed=seed,
                )

    rows = summarize_formal_challenge_vision.collect_cases(tmp_path)
    aggregates = summarize_formal_challenge_vision.aggregate_cases(rows)
    distributions = summarize_formal_challenge_vision.collect_distribution_profiles(
        tmp_path
    )
    gates = summarize_formal_challenge_vision.evaluate_claim_gates(
        aggregates,
        distributions,
    )

    assert len(rows) == 84
    assert len(aggregates) == 28
    assert len(distributions) == 4
    assert gates["formal_distribution_profiles_complete"] is True
    assert gates["formal_matrix_complete"] is True
    assert gates["primary_mitigation_gain_gate"] is True
    assert gates["transfer_mitigation_gain_gate"] is True
    assert gates["challenge_claim_ready"] is True

    incomplete = rows[:-1]
    incomplete_gates = summarize_formal_challenge_vision.evaluate_claim_gates(
        summarize_formal_challenge_vision.aggregate_cases(incomplete),
        distributions,
    )
    assert incomplete_gates["formal_matrix_complete"] is False
    assert incomplete_gates["challenge_claim_ready"] is False


def test_challenge_summary_rejects_subset_qat_training(tmp_path):
    _write_case(
        tmp_path,
        model_id="resnet50",
        method_id="noise_aware_qat",
        profile="combined_aimc",
        software_seed=0,
    )
    summary_path = next(tmp_path.rglob("formal_case_summary.json"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["formal_train_samples"] = 2048
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    rows = summarize_formal_challenge_vision.collect_cases(tmp_path)

    assert rows == []
