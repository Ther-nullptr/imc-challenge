import csv
import json
from pathlib import Path

import pytest

from imc_challenge.challenge_vision_pipeline import (
    NOISE_PROFILES,
    ChallengeVisionCase,
    build_source_stage,
    effective_method_id,
    validate_source_trace,
)


ROOT = Path(__file__).resolve().parents[1]


def _case(
    tmp_path: Path,
    *,
    method_id: str = "calibrated_ptq",
    perturbation_id: str = "adc_code_noise",
) -> ChallengeVisionCase:
    return ChallengeVisionCase(
        method_id=method_id,
        perturbation_id=perturbation_id,
        model_path=Path("/models/resnet-50"),
        software_seed=7,
        train_root=Path("/data/ImageNet/train"),
        train_label_file=Path("/data/ImageNet/train.txt"),
        val_root=Path("/data/ImageNet/ILSVRC2012_img_val"),
        val_label_file=Path("/data/ImageNet/val.txt"),
        results_dir=tmp_path,
        epochs=1,
        batch_size=64,
        eval_batch_size=128,
        calibration_batch_size=32,
        num_workers=8,
        hardware_evaluation_seeds=(101, 102, 103, 104, 105),
    )


def _argument(command: tuple[str, ...], flag: str) -> str:
    return command[command.index(flag) + 1]


def test_ptq_case_compiles_full_validation_without_claiming_training(tmp_path):
    case = _case(tmp_path)

    stage = build_source_stage(case, root=ROOT)

    assert _argument(stage.command, "--mode") == "ptq_eval"
    assert "--formal-full-data" in stage.command
    assert "--train-limit" not in stage.command
    assert "--val-limit" not in stage.command
    assert _argument(stage.command, "--adc-rounding") == "nearest"
    assert _argument(stage.command, "--adc-clip") == "4.0"
    assert _argument(stage.command, "--calibration-batch-size") == "32"
    assert "--calibrate-adc-gain-shifts" in stage.command
    assert "--epochs" not in stage.command
    assert _argument(stage.command, "--adc-gain-mismatch-std") == "0.01"
    assert _argument(stage.command, "--adc-offset-mismatch-std-lsb") == "0.2"
    assert _argument(stage.command, "--adc-inl-std-lsb") == "0.5"
    assert _argument(stage.command, "--adc-read-noise-std-lsb") == "0.68"


def test_ideal_adc_control_clears_all_additional_nonidealities(tmp_path):
    case = ChallengeVisionCase(
        **{
            **_case(tmp_path).__dict__,
            "perturbation_id": "ideal_adc",
            "hardware_evaluation_seeds": (101,),
        }
    )

    stage = build_source_stage(case, root=ROOT)

    for flag in (
        "--alpha",
        "--ir-drop",
        "--weight-programming-noise-std",
        "--adc-gain-mismatch-std",
        "--adc-offset-mismatch-std-lsb",
        "--adc-inl-std-lsb",
        "--adc-read-noise-std-lsb",
    ):
        assert float(_argument(stage.command, flag)) == 0.0


def test_hardware_seed_contract_tracks_profile_randomness(tmp_path):
    deterministic = ChallengeVisionCase(
        **{
            **_case(tmp_path).__dict__,
            "perturbation_id": "cubic_response",
            "hardware_evaluation_seeds": (101,),
        }
    )

    assert deterministic.seed_invariant_hardware is True
    assert (
        _case(tmp_path, perturbation_id="adc_code_noise").seed_invariant_hardware
        is False
    )
    with pytest.raises(ValueError, match="exactly one"):
        ChallengeVisionCase(
            **{
                **deterministic.__dict__,
                "hardware_evaluation_seeds": (101, 102),
            }
        )
    with pytest.raises(ValueError, match="five hardware seeds"):
        ChallengeVisionCase(
            **{
                **_case(tmp_path).__dict__,
                "hardware_evaluation_seeds": (101,),
            }
        )
    with pytest.raises(ValueError, match="predeclared"):
        ChallengeVisionCase(
            **{
                **deterministic.__dict__,
                "hardware_evaluation_seeds": (999,),
            }
        )


def test_noise_aware_qat_compiles_one_complete_training_epoch(tmp_path):
    case = _case(
        tmp_path,
        method_id="noise_aware_qat",
        perturbation_id="combined_aimc",
    )

    stage = build_source_stage(case, root=ROOT)

    assert _argument(stage.command, "--mode") == "qat_finetune"
    assert _argument(stage.command, "--epochs") == "1"
    assert _argument(stage.command, "--validation-frequency") == "0"
    assert _argument(stage.command, "--training-amp-dtype") == "bfloat16"
    assert _argument(stage.command, "--training-module-mode") == "eval"
    assert _argument(stage.command, "--alpha") == "0.05"
    assert _argument(stage.command, "--ir-drop") == "0.03"
    assert _argument(stage.command, "--weight-programming-noise-std") == "0.02"
    assert _argument(stage.command, "--adc-read-noise-std-lsb") == "0.68"


def _write_source_trace(path: Path, case: ChallengeVisionCase) -> None:
    path.mkdir(parents=True)
    (path / "artifact_manifest.json").write_text(
        json.dumps({"artifacts": [{"path": "model_state.pt"}]}),
        encoding="utf-8",
    )
    (path / "model_state.pt").write_bytes(b"checkpoint")
    profile = NOISE_PROFILES[case.perturbation_id]
    (path / "config.json").write_text(
        json.dumps(
            {
                "method_id": effective_method_id(case),
                "mode": "qat_finetune" if case.learned else "ptq_eval",
                "seed": 7,
                "data_protocol": "formal_full",
                "formal_full_data": True,
                "train_limit": None,
                "val_limit": None,
                "training_module_mode": "eval" if case.learned else "train",
                "calibration_batch_size_effective": 32,
                "calibrate_adc_gain_shifts": True,
                "range_calibration_adc_placement": "physical_partial_sum",
                **profile,
                "effective_hardware_config": {
                    "backend": "aimc",
                    "input_bits": 8,
                    "weight_bits": 8,
                    "weight_quantization_granularity": "channel",
                    "weight_quantizer": "absmax_ste",
                    "linear_input_granularity": "static",
                    "adc_bits": 6,
                    "adc_mode": "fixed",
                    "adc_rounding": "nearest",
                    "adc_clip": 4.0,
                    "adc_step": None,
                    "adc_hardware_k": None,
                    "adc_range_model": "mapped",
                    "adc_placement": "physical_partial_sum",
                    "tile_rows": 128,
                    **profile,
                },
            }
        ),
        encoding="utf-8",
    )
    (path / "env.json").write_text(
        json.dumps({"git_commit": "abc123", "git_dirty": False}),
        encoding="utf-8",
    )
    for name in (
        "input_range_calibration_dataset_manifest.json",
        "range_calibration_dataset_manifest.json",
    ):
        (path / name).write_text(
            json.dumps({"num_samples": 1_281_167}),
            encoding="utf-8",
        )
    if case.learned:
        (path / "train_dataset_manifest.json").write_text(
            json.dumps({"num_samples": 1_281_167}),
            encoding="utf-8",
        )
    (path / "dataset_manifest.json").write_text(
        json.dumps({"num_samples": 50_000}),
        encoding="utf-8",
    )
    (path / "coverage_summary.json").write_text(
        json.dumps({"mapped_mac_ratio": 1.0}),
        encoding="utf-8",
    )
    with (path / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "num_samples", "top1"])
        writer.writeheader()
        writer.writerow({"epoch": -1, "num_samples": 50_000, "top1": 70.0})


def test_source_trace_gate_accepts_full_ptq_and_rejects_subset_calibration(tmp_path):
    case = _case(tmp_path)
    trace = tmp_path / "trace"
    _write_source_trace(trace, case)

    summary = validate_source_trace(
        trace,
        case=case,
        required_mapped_mac_coverage=1.0,
    )

    assert summary["validation_samples"] == 50_000
    assert summary["learned"] is False
    assert summary["train_samples"] is None

    manifest = trace / "range_calibration_dataset_manifest.json"
    manifest.write_text(json.dumps({"num_samples": 2048}), encoding="utf-8")
    with pytest.raises(ValueError, match="1,281,167"):
        validate_source_trace(
            trace,
            case=case,
            required_mapped_mac_coverage=1.0,
        )


def test_learned_source_trace_gate_requires_frozen_module_state(tmp_path):
    case = _case(
        tmp_path,
        method_id="noise_aware_qat",
        perturbation_id="combined_aimc",
    )
    trace = tmp_path / "trace"
    _write_source_trace(trace, case)

    summary = validate_source_trace(
        trace,
        case=case,
        required_mapped_mac_coverage=1.0,
    )

    assert summary["train_samples"] == 1_281_167
    config_path = trace / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["training_module_mode"] = "train"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="freeze BatchNorm"):
        validate_source_trace(
            trace,
            case=case,
            required_mapped_mac_coverage=1.0,
        )
