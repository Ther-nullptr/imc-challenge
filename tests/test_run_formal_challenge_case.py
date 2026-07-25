# ruff: noqa: E402
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_formal_challenge_case


def test_cli_builds_a_full_data_four_model_compatible_case(tmp_path):
    args = run_formal_challenge_case.build_argparser().parse_args(
        [
            "--method-id",
            "noise_aware_qat",
            "--perturbation-id",
            "combined_aimc",
            "--model-path",
            "/models/swin-tiny",
            "--results-dir",
            str(tmp_path),
            "--formal-full-data",
            "--hardware-evaluation-seeds",
            "101,102,103,104,105",
            "--seed",
            "2",
        ]
    )

    case = run_formal_challenge_case.case_from_args(args)

    assert case.method_id == "noise_aware_qat"
    assert case.perturbation_id == "combined_aimc"
    assert case.software_seed == 2
    assert case.hardware_evaluation_seeds == (101, 102, 103, 104, 105)
    assert case.calibration_batch_size == 32


def test_cli_rejects_missing_full_data_lock(tmp_path):
    args = run_formal_challenge_case.build_argparser().parse_args(
        [
            "--method-id",
            "calibrated_ptq",
            "--perturbation-id",
            "adc_code_noise",
            "--model-path",
            "/models/resnet-50",
            "--results-dir",
            str(tmp_path),
        ]
    )

    with pytest.raises(ValueError, match="formal-full-data"):
        run_formal_challenge_case.case_from_args(args)


def test_cli_selects_one_default_seed_for_deterministic_hardware(tmp_path):
    args = run_formal_challenge_case.build_argparser().parse_args(
        [
            "--method-id",
            "calibrated_ptq",
            "--perturbation-id",
            "ideal_adc",
            "--model-path",
            "/models/resnet-50",
            "--results-dir",
            str(tmp_path),
            "--formal-full-data",
        ]
    )

    case = run_formal_challenge_case.case_from_args(args)

    assert case.hardware_evaluation_seeds == (101,)
