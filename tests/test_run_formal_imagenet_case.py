# ruff: noqa: E402
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_formal_imagenet_case


def test_formal_case_cli_builds_full_data_case_with_hardware_replay_seeds(tmp_path):
    args = run_formal_imagenet_case.build_argparser().parse_args(
        [
            "--method-id",
            "gec_qat",
            "--model-path",
            "/models/resnet-50",
            "--results-dir",
            str(tmp_path),
            "--formal-full-data",
            "--backend",
            "aimc",
            "--aimc-datapath",
            "generic_tile",
            "--adc-mode",
            "fixed",
            "--hardware-evaluation-seeds",
            "101,102,103,104,105",
            "--seed",
            "2",
        ]
    )

    case = run_formal_imagenet_case.case_from_args(args)

    assert case.method_id == "gec_qat"
    assert case.software_seed == 2
    assert case.calibration_batch_size == 32
    assert case.adc_clip == 4.0
    assert case.hardware_evaluation_seeds == (101, 102, 103, 104, 105)
    assert case.train_root == Path("/data/ImageNet/train")
    assert case.val_root == Path("/data/ImageNet/ILSVRC2012_img_val")
    assert args.backend == "aimc"
    assert args.aimc_datapath == "generic_tile"
    assert args.adc_mode == "fixed"
    assert args.adc_rounding == "nearest"
    assert args.adc_range_model == "mapped"


def test_formal_case_cli_rejects_missing_full_data_lock(tmp_path):
    args = run_formal_imagenet_case.build_argparser().parse_args(
        [
            "--method-id",
            "gec_qat",
            "--model-path",
            "/models/resnet-50",
            "--results-dir",
            str(tmp_path),
        ]
    )

    with pytest.raises(ValueError, match="formal-full-data"):
        run_formal_imagenet_case.case_from_args(args)
