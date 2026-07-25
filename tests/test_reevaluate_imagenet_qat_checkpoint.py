# ruff: noqa: E402
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import reevaluate_imagenet_qat_checkpoint

from imc_challenge.qat import QATConfig


def _write_source_run(path: Path, *, complete: bool = True) -> None:
    path.mkdir()
    hardware = QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        input_bits=8,
        weight_bits=8,
        adc_bits=6,
        adc_mode="fixed",
        adc_clip=4.0,
        tile_rows=128,
        seed=3,
    )
    config = {
        "model_path": "/models/resnet-50",
        "method_id": "EGC-QAT",
        "seed": 3,
        "mode": "qat_finetune",
        "data_protocol": "formal_full",
        "formal_full_data": True,
        "train_limit": None,
        "val_limit": None,
        "val_root": "/data/ImageNet/ILSVRC2012_img_val",
        "val_label_file": "/data/ImageNet/val.txt",
        "effective_hardware_config": asdict(hardware),
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "env.json").write_text(
        json.dumps({"git_commit": "abc123", "git_dirty": False}), encoding="utf-8"
    )
    rows = [
        {"epoch": 0, "top1": 70.0, "num_samples": 50_000},
        {"epoch": 1, "top1": 71.0, "num_samples": 50_000},
    ]
    with (path / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    torch.save({}, path / "model_state.pt")
    if complete:
        (path / "artifact_manifest.json").write_text("{}", encoding="utf-8")


def test_load_source_run_requires_finalized_full_data_checkpoint(tmp_path):
    source_dir = tmp_path / "source"
    _write_source_run(source_dir, complete=False)

    with pytest.raises(ValueError, match="finalized"):
        reevaluate_imagenet_qat_checkpoint.load_source_run(source_dir)

    (source_dir / "artifact_manifest.json").write_text("{}", encoding="utf-8")
    source = reevaluate_imagenet_qat_checkpoint.load_source_run(source_dir)

    assert source.metrics["epoch"] == "1"
    assert source.checkpoint_path == source_dir / "model_state.pt"
    assert source.git_commit == "abc123"


def test_load_source_run_rejects_subset_protocol(tmp_path):
    source_dir = tmp_path / "source"
    _write_source_run(source_dir)
    config_path = source_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["val_limit"] = 2048
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="complete train and validation"):
        reevaluate_imagenet_qat_checkpoint.load_source_run(source_dir)


def test_load_source_run_allows_subset_only_with_explicit_pilot_mode(tmp_path):
    source_dir = tmp_path / "source"
    _write_source_run(source_dir)
    config_path = source_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update(
        {
            "data_protocol": "pilot_or_diagnostic",
            "formal_full_data": False,
            "train_limit": 2048,
            "val_limit": 2048,
        }
    )
    config_path.write_text(json.dumps(config), encoding="utf-8")

    source = reevaluate_imagenet_qat_checkpoint.load_source_run(
        source_dir, require_formal=False
    )

    assert source.config["data_protocol"] == "pilot_or_diagnostic"
    assert source.config["val_limit"] == 2048


def test_load_source_run_rejects_dirty_training_provenance(tmp_path):
    source_dir = tmp_path / "source"
    _write_source_run(source_dir)
    env_path = source_dir / "env.json"
    env = json.loads(env_path.read_text(encoding="utf-8"))
    env["git_dirty"] = True
    env_path.write_text(json.dumps(env), encoding="utf-8")

    with pytest.raises(ValueError, match="clean Git commit"):
        reevaluate_imagenet_qat_checkpoint.load_source_run(source_dir)


def test_load_source_run_allows_dirty_provenance_only_for_explicit_pilot(tmp_path):
    source_dir = tmp_path / "source"
    _write_source_run(source_dir)
    config_path = source_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update(
        {
            "data_protocol": "pilot_or_diagnostic",
            "formal_full_data": False,
            "train_limit": 2048,
            "val_limit": 2048,
        }
    )
    config_path.write_text(json.dumps(config), encoding="utf-8")
    env_path = source_dir / "env.json"
    env = json.loads(env_path.read_text(encoding="utf-8"))
    env["git_dirty"] = True
    env_path.write_text(json.dumps(env), encoding="utf-8")

    source = reevaluate_imagenet_qat_checkpoint.load_source_run(
        source_dir,
        require_formal=False,
        allow_dirty_pilot=True,
    )

    assert source.git_dirty is True


def test_reconstruct_qat_config_preserves_generic_execution_graph(tmp_path):
    source_dir = tmp_path / "source"
    _write_source_run(source_dir)
    source = reevaluate_imagenet_qat_checkpoint.load_source_run(source_dir)

    config = reevaluate_imagenet_qat_checkpoint.reconstruct_qat_config(source.config)

    assert config.backend == "aimc"
    assert config.aimc_datapath == "generic_tile"
    assert config.adc_bits == 6
    assert config.adc_clip == 4.0
    assert config.tile_rows == 128


def test_reevaluation_replaces_training_surrogate_with_physical_adc_graph(tmp_path):
    source_dir = tmp_path / "source"
    _write_source_run(source_dir)
    config_path = source_dir / "config.json"
    source_config = json.loads(config_path.read_text(encoding="utf-8"))
    source_config["effective_hardware_config"]["adc_placement"] = "layer_output"
    config_path.write_text(json.dumps(source_config), encoding="utf-8")
    source = reevaluate_imagenet_qat_checkpoint.load_source_run(source_dir)

    deployment = reevaluate_imagenet_qat_checkpoint.deployment_qat_config(
        source.config,
        adc_placement="physical_partial_sum",
    )

    assert source.config["effective_hardware_config"]["adc_placement"] == "layer_output"
    assert deployment.adc_placement == "physical_partial_sum"


def test_reevaluation_parser_defaults_to_physical_partial_sum_adc():
    args = reevaluate_imagenet_qat_checkpoint.build_argparser().parse_args(
        ["/tmp/source"]
    )

    assert args.deployment_adc_placement == "physical_partial_sum"


def test_summarize_hardware_rows_reports_mean_std_and_worst_seed():
    rows = [
        {"hardware_seed": 11, "loss": 1.2, "top1": 74.0, "top5": 91.0},
        {"hardware_seed": 17, "loss": 1.0, "top1": 76.0, "top5": 92.0},
        {"hardware_seed": 23, "loss": 1.1, "top1": 75.0, "top5": 93.0},
    ]

    summary = reevaluate_imagenet_qat_checkpoint.summarize_hardware_rows(rows)

    assert summary["hardware_seed_count"] == 3
    assert summary["hardware_top1_mean"] == pytest.approx(75.0)
    assert summary["hardware_top1_std"] == pytest.approx(1.0)
    assert summary["hardware_top1_worst"] == pytest.approx(74.0)
    assert summary["hardware_loss_worst"] == pytest.approx(1.2)


def test_control_gap_decomposition_telescopes_loss_and_top1():
    gaps = reevaluate_imagenet_qat_checkpoint.control_gap_decomposition(
        base_full_precision={"loss": 1.0, "top1": 80.0},
        adapted_full_precision={"loss": 1.1, "top1": 79.0},
        adapted_clean_quant={"loss": 1.3, "top1": 77.0},
        hardware_summary={"hardware_loss_mean": 1.6, "hardware_top1_mean": 74.0},
    )

    assert gaps["adaptation_loss_delta"] == pytest.approx(0.1)
    assert gaps["operand_quant_loss_delta"] == pytest.approx(0.2)
    assert gaps["graph_hardware_loss_delta"] == pytest.approx(0.3)
    assert gaps["total_loss_delta_vs_base_fp"] == pytest.approx(0.6)
    assert gaps["loss_decomposition_residual"] == pytest.approx(0.0)
    assert gaps["adaptation_top1_gap"] == pytest.approx(1.0)
    assert gaps["operand_quant_top1_gap"] == pytest.approx(2.0)
    assert gaps["graph_hardware_top1_gap"] == pytest.approx(3.0)
    assert gaps["total_top1_gap_to_base_fp"] == pytest.approx(6.0)
    assert gaps["top1_decomposition_residual"] == pytest.approx(0.0)
