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
        "method_id": "G-QAT",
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
