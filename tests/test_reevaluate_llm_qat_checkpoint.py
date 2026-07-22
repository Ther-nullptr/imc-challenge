import csv
from dataclasses import asdict
import json
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import reevaluate_llm_qat_checkpoint

from imc_challenge.qat import QATConfig, QATWrapper, wrap_qat_model


def _write_source_run(path: Path, *, complete: bool = True) -> None:
    path.mkdir()
    hardware = QATConfig(
        backend="aimc",
        aimc_datapath="jia_bpbs",
        input_bits=8,
        weight_bits=8,
        adc_bits=6,
        adc_mode="fixed",
        adc_clip=None,
        tile_rows=63,
        bpbs_full_scale_rows=63,
        raoq_a_shift_patterns=(r"mlp\.down_proj$",),
        seed=3,
    )
    config = {
        "model_path": "/models/tiny",
        "seed": 3,
        "data_protocol": "formal_full",
        "formal_full_data": True,
        "max_train_tokens": 0,
        "max_eval_tokens": 0,
        "test_text_file": "data/test.txt",
        "model_dtype": "bfloat16",
        "chunk_size": 256,
        "trim_fraction": 0.01,
        "outlier_iqr_multiplier": 3.0,
        "include_layer_patterns": "",
        "exclude_layer_patterns": "",
        "lora_rank": 8,
        "lora_alpha": 16.0,
        "adapter_count": 1,
        "effective_hardware_config": asdict(hardware),
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    metrics = {
        "train_tokens": 100,
        "validation_tokens": 50,
        "test_tokens_loaded": 60,
        "selected_epoch": 0,
        "selection_status": "best_finite_validation_nll",
        "selected_validation_nll": 2.0,
    }
    with (path / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=metrics)
        writer.writeheader()
        writer.writerow(metrics)
    torch.save({}, path / "adapter_state.pt")
    if complete:
        (path / "artifact_manifest.json").write_text("{}", encoding="utf-8")


def test_load_source_run_requires_finalized_formal_artifact(tmp_path):
    active = tmp_path / "active"
    _write_source_run(active, complete=False)

    with pytest.raises(ValueError, match="finalized"):
        reevaluate_llm_qat_checkpoint.load_source_run(active)

    (active / "artifact_manifest.json").write_text("{}", encoding="utf-8")
    source = reevaluate_llm_qat_checkpoint.load_source_run(active)

    assert source.config["data_protocol"] == "formal_full"
    assert source.metrics["train_tokens"] == "100"
    assert source.adapter_path == active / "adapter_state.pt"


def test_reconstruct_qat_config_preserves_effective_bpbs_semantics(tmp_path):
    source_dir = tmp_path / "source"
    _write_source_run(source_dir)
    source = reevaluate_llm_qat_checkpoint.load_source_run(source_dir)

    config = reevaluate_llm_qat_checkpoint.reconstruct_qat_config(source.config)

    assert config.aimc_datapath == "jia_bpbs"
    assert config.adc_bits == 6
    assert config.adc_clip is None
    assert config.tile_rows == 63
    assert config.bpbs_full_scale_rows == 63
    assert config.raoq_a_shift_patterns == (r"mlp\.down_proj$",)


def test_apply_adc_gain_shifts_restores_calibrated_wrapper_state():
    model = wrap_qat_model(
        torch.nn.Sequential(torch.nn.Linear(4, 3, bias=False)),
        QATConfig(
            backend="aimc",
            adc_bits=6,
            adc_mode="fixed",
            adc_clip=4.0,
        ),
    )

    restored = reevaluate_llm_qat_checkpoint.apply_adc_gain_shifts(model, {"0": 2})

    wrapper = next(module for module in model.modules() if isinstance(module, QATWrapper))
    assert restored == 1
    assert wrapper.get_adc_gain_shift() == 2


def test_load_source_run_rejects_nonformal_training(tmp_path):
    source_dir = tmp_path / "source"
    _write_source_run(source_dir)
    config_path = source_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["data_protocol"] = "pilot_or_diagnostic"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="formal_full"):
        reevaluate_llm_qat_checkpoint.load_source_run(source_dir)
