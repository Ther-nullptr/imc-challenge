import csv
import json
from pathlib import Path

import pytest

from imc_challenge.formal_vision_pipeline import (
    FormalVisionCase,
    build_reevaluation_stage,
    build_training_stages,
    find_valid_training_trace,
    materialize_stage_command,
    validate_reevaluation_trace,
    validate_training_trace,
)


ROOT = Path(__file__).resolve().parents[1]


def _case(tmp_path: Path, method_id: str) -> FormalVisionCase:
    return FormalVisionCase(
        method_id=method_id,
        model_path=Path("/models/resnet-50"),
        software_seed=7,
        train_root=Path("/data/ImageNet/train"),
        train_label_file=Path("/data/ImageNet/train.txt"),
        val_root=Path("/data/ImageNet/ILSVRC2012_img_val"),
        val_label_file=Path("/data/ImageNet/val.txt"),
        results_dir=tmp_path,
        epochs=2,
        batch_size=64,
        eval_batch_size=128,
        num_workers=8,
        hardware_evaluation_seeds=(101,),
    )


def _argument(command: tuple[str, ...], flag: str) -> str:
    return command[command.index(flag) + 1]


@pytest.mark.parametrize(
    ("method_id", "placement"),
    [
        ("layer_output_qat", "layer_output"),
        ("vanilla_graph_qat", "physical_partial_sum"),
        ("gec_qat", "physical_partial_sum"),
    ],
)
def test_direct_methods_compile_to_distinct_full_data_training_graphs(
    tmp_path,
    method_id,
    placement,
):
    stages = build_training_stages(_case(tmp_path, method_id), root=ROOT)

    assert len(stages) == 1
    command = stages[0].command
    assert "--formal-full-data" in command
    assert "--train-limit" not in command
    assert "--val-limit" not in command
    assert _argument(command, "--adc-placement") == placement
    assert _argument(command, "--adc-bits") == "6"
    assert _argument(command, "--adc-clip") == "4.0"
    assert _argument(command, "--adc-rounding") == "nearest"
    assert _argument(command, "--weight-quantization-granularity") == "channel"
    assert _argument(command, "--weight-quantizer") == "absmax_ste"
    assert _argument(command, "--linear-input-granularity") == "static"
    assert _argument(command, "--input-range-calibration-quantile") == "0.9999"
    assert _argument(command, "--input-range-std-alpha") == "6.0"
    assert _argument(command, "--calibration-batch-size") == "32"
    assert (
        _argument(command, "--range-calibration-adc-placement")
        == "physical_partial_sum"
    )
    assert "--calibrate-adc-gain-shifts" in command
    assert "--adc-gain-shift-candidates=-4,-3,-2,-1,0,1,2,3,4" in command
    assert _argument(command, "--validation-frequency") == "0"
    assert _argument(command, "--training-amp-dtype") == "bfloat16"
    assert _argument(command, "--training-module-mode") == "eval"
    assert _argument(command, "--optimizer") == "adamw"
    assert _argument(command, "--lr") == "5e-06"
    assert _argument(command, "--epochs") == "2"
    assert "--save-checkpoint" in command

    if method_id == "gec_qat":
        assert "--adaptive-path-dual" in command
        assert _argument(command, "--path-constraint-metric") == "decision_flip"
        assert _argument(command, "--path-margin-floor") == "1.0"
        assert _argument(command, "--path-dual-lr") == "0.0001"
        assert "--clean-quant-weight" not in command
        assert "--fp-preservation-weight" not in command
        assert "--matched-logit-weight" not in command
    else:
        assert "--adaptive-path-dual" not in command


def test_raoq_g_compiles_clean_then_physical_adc_stages(tmp_path):
    stages = build_training_stages(_case(tmp_path, "raoq_g"), root=ROOT)

    assert [stage.name for stage in stages] == ["raoq_clean", "raoq_adc"]
    clean, adc = stages
    assert _argument(clean.command, "--backend") == "fake"
    assert _argument(clean.command, "--raoq-protocol-stage") == "clean"
    assert "--adc-bits" not in clean.command
    assert "--w-reshape-weight" in clean.command
    assert adc.checkpoint_from == "raoq_clean"
    assert _argument(adc.command, "--backend") == "aimc"
    assert _argument(adc.command, "--raoq-protocol-stage") == "adc"
    assert _argument(adc.command, "--raoq-protocol-variant") == "coverage_matched"
    assert _argument(adc.command, "--adc-placement") == "physical_partial_sum"
    assert _argument(adc.command, "--adc-rounding") == "nearest"
    assert _argument(adc.command, "--adc-clip") == "4.0"
    assert "--adc-hardware-k" not in adc.command
    assert "--adc-bitaug-bits" in adc.command
    assert _argument(clean.command, "--epochs") == "1"
    assert _argument(adc.command, "--epochs") == "1"
    assert sum(int(_argument(stage.command, "--epochs")) for stage in stages) == 2


def test_raoq_g_requires_at_least_one_full_epoch_per_stage(tmp_path):
    case = _case(tmp_path, "raoq_g")

    with pytest.raises(ValueError, match="at least two total epochs"):
        FormalVisionCase(
            **{
                **case.__dict__,
                "epochs": 1,
            }
        )


def test_formal_case_requires_the_predeclared_deterministic_seed(tmp_path):
    case = _case(tmp_path, "gec_qat")

    with pytest.raises(ValueError, match="predeclared"):
        FormalVisionCase(
            **{
                **case.__dict__,
                "hardware_evaluation_seeds": (999,),
            }
        )


def test_dependent_stage_materializes_exact_checkpoint_path(tmp_path):
    case = _case(tmp_path, "raoq_g")
    adc = build_training_stages(case, root=ROOT)[1]
    clean_run = tmp_path / "clean-run"

    command = materialize_stage_command(
        adc,
        completed_stages={"raoq_clean": clean_run},
    )

    assert _argument(command, "--initial-model-state") == str(
        clean_run / "model_state.pt"
    )


def test_reevaluation_runs_physical_graph_on_all_declared_hardware_seeds(tmp_path):
    case = _case(tmp_path, "layer_output_qat")
    source_run = tmp_path / "training" / "source"

    stage = build_reevaluation_stage(case, source_run=source_run, root=ROOT)

    assert _argument(stage.command, "--hardware-seeds") == "101"
    assert (
        _argument(stage.command, "--deployment-adc-placement") == "physical_partial_sum"
    )
    assert "--allow-pilot" not in stage.command
    assert "--record-adc-metrics" in stage.command


def _write_training_trace(path: Path) -> None:
    path.mkdir(parents=True)
    (path / "artifact_manifest.json").write_text(
        json.dumps({"artifacts": [{"path": "model_state.pt"}]}),
        encoding="utf-8",
    )
    (path / "model_state.pt").write_bytes(b"checkpoint")
    (path / "config.json").write_text(
        json.dumps(
            {
                "method_id": "gec_qat",
                "seed": 7,
                "data_protocol": "formal_full",
                "formal_full_data": True,
                "train_limit": None,
                "val_limit": None,
                "training_amp_dtype": "bfloat16",
                "training_module_mode": "eval",
                "calibration_batch_size_effective": 32,
                "adaptive_path_dual": True,
                "path_constraint_metric": "decision_flip",
                "path_margin_floor": 1.0,
                "clean_quant_weight": 0.0,
                "fp_preservation_weight": 0.0,
                "matched_logit_weight": 0.0,
                "matched_margin_weight": 0.0,
                "calibrate_adc_gain_shifts": True,
                "range_calibration_adc_placement": "physical_partial_sum",
                "effective_hardware_config": {
                    "backend": "aimc",
                    "input_bits": 8,
                    "weight_bits": 8,
                    "weight_quantization_granularity": "channel",
                    "weight_quantizer": "absmax_ste",
                    "linear_input_granularity": "static",
                    "raoq_affine_activation": False,
                    "raoq_a_shift": False,
                    "adc_bits": 6,
                    "adc_mode": "fixed",
                    "adc_rounding": "nearest",
                    "adc_clip": 4.0,
                    "adc_step": None,
                    "adc_hardware_k": None,
                    "adc_range_model": "mapped",
                    "adc_placement": "physical_partial_sum",
                    "tile_rows": 128,
                },
            }
        ),
        encoding="utf-8",
    )
    (path / "env.json").write_text(
        json.dumps({"git_commit": "abc123", "git_dirty": False}),
        encoding="utf-8",
    )
    (path / "train_dataset_manifest.json").write_text(
        json.dumps({"num_samples": 1_281_167}),
        encoding="utf-8",
    )
    (path / "dataset_manifest.json").write_text(
        json.dumps({"num_samples": 50_000}),
        encoding="utf-8",
    )
    (path / "coverage_summary.json").write_text(
        json.dumps(
            {
                "mapped_mac_ratio": 1.0,
                "mapped_module_ratio": 1.0,
            }
        ),
        encoding="utf-8",
    )
    with (path / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "num_samples", "top1"])
        writer.writeheader()
        writer.writerow({"epoch": 1, "num_samples": 50_000, "top1": 79.5})


def test_training_trace_gate_rejects_any_subset_evidence(tmp_path):
    trace = tmp_path / "trace"
    _write_training_trace(trace)

    summary = validate_training_trace(
        trace,
        expected_method_id="gec_qat",
        expected_seed=7,
        required_mapped_mac_coverage=1.0,
    )

    assert summary["train_samples"] == 1_281_167
    assert summary["validation_samples"] == 50_000

    (trace / "train_dataset_manifest.json").write_text(
        json.dumps({"num_samples": 2_048}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="1,281,167"):
        validate_training_trace(
            trace,
            expected_method_id="gec_qat",
            expected_seed=7,
            required_mapped_mac_coverage=1.0,
        )


def test_training_trace_gate_rejects_the_wrong_adc_or_objective_contract(tmp_path):
    trace = tmp_path / "trace"
    _write_training_trace(trace)
    config_path = trace / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["effective_hardware_config"]["adc_rounding"] = "floor"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="ADC rounding"):
        validate_training_trace(
            trace,
            expected_method_id="gec_qat",
            expected_seed=7,
            required_mapped_mac_coverage=1.0,
        )

    config["effective_hardware_config"]["adc_rounding"] = "nearest"
    config["training_module_mode"] = "train"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="freeze BatchNorm"):
        validate_training_trace(
            trace,
            expected_method_id="gec_qat",
            expected_seed=7,
            required_mapped_mac_coverage=1.0,
        )

    config["training_module_mode"] = "eval"
    config["adaptive_path_dual"] = False
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="projected path-dual"):
        validate_training_trace(
            trace,
            expected_method_id="gec_qat",
            expected_seed=7,
            required_mapped_mac_coverage=1.0,
        )


def test_resume_discovers_only_a_valid_full_training_trace(tmp_path):
    output_root = tmp_path / "training"
    invalid = output_root / "20260725-invalid"
    valid = output_root / "20260725-valid"
    _write_training_trace(invalid)
    _write_training_trace(valid)
    (invalid / "train_dataset_manifest.json").write_text(
        json.dumps({"num_samples": 2_048}),
        encoding="utf-8",
    )

    selected = find_valid_training_trace(
        output_root,
        expected_method_id="gec_qat",
        expected_seed=7,
        required_mapped_mac_coverage=1.0,
    )

    assert selected == valid


def _write_reevaluation_trace(path: Path, source_run: Path) -> None:
    path.mkdir(parents=True)
    (path / "artifact_manifest.json").write_text(
        json.dumps({"artifacts": [{"path": "metrics.csv"}]}),
        encoding="utf-8",
    )
    (path / "config.json").write_text(
        json.dumps(
            {
                "method_id": "gec_qat",
                "seed": 7,
                "evaluation_only": True,
                "reevaluation_scope": "formal",
                "source_training_run": str(source_run),
                "training_adc_placement": "physical_partial_sum",
                "deployment_adc_placement": "physical_partial_sum",
                "hardware_evaluation_seeds": [101],
            }
        ),
        encoding="utf-8",
    )
    (path / "env.json").write_text(
        json.dumps({"git_commit": "abc123", "git_dirty": False}),
        encoding="utf-8",
    )
    with (path / "hardware_seed_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["hardware_seed", "num_samples", "top1"],
        )
        writer.writeheader()
        for seed in (101,):
            writer.writerow(
                {"hardware_seed": seed, "num_samples": 50_000, "top1": 79.0}
            )
    with (path / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "num_samples",
                "hardware_top1_mean",
                "wrapped_mac_ratio",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "num_samples": 50_000,
                "hardware_top1_mean": 79.0,
                "wrapped_mac_ratio": 1.0,
            }
        )


def test_reevaluation_trace_gate_requires_one_full_deterministic_replay(tmp_path):
    source_run = tmp_path / "source"
    trace = tmp_path / "reevaluation"
    _write_reevaluation_trace(trace, source_run)

    summary = validate_reevaluation_trace(
        trace,
        source_run=source_run,
        expected_method_id="gec_qat",
        expected_seed=7,
        hardware_seeds=(101,),
        required_mapped_mac_coverage=1.0,
    )

    assert summary["hardware_seed_count"] == 1
    assert summary["validation_samples_per_seed"] == 50_000

    hardware_path = trace / "hardware_seed_metrics.csv"
    rows = list(csv.DictReader(hardware_path.open(encoding="utf-8", newline="")))
    rows[-1]["num_samples"] = "2048"
    with hardware_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="50,000"):
        validate_reevaluation_trace(
            trace,
            source_run=source_run,
            expected_method_id="gec_qat",
            expected_seed=7,
            hardware_seeds=(101,),
            required_mapped_mac_coverage=1.0,
        )


def test_reevaluation_trace_gate_normalizes_equivalent_source_paths(
    tmp_path,
    monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    source_run = Path("source")
    trace = Path("reevaluation")
    _write_reevaluation_trace(trace, source_run.resolve())

    summary = validate_reevaluation_trace(
        trace,
        source_run=source_run,
        expected_method_id="gec_qat",
        expected_seed=7,
        hardware_seeds=(101,),
        required_mapped_mac_coverage=1.0,
    )

    assert summary["hardware_seed_count"] == 1
