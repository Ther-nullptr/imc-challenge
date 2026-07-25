from __future__ import annotations

import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


FORMAL_TRAIN_SAMPLES = 1_281_167
FORMAL_VALIDATION_SAMPLES = 50_000
FORMAL_HARDWARE_SEEDS = (101,)
FORMAL_METHODS = {
    "layer_output_qat",
    "vanilla_graph_qat",
    "gec_qat",
    "raoq_g",
}


@dataclass(frozen=True)
class FormalVisionCase:
    method_id: str
    model_path: Path
    software_seed: int
    train_root: Path
    train_label_file: Path
    val_root: Path
    val_label_file: Path
    results_dir: Path
    epochs: int
    batch_size: int
    eval_batch_size: int
    num_workers: int
    hardware_evaluation_seeds: tuple[int, ...]
    adc_bits: int = 6
    tile_rows: int = 128
    adc_clip: float = 4.0
    calibration_batch_size: int = 32
    learning_rate: float = 5.0e-6
    weight_decay: float = 1.0e-2
    path_dual_learning_rate: float = 1.0e-4
    path_dual_initial_weight: float = 0.25
    path_dual_max_weight: float = 4.0
    raoq_learning_rate: float = 2.5e-4
    raoq_weight_decay: float = 1.0e-4
    device: str = "cuda"

    def __post_init__(self) -> None:
        if self.method_id not in FORMAL_METHODS:
            raise ValueError(f"unsupported formal vision method: {self.method_id}")
        if self.epochs <= 0:
            raise ValueError("formal training epochs must be positive")
        if self.method_id == "raoq_g" and self.epochs < 2:
            raise ValueError("RAOQ-G requires at least two total epochs")
        if (
            self.batch_size <= 0
            or self.eval_batch_size <= 0
            or self.calibration_batch_size <= 0
        ):
            raise ValueError("formal batch sizes must be positive")
        if self.num_workers < 0:
            raise ValueError("num_workers must be nonnegative")
        if self.adc_bits <= 1 or self.tile_rows <= 0 or self.adc_clip <= 0:
            raise ValueError("the ADC and tile contract must be positive")
        if (
            self.learning_rate <= 0
            or self.weight_decay < 0
            or self.path_dual_learning_rate <= 0
            or self.path_dual_initial_weight < 0
            or self.path_dual_max_weight <= 0
            or self.path_dual_initial_weight > self.path_dual_max_weight
            or self.raoq_learning_rate <= 0
            or self.raoq_weight_decay < 0
        ):
            raise ValueError("formal optimizer controls are invalid")
        if self.hardware_evaluation_seeds != FORMAL_HARDWARE_SEEDS:
            raise ValueError(
                "deterministic formal reevaluation requires exactly one "
                "predeclared hardware seed"
            )
        if len(set(self.hardware_evaluation_seeds)) != len(
            self.hardware_evaluation_seeds
        ):
            raise ValueError("formal hardware seeds must be unique")


@dataclass(frozen=True)
class StageSpec:
    name: str
    command: tuple[str, ...]
    output_root: Path
    checkpoint_from: str | None = None


def _common_training_command(
    case: FormalVisionCase,
    *,
    root: Path,
    stage_name: str,
    method_id: str,
    epochs: int | None = None,
) -> list[str]:
    output_root = case.results_dir / "training" / stage_name
    return [
        sys.executable,
        str(root / "scripts" / "run_imagenet_qat.py"),
        "--model-path",
        str(case.model_path),
        "--method-id",
        method_id,
        "--train-root",
        str(case.train_root),
        "--train-label-file",
        str(case.train_label_file),
        "--val-root",
        str(case.val_root),
        "--val-label-file",
        str(case.val_label_file),
        "--mode",
        "qat_finetune",
        "--aimc-datapath",
        "generic_tile",
        "--generic-implementation",
        "vectorized",
        "--epochs",
        str(case.epochs if epochs is None else epochs),
        "--validation-frequency",
        "0",
        "--training-amp-dtype",
        "bfloat16",
        "--training-module-mode",
        "eval",
        "--batch-size",
        str(case.batch_size),
        "--calibration-batch-size",
        str(case.calibration_batch_size),
        "--num-workers",
        str(case.num_workers),
        "--seed",
        str(case.software_seed),
        "--device",
        case.device,
        "--formal-full-data",
        "--save-checkpoint",
        "--results-dir",
        str(output_root),
    ]


def _direct_quantization_arguments() -> list[str]:
    return [
        "--input-bits",
        "8",
        "--weight-bits",
        "8",
        "--weight-quantization-granularity",
        "channel",
        "--weight-quantizer",
        "absmax_ste",
        "--linear-input-granularity",
        "static",
        "--static-input-range-source",
        "calibrate",
        "--input-range-calibration-batches",
        "8",
        "--input-range-std-alpha",
        "6.0",
        "--input-range-calibration-quantile",
        "0.9999",
    ]


def _raoq_quantization_arguments() -> list[str]:
    return [
        "--input-bits",
        "8",
        "--weight-bits",
        "8",
        "--weight-quantization-granularity",
        "tensor",
        "--weight-quantizer",
        "lsq_plus",
        "--scale-parameterization",
        "log",
        "--linear-input-granularity",
        "static",
        "--raoq-affine-activation",
        "--raoq-learnable-affine",
        "--raoq-affine-init",
        "mse_grid",
        "--input-range-calibration-batches",
        "8",
        "--input-range-std-alpha",
        "18.0",
        "--input-range-calibration-quantile",
        "1.0",
    ]


def _optimizer_arguments(
    *,
    learning_rate: float,
    optimizer: str,
    weight_decay: float,
) -> list[str]:
    arguments = [
        "--lr",
        str(learning_rate),
        "--optimizer",
        optimizer,
        "--weight-decay",
        str(weight_decay),
        "--lr-scheduler",
        "cosine",
    ]
    if optimizer == "sgd":
        arguments.extend(["--momentum", "0.9"])
    return arguments


def _hardware_arguments(
    case: FormalVisionCase,
    *,
    placement: str,
) -> list[str]:
    return [
        "--backend",
        "aimc",
        "--adc-bits",
        str(case.adc_bits),
        "--adc-mode",
        "fixed",
        "--adc-rounding",
        "nearest",
        "--adc-range-model",
        "mapped",
        "--adc-clip",
        str(case.adc_clip),
        "--adc-placement",
        placement,
        "--tile-rows",
        str(case.tile_rows),
    ]


def _gain_calibration_arguments() -> list[str]:
    return [
        "--calibrate-adc-gain-shifts",
        "--range-calibration-adc-placement",
        "physical_partial_sum",
        "--adc-gain-shift-candidates=-4,-3,-2,-1,0,1,2,3,4",
        "--range-calibration-batches",
        "4",
        "--range-projected-weight",
        "1.0",
        "--range-saturation-weight",
        "1.0",
        "--range-reconstruction-weight",
        "1.0",
        "--range-selection-mode",
        "global_replay",
        "--range-global-search",
        "single_proposal",
        "--range-global-baseline",
        "checkpoint",
        "--range-global-objective",
        "matched_kl",
        "--range-global-guard-batches",
        "2",
    ]


def build_training_stages(
    case: FormalVisionCase,
    *,
    root: Path,
) -> tuple[StageSpec, ...]:
    if case.method_id != "raoq_g":
        command = _common_training_command(
            case,
            root=root,
            stage_name="train",
            method_id=case.method_id,
        )
        command.extend(_direct_quantization_arguments())
        command.extend(
            _optimizer_arguments(
                learning_rate=case.learning_rate,
                optimizer="adamw",
                weight_decay=case.weight_decay,
            )
        )
        placement = (
            "layer_output"
            if case.method_id == "layer_output_qat"
            else "physical_partial_sum"
        )
        command.extend(_hardware_arguments(case, placement=placement))
        command.extend(_gain_calibration_arguments())
        if case.method_id == "gec_qat":
            command.extend(
                [
                    "--adaptive-path-dual",
                    "--path-constraint-metric",
                    "decision_flip",
                    "--path-margin-floor",
                    "1.0",
                    "--path-dual-lr",
                    str(case.path_dual_learning_rate),
                    "--path-dual-initial-weight",
                    str(case.path_dual_initial_weight),
                    "--path-dual-max-weight",
                    str(case.path_dual_max_weight),
                ]
            )
        return (
            StageSpec(
                name="train",
                command=tuple(command),
                output_root=case.results_dir / "training" / "train",
            ),
        )

    clean_epochs = case.epochs // 2
    adc_epochs = case.epochs - clean_epochs
    clean = _common_training_command(
        case,
        root=root,
        stage_name="raoq_clean",
        method_id="raoq_g_clean",
        epochs=clean_epochs,
    )
    clean.extend(_raoq_quantization_arguments())
    clean.extend(
        _optimizer_arguments(
            learning_rate=case.raoq_learning_rate,
            optimizer="sgd",
            weight_decay=case.raoq_weight_decay,
        )
    )
    clean.extend(
        [
            "--backend",
            "fake",
            "--raoq-protocol-stage",
            "clean",
            "--raoq-protocol-variant",
            "coverage_matched",
            "--w-reshape-weight",
            "0.00011",
            "--w-reshape-reduction",
            "sum",
        ]
    )
    adc = _common_training_command(
        case,
        root=root,
        stage_name="raoq_adc",
        method_id="raoq_g",
        epochs=adc_epochs,
    )
    adc.extend(_raoq_quantization_arguments())
    adc.extend(
        _optimizer_arguments(
            learning_rate=case.raoq_learning_rate,
            optimizer="sgd",
            weight_decay=case.raoq_weight_decay,
        )
    )
    adc.extend(_hardware_arguments(case, placement="physical_partial_sum"))
    adc.extend(_gain_calibration_arguments())
    adc.extend(
        [
            "--raoq-a-shift",
            "--raoq-protocol-stage",
            "adc",
            "--raoq-protocol-variant",
            "coverage_matched",
            "--static-input-range-source",
            "checkpoint",
            "--adc-bitaug-bits",
            str(case.adc_bits + 1),
            "--adc-bitaug-weight",
            "1.0",
            "--adc-bitaug-sampling",
            "uniform",
            "--adc-bitaug-schedule",
            "cosine",
        ]
    )
    return (
        StageSpec(
            name="raoq_clean",
            command=tuple(clean),
            output_root=case.results_dir / "training" / "raoq_clean",
        ),
        StageSpec(
            name="raoq_adc",
            command=tuple(adc),
            output_root=case.results_dir / "training" / "raoq_adc",
            checkpoint_from="raoq_clean",
        ),
    )


def build_reevaluation_stage(
    case: FormalVisionCase,
    *,
    source_run: Path,
    root: Path,
) -> StageSpec:
    output_root = case.results_dir / "reevaluation"
    hardware_seeds = ",".join(str(seed) for seed in case.hardware_evaluation_seeds)
    command = (
        sys.executable,
        str(root / "scripts" / "reevaluate_imagenet_qat_checkpoint.py"),
        str(source_run),
        "--hardware-seeds",
        hardware_seeds,
        "--deployment-adc-placement",
        "physical_partial_sum",
        "--results-dir",
        str(output_root),
        "--device",
        case.device,
        "--batch-size",
        str(case.eval_batch_size),
        "--num-workers",
        str(case.num_workers),
        "--record-adc-metrics",
    )
    return StageSpec(
        name="reevaluation",
        command=command,
        output_root=output_root,
    )


def materialize_stage_command(
    stage: StageSpec,
    *,
    completed_stages: dict[str, Path],
) -> tuple[str, ...]:
    if stage.checkpoint_from is None:
        return stage.command
    source_run = completed_stages.get(stage.checkpoint_from)
    if source_run is None:
        raise ValueError(
            f"stage {stage.name} requires incomplete stage {stage.checkpoint_from}"
        )
    checkpoint = source_run / "model_state.pt"
    return (*stage.command, "--initial-model-state", str(checkpoint))


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _last_csv_row(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"expected at least one CSV row: {path}")
    return rows[-1]


def _validate_formal_method_contract(
    config: dict[str, object],
    *,
    expected_method_id: str,
) -> None:
    hardware = config.get("effective_hardware_config")
    if not isinstance(hardware, dict):
        raise ValueError("formal training trace has no effective hardware contract")
    if config.get("training_amp_dtype") != "bfloat16":
        raise ValueError("formal training must use the locked bfloat16 forward")
    if config.get("training_module_mode") != "eval":
        raise ValueError(
            "formal training must freeze BatchNorm and dropout module state"
        )
    if int(config.get("calibration_batch_size_effective", -1)) != 32:
        raise ValueError("formal calibration batch size must be 32")

    if expected_method_id == "raoq_g_clean":
        expected = {
            "backend": "fake",
            "input_bits": 8,
            "weight_bits": 8,
            "weight_quantization_granularity": "tensor",
            "weight_quantizer": "lsq_plus",
            "linear_input_granularity": "static",
            "raoq_affine_activation": True,
            "raoq_affine_learnable": True,
            "adc_bits": None,
        }
        for field, value in expected.items():
            if hardware.get(field) != value:
                raise ValueError(f"RAOQ-G clean contract mismatch: {field}")
        if (
            config.get("raoq_protocol_stage") != "clean"
            or config.get("raoq_protocol_variant") != "coverage_matched"
        ):
            raise ValueError("RAOQ-G clean protocol metadata does not match")
        return

    common_hardware = {
        "backend": "aimc",
        "input_bits": 8,
        "weight_bits": 8,
        "adc_bits": 6,
        "adc_mode": "fixed",
        "adc_rounding": "nearest",
        "adc_clip": 4.0,
        "adc_step": None,
        "adc_hardware_k": None,
        "adc_range_model": "mapped",
        "tile_rows": 128,
    }
    for field, value in common_hardware.items():
        if hardware.get(field) != value:
            label = "ADC rounding" if field == "adc_rounding" else field
            raise ValueError(f"formal hardware contract mismatch: {label}")

    if expected_method_id == "raoq_g":
        expected = {
            "weight_quantization_granularity": "tensor",
            "weight_quantizer": "lsq_plus",
            "linear_input_granularity": "static",
            "raoq_affine_activation": True,
            "raoq_affine_learnable": True,
            "raoq_a_shift": True,
            "adc_placement": "physical_partial_sum",
        }
        for field, value in expected.items():
            if hardware.get(field) != value:
                raise ValueError(f"RAOQ-G ADC contract mismatch: {field}")
        if (
            config.get("raoq_protocol_stage") != "adc"
            or config.get("raoq_protocol_variant") != "coverage_matched"
        ):
            raise ValueError("RAOQ-G ADC protocol metadata does not match")
        return

    expected_direct = {
        "weight_quantization_granularity": "channel",
        "weight_quantizer": "absmax_ste",
        "linear_input_granularity": "static",
        "raoq_affine_activation": False,
        "raoq_a_shift": False,
        "adc_placement": (
            "layer_output"
            if expected_method_id == "layer_output_qat"
            else "physical_partial_sum"
        ),
    }
    for field, value in expected_direct.items():
        if hardware.get(field) != value:
            raise ValueError(f"direct QAT contract mismatch: {field}")
    if config.get("calibrate_adc_gain_shifts") is not True:
        raise ValueError("direct QAT must calibrate ADC gain shifts")
    if config.get("range_calibration_adc_placement") != "physical_partial_sum":
        raise ValueError("direct QAT calibration must replay the physical graph")

    if expected_method_id == "gec_qat":
        fixed_penalties = (
            "clean_quant_weight",
            "fp_preservation_weight",
            "matched_logit_weight",
            "matched_margin_weight",
        )
        if (
            config.get("adaptive_path_dual") is not True
            or config.get("path_constraint_metric") != "decision_flip"
            or float(config.get("path_margin_floor", 0.0)) != 1.0
            or any(float(config.get(field, 0.0)) != 0.0 for field in fixed_penalties)
        ):
            raise ValueError(
                "GEC-QAT requires the projected path-dual objective without "
                "fixed path penalties"
            )
    elif config.get("adaptive_path_dual") is True:
        raise ValueError("baseline QAT cannot enable the GEC path-dual objective")


def validate_training_trace(
    trace_dir: Path,
    *,
    expected_method_id: str,
    expected_seed: int,
    required_mapped_mac_coverage: float,
) -> dict[str, object]:
    required = (
        "artifact_manifest.json",
        "config.json",
        "env.json",
        "model_state.pt",
        "train_dataset_manifest.json",
        "dataset_manifest.json",
        "coverage_summary.json",
        "metrics.csv",
    )
    missing = [name for name in required if not (trace_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"formal training trace is missing files: {missing}")

    config = _read_json(trace_dir / "config.json")
    environment = _read_json(trace_dir / "env.json")
    train_manifest = _read_json(trace_dir / "train_dataset_manifest.json")
    val_manifest = _read_json(trace_dir / "dataset_manifest.json")
    coverage = _read_json(trace_dir / "coverage_summary.json")
    metrics = _last_csv_row(trace_dir / "metrics.csv")

    if config.get("method_id") != expected_method_id:
        raise ValueError("formal training method_id does not match the case")
    if int(config.get("seed", -1)) != expected_seed:
        raise ValueError("formal training software seed does not match the case")
    _validate_formal_method_contract(
        config,
        expected_method_id=expected_method_id,
    )
    if (
        config.get("data_protocol") != "formal_full"
        or config.get("formal_full_data") is not True
        or config.get("train_limit") is not None
        or config.get("val_limit") is not None
    ):
        raise ValueError("formal training trace used a subset data protocol")
    if not environment.get("git_commit") or environment.get("git_dirty") is not False:
        raise ValueError("formal training trace requires clean Git provenance")

    train_samples = int(train_manifest.get("num_samples", -1))
    validation_samples = int(val_manifest.get("num_samples", -1))
    metric_samples = int(float(metrics.get("num_samples", -1)))
    if train_samples != FORMAL_TRAIN_SAMPLES:
        raise ValueError("formal training must use all 1,281,167 ImageNet images")
    if (
        validation_samples != FORMAL_VALIDATION_SAMPLES
        or metric_samples != FORMAL_VALIDATION_SAMPLES
    ):
        raise ValueError("formal evaluation must use all 50,000 validation images")

    mapped_mac_coverage = float(coverage.get("mapped_mac_ratio", -1.0))
    if mapped_mac_coverage < required_mapped_mac_coverage:
        raise ValueError("formal mapped MAC coverage is below the declared minimum")
    return {
        "trace_dir": str(trace_dir),
        "train_samples": train_samples,
        "validation_samples": validation_samples,
        "mapped_mac_coverage": mapped_mac_coverage,
        "top1": float(metrics["top1"]),
    }


def validate_reevaluation_trace(
    trace_dir: Path,
    *,
    source_run: Path,
    expected_method_id: str,
    expected_seed: int,
    hardware_seeds: tuple[int, ...],
    required_mapped_mac_coverage: float,
) -> dict[str, object]:
    required = (
        "artifact_manifest.json",
        "config.json",
        "env.json",
        "hardware_seed_metrics.csv",
        "metrics.csv",
    )
    missing = [name for name in required if not (trace_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"formal reevaluation is missing files: {missing}")

    config = _read_json(trace_dir / "config.json")
    environment = _read_json(trace_dir / "env.json")
    metrics = _last_csv_row(trace_dir / "metrics.csv")
    with (trace_dir / "hardware_seed_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        hardware_rows = list(csv.DictReader(handle))

    if config.get("method_id") != expected_method_id:
        raise ValueError("formal reevaluation method_id does not match the case")
    if int(config.get("seed", -1)) != expected_seed:
        raise ValueError("formal reevaluation software seed does not match the case")
    if (
        config.get("evaluation_only") is not True
        or config.get("reevaluation_scope") != "formal"
    ):
        raise ValueError("formal reevaluation used a diagnostic scope")
    configured_source_run = Path(
        str(config.get("source_training_run", ""))
    ).expanduser()
    if configured_source_run.resolve() != source_run.expanduser().resolve():
        raise ValueError("formal reevaluation points to a different training run")
    if config.get("deployment_adc_placement") != "physical_partial_sum":
        raise ValueError("formal reevaluation did not execute the physical ADC graph")
    if not environment.get("git_commit") or environment.get("git_dirty") is not False:
        raise ValueError("formal reevaluation requires clean Git provenance")

    expected_seeds = tuple(hardware_seeds)
    observed_seeds = tuple(int(row["hardware_seed"]) for row in hardware_rows)
    configured_seeds = tuple(
        int(seed) for seed in config.get("hardware_evaluation_seeds", [])
    )
    if observed_seeds != expected_seeds or configured_seeds != expected_seeds:
        raise ValueError("formal reevaluation hardware seeds do not match the contract")
    if not observed_seeds or len(set(observed_seeds)) != len(observed_seeds):
        raise ValueError(
            "formal reevaluation hardware seeds must be nonempty and unique"
        )

    metric_samples = int(float(metrics.get("num_samples", -1)))
    per_seed_samples = [int(float(row["num_samples"])) for row in hardware_rows]
    if metric_samples != FORMAL_VALIDATION_SAMPLES or any(
        count != FORMAL_VALIDATION_SAMPLES for count in per_seed_samples
    ):
        raise ValueError(
            "every formal hardware replay must use all 50,000 validation images"
        )
    mapped_mac_coverage = float(metrics.get("wrapped_mac_ratio", -1.0))
    if mapped_mac_coverage < required_mapped_mac_coverage:
        raise ValueError("formal reevaluation mapped MAC coverage is below minimum")
    return {
        "trace_dir": str(trace_dir),
        "hardware_seed_count": len(observed_seeds),
        "validation_samples_per_seed": FORMAL_VALIDATION_SAMPLES,
        "mapped_mac_coverage": mapped_mac_coverage,
        "hardware_top1_mean": float(metrics["hardware_top1_mean"]),
    }


def find_valid_training_trace(
    output_root: Path,
    *,
    expected_method_id: str,
    expected_seed: int,
    required_mapped_mac_coverage: float,
) -> Path | None:
    if not output_root.is_dir():
        return None
    for candidate in sorted(output_root.iterdir(), reverse=True):
        if not candidate.is_dir():
            continue
        try:
            validate_training_trace(
                candidate,
                expected_method_id=expected_method_id,
                expected_seed=expected_seed,
                required_mapped_mac_coverage=required_mapped_mac_coverage,
            )
        except (FileNotFoundError, OSError, ValueError):
            continue
        return candidate
    return None


def find_valid_reevaluation_trace(
    output_root: Path,
    *,
    source_run: Path,
    expected_method_id: str,
    expected_seed: int,
    hardware_seeds: tuple[int, ...],
    required_mapped_mac_coverage: float,
) -> Path | None:
    if not output_root.is_dir():
        return None
    for candidate in sorted(output_root.iterdir(), reverse=True):
        if not candidate.is_dir():
            continue
        try:
            validate_reevaluation_trace(
                candidate,
                source_run=source_run,
                expected_method_id=expected_method_id,
                expected_seed=expected_seed,
                hardware_seeds=hardware_seeds,
                required_mapped_mac_coverage=required_mapped_mac_coverage,
            )
        except (FileNotFoundError, OSError, ValueError):
            continue
        return candidate
    return None


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _record_gpu_inventory(output_dir: Path, stage_name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    commands = (
        (
            "devices",
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
        ),
        (
            "processes",
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
                "--format=csv,noheader",
            ],
        ),
    )
    for label, command in commands:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
        (output_dir / f"{stage_name}.gpu-{label}.csv").write_text(
            completed.stdout,
            encoding="utf-8",
        )


def _run_stage_command(
    command: tuple[str, ...],
    *,
    root: Path,
    logs_dir: Path,
    stage_name: str,
) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    _record_gpu_inventory(logs_dir, stage_name)
    status_path = logs_dir / f"{stage_name}.status.json"
    _write_json(
        status_path,
        {
            "status": "running",
            "command": list(command),
        },
    )
    with (
        (logs_dir / f"{stage_name}.stdout.log").open("a", encoding="utf-8") as stdout,
        (logs_dir / f"{stage_name}.stderr.log").open("a", encoding="utf-8") as stderr,
    ):
        completed = subprocess.run(
            command,
            cwd=root,
            check=False,
            stdout=stdout,
            stderr=stderr,
            text=True,
        )
    _write_json(
        status_path,
        {
            "status": "complete" if completed.returncode == 0 else "failed",
            "returncode": completed.returncode,
            "command": list(command),
        },
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"formal vision stage {stage_name} exited with code {completed.returncode}"
        )


def _stage_method_id(case: FormalVisionCase, stage: StageSpec) -> str:
    if stage.name == "raoq_clean":
        return "raoq_g_clean"
    return case.method_id


def _validate_raoq_transition(completed_stages: dict[str, Path]) -> None:
    clean_contract = _read_json(
        completed_stages["raoq_clean"] / "activation_quantizer_contract_final.json"
    )
    adc_contract = _read_json(
        completed_stages["raoq_adc"] / "activation_quantizer_contract.json"
    )
    if clean_contract.get("sha256") != adc_contract.get("sha256"):
        raise ValueError("RAOQ-G clean-to-ADC quantizer contract changed")


def execute_formal_vision_case(
    case: FormalVisionCase,
    *,
    root: Path,
    required_mapped_mac_coverage: float,
) -> dict[str, object]:
    if not 0.0 < required_mapped_mac_coverage <= 1.0:
        raise ValueError("required mapped MAC coverage must lie in (0, 1]")
    case.results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = case.results_dir / "logs"
    completed_stages: dict[str, Path] = {}
    training_summaries: list[dict[str, object]] = []

    for stage in build_training_stages(case, root=root):
        expected_method_id = _stage_method_id(case, stage)
        trace = find_valid_training_trace(
            stage.output_root,
            expected_method_id=expected_method_id,
            expected_seed=case.software_seed,
            required_mapped_mac_coverage=required_mapped_mac_coverage,
        )
        resumed = trace is not None
        if trace is None:
            command = materialize_stage_command(
                stage,
                completed_stages=completed_stages,
            )
            _run_stage_command(
                command,
                root=root,
                logs_dir=logs_dir,
                stage_name=stage.name,
            )
            trace = find_valid_training_trace(
                stage.output_root,
                expected_method_id=expected_method_id,
                expected_seed=case.software_seed,
                required_mapped_mac_coverage=required_mapped_mac_coverage,
            )
        if trace is None:
            raise RuntimeError(
                f"stage {stage.name} returned without a valid full-data trace"
            )
        completed_stages[stage.name] = trace
        summary = validate_training_trace(
            trace,
            expected_method_id=expected_method_id,
            expected_seed=case.software_seed,
            required_mapped_mac_coverage=required_mapped_mac_coverage,
        )
        training_summaries.append(
            {
                "stage": stage.name,
                "resumed": resumed,
                **summary,
            }
        )

    if case.method_id == "raoq_g":
        _validate_raoq_transition(completed_stages)
    source_run = completed_stages["raoq_adc" if case.method_id == "raoq_g" else "train"]
    reevaluation_stage = build_reevaluation_stage(
        case,
        source_run=source_run,
        root=root,
    )
    reevaluation_trace = find_valid_reevaluation_trace(
        reevaluation_stage.output_root,
        source_run=source_run,
        expected_method_id=case.method_id,
        expected_seed=case.software_seed,
        hardware_seeds=case.hardware_evaluation_seeds,
        required_mapped_mac_coverage=required_mapped_mac_coverage,
    )
    reevaluation_resumed = reevaluation_trace is not None
    if reevaluation_trace is None:
        _run_stage_command(
            reevaluation_stage.command,
            root=root,
            logs_dir=logs_dir,
            stage_name=reevaluation_stage.name,
        )
        reevaluation_trace = find_valid_reevaluation_trace(
            reevaluation_stage.output_root,
            source_run=source_run,
            expected_method_id=case.method_id,
            expected_seed=case.software_seed,
            hardware_seeds=case.hardware_evaluation_seeds,
            required_mapped_mac_coverage=required_mapped_mac_coverage,
        )
    if reevaluation_trace is None:
        raise RuntimeError(
            "reevaluation returned without the configured full-data hardware replay set"
        )
    reevaluation_summary = validate_reevaluation_trace(
        reevaluation_trace,
        source_run=source_run,
        expected_method_id=case.method_id,
        expected_seed=case.software_seed,
        hardware_seeds=case.hardware_evaluation_seeds,
        required_mapped_mac_coverage=required_mapped_mac_coverage,
    )
    summary: dict[str, object] = {
        "schema_version": 1,
        "method_id": case.method_id,
        "model_path": str(case.model_path),
        "software_seed": case.software_seed,
        "formal_train_samples": FORMAL_TRAIN_SAMPLES,
        "formal_validation_samples": FORMAL_VALIDATION_SAMPLES,
        "hardware_evaluation_seeds": list(case.hardware_evaluation_seeds),
        "training_stages": training_summaries,
        "reevaluation": {
            "resumed": reevaluation_resumed,
            **reevaluation_summary,
        },
    }
    _write_json(case.results_dir / "formal_case_summary.json", summary)
    return summary
