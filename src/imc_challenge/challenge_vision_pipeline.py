from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import sys

from .formal_vision_pipeline import (
    FORMAL_TRAIN_SAMPLES,
    FORMAL_VALIDATION_SAMPLES,
    StageSpec,
    _read_json,
    _run_stage_command,
    _write_json,
    find_valid_reevaluation_trace,
    validate_reevaluation_trace,
)


CHALLENGE_METHODS = {"calibrated_ptq", "noise_aware_qat"}
NOISE_PROFILES: dict[str, dict[str, float]] = {
    "ideal_adc": {
        "alpha": 0.0,
        "ir_drop": 0.0,
        "weight_programming_noise_std": 0.0,
        "adc_gain_mismatch_std": 0.0,
        "adc_offset_mismatch_std_lsb": 0.0,
        "adc_inl_std_lsb": 0.0,
        "adc_read_noise_std_lsb": 0.0,
    },
    "adc_code_noise": {
        "alpha": 0.0,
        "ir_drop": 0.0,
        "weight_programming_noise_std": 0.0,
        "adc_gain_mismatch_std": 0.01,
        "adc_offset_mismatch_std_lsb": 0.2,
        "adc_inl_std_lsb": 0.5,
        "adc_read_noise_std_lsb": 0.68,
    },
    "cubic_response": {
        "alpha": 0.05,
        "ir_drop": 0.0,
        "weight_programming_noise_std": 0.0,
        "adc_gain_mismatch_std": 0.0,
        "adc_offset_mismatch_std_lsb": 0.0,
        "adc_inl_std_lsb": 0.0,
        "adc_read_noise_std_lsb": 0.0,
    },
    "ir_drop": {
        "alpha": 0.0,
        "ir_drop": 0.03,
        "weight_programming_noise_std": 0.0,
        "adc_gain_mismatch_std": 0.0,
        "adc_offset_mismatch_std_lsb": 0.0,
        "adc_inl_std_lsb": 0.0,
        "adc_read_noise_std_lsb": 0.0,
    },
    "programming_variation": {
        "alpha": 0.0,
        "ir_drop": 0.0,
        "weight_programming_noise_std": 0.02,
        "adc_gain_mismatch_std": 0.0,
        "adc_offset_mismatch_std_lsb": 0.0,
        "adc_inl_std_lsb": 0.0,
        "adc_read_noise_std_lsb": 0.0,
    },
    "combined_aimc": {
        "alpha": 0.05,
        "ir_drop": 0.03,
        "weight_programming_noise_std": 0.02,
        "adc_gain_mismatch_std": 0.01,
        "adc_offset_mismatch_std_lsb": 0.2,
        "adc_inl_std_lsb": 0.5,
        "adc_read_noise_std_lsb": 0.68,
    },
}
STOCHASTIC_NOISE_PROFILES = frozenset(
    {"adc_code_noise", "programming_variation", "combined_aimc"}
)
DETERMINISTIC_HARDWARE_SEEDS = (101,)
STOCHASTIC_HARDWARE_SEEDS = (101, 102, 103, 104, 105)


@dataclass(frozen=True)
class ChallengeVisionCase:
    method_id: str
    perturbation_id: str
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
    calibration_batch_size: int
    num_workers: int
    hardware_evaluation_seeds: tuple[int, ...]
    adc_bits: int = 6
    adc_clip: float = 4.0
    tile_rows: int = 128
    learning_rate: float = 5.0e-6
    weight_decay: float = 1.0e-2
    device: str = "cuda"

    def __post_init__(self) -> None:
        if self.method_id not in CHALLENGE_METHODS:
            raise ValueError(f"unsupported challenge method: {self.method_id}")
        if self.perturbation_id not in NOISE_PROFILES:
            raise ValueError(
                f"unsupported challenge perturbation: {self.perturbation_id}"
            )
        if self.epochs <= 0:
            raise ValueError("challenge QAT epochs must be positive")
        if (
            self.batch_size <= 0
            or self.eval_batch_size <= 0
            or self.calibration_batch_size <= 0
        ):
            raise ValueError("challenge batch sizes must be positive")
        if self.num_workers < 0:
            raise ValueError("num_workers must be nonnegative")
        if self.adc_bits <= 1 or self.adc_clip <= 0 or self.tile_rows <= 0:
            raise ValueError("challenge ADC and tile controls must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("challenge optimizer controls are invalid")
        if self.seed_invariant_hardware:
            if self.hardware_evaluation_seeds != DETERMINISTIC_HARDWARE_SEEDS:
                raise ValueError(
                    "deterministic challenge reevaluation requires exactly one "
                    "predeclared hardware seed"
                )
        elif self.hardware_evaluation_seeds != STOCHASTIC_HARDWARE_SEEDS:
            raise ValueError(
                "stochastic challenge reevaluation requires five hardware seeds "
                "from the predeclared set"
            )
        if len(set(self.hardware_evaluation_seeds)) != len(
            self.hardware_evaluation_seeds
        ):
            raise ValueError("challenge hardware seeds must be unique")

    @property
    def learned(self) -> bool:
        return self.method_id == "noise_aware_qat"

    @property
    def seed_invariant_hardware(self) -> bool:
        return self.perturbation_id not in STOCHASTIC_NOISE_PROFILES


def effective_method_id(case: ChallengeVisionCase) -> str:
    return f"challenge_{case.method_id}__{case.perturbation_id}"


def _noise_arguments(perturbation_id: str) -> list[str]:
    profile = NOISE_PROFILES[perturbation_id]
    return [
        "--alpha",
        str(profile["alpha"]),
        "--ir-drop",
        str(profile["ir_drop"]),
        "--weight-programming-noise-std",
        str(profile["weight_programming_noise_std"]),
        "--adc-gain-mismatch-std",
        str(profile["adc_gain_mismatch_std"]),
        "--adc-offset-mismatch-std-lsb",
        str(profile["adc_offset_mismatch_std_lsb"]),
        "--adc-inl-std-lsb",
        str(profile["adc_inl_std_lsb"]),
        "--adc-read-noise-std-lsb",
        str(profile["adc_read_noise_std_lsb"]),
    ]


def build_source_stage(
    case: ChallengeVisionCase,
    *,
    root: Path,
) -> StageSpec:
    output_root = case.results_dir / "source"
    mode = "qat_finetune" if case.learned else "ptq_eval"
    source_batch_size = case.batch_size if case.learned else case.eval_batch_size
    command = [
        sys.executable,
        str(root / "scripts" / "run_imagenet_qat.py"),
        "--model-path",
        str(case.model_path),
        "--method-id",
        effective_method_id(case),
        "--train-root",
        str(case.train_root),
        "--train-label-file",
        str(case.train_label_file),
        "--val-root",
        str(case.val_root),
        "--val-label-file",
        str(case.val_label_file),
        "--mode",
        mode,
        "--backend",
        "aimc",
        "--aimc-datapath",
        "generic_tile",
        "--generic-implementation",
        "vectorized",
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
        "physical_partial_sum",
        "--tile-rows",
        str(case.tile_rows),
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
        "--batch-size",
        str(source_batch_size),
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
    command.extend(_noise_arguments(case.perturbation_id))
    if case.learned:
        command.extend(
            [
                "--epochs",
                str(case.epochs),
                "--validation-frequency",
                "0",
                "--training-amp-dtype",
                "bfloat16",
                "--training-module-mode",
                "eval",
                "--lr",
                str(case.learning_rate),
                "--optimizer",
                "adamw",
                "--weight-decay",
                str(case.weight_decay),
                "--lr-scheduler",
                "cosine",
            ]
        )
    return StageSpec(
        name="source",
        command=tuple(command),
        output_root=output_root,
    )


def _last_metric(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"expected at least one metric row: {path}")
    return rows[-1]


def validate_source_trace(
    trace_dir: Path,
    *,
    case: ChallengeVisionCase,
    required_mapped_mac_coverage: float,
) -> dict[str, object]:
    required = (
        "artifact_manifest.json",
        "config.json",
        "env.json",
        "model_state.pt",
        "dataset_manifest.json",
        "coverage_summary.json",
        "metrics.csv",
        "input_range_calibration_dataset_manifest.json",
        "range_calibration_dataset_manifest.json",
    )
    if case.learned:
        required += ("train_dataset_manifest.json",)
    missing = [name for name in required if not (trace_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"challenge source trace is missing files: {missing}")

    config = _read_json(trace_dir / "config.json")
    environment = _read_json(trace_dir / "env.json")
    validation_manifest = _read_json(trace_dir / "dataset_manifest.json")
    input_manifest = _read_json(
        trace_dir / "input_range_calibration_dataset_manifest.json"
    )
    range_manifest = _read_json(trace_dir / "range_calibration_dataset_manifest.json")
    coverage = _read_json(trace_dir / "coverage_summary.json")
    metrics = _last_metric(trace_dir / "metrics.csv")

    if config.get("method_id") != effective_method_id(case):
        raise ValueError("challenge source method_id does not match the case")
    if int(config.get("seed", -1)) != case.software_seed:
        raise ValueError("challenge source software seed does not match")
    if (
        config.get("data_protocol") != "formal_full"
        or config.get("formal_full_data") is not True
        or config.get("train_limit") is not None
        or config.get("val_limit") is not None
    ):
        raise ValueError("challenge source used a subset data protocol")
    if not environment.get("git_commit") or environment.get("git_dirty") is not False:
        raise ValueError("challenge source requires clean Git provenance")
    if int(config.get("calibration_batch_size_effective", -1)) != 32:
        raise ValueError("challenge calibration batch size must be 32")
    if (
        config.get("calibrate_adc_gain_shifts") is not True
        or config.get("range_calibration_adc_placement") != "physical_partial_sum"
    ):
        raise ValueError("challenge source did not calibrate the physical graph")

    for manifest in (input_manifest, range_manifest):
        if int(manifest.get("num_samples", -1)) != FORMAL_TRAIN_SAMPLES:
            raise ValueError(
                "challenge calibration must draw from all 1,281,167 "
                "declared training samples"
            )
    if case.learned:
        train_manifest = _read_json(trace_dir / "train_dataset_manifest.json")
        if int(train_manifest.get("num_samples", -1)) != FORMAL_TRAIN_SAMPLES:
            raise ValueError(
                "learned challenge mitigation must train on all 1,281,167 images"
            )

    validation_samples = int(validation_manifest.get("num_samples", -1))
    metric_samples = int(float(metrics.get("num_samples", -1)))
    if (
        validation_samples != FORMAL_VALIDATION_SAMPLES
        or metric_samples != FORMAL_VALIDATION_SAMPLES
    ):
        raise ValueError("challenge source must evaluate all 50,000 validation images")

    hardware = config.get("effective_hardware_config")
    if not isinstance(hardware, dict):
        raise ValueError("challenge source has no effective hardware contract")
    expected_hardware: dict[str, object] = {
        "backend": "aimc",
        "input_bits": 8,
        "weight_bits": 8,
        "weight_quantization_granularity": "channel",
        "weight_quantizer": "absmax_ste",
        "linear_input_granularity": "static",
        "adc_bits": case.adc_bits,
        "adc_mode": "fixed",
        "adc_rounding": "nearest",
        "adc_clip": case.adc_clip,
        "adc_step": None,
        "adc_hardware_k": None,
        "adc_range_model": "mapped",
        "adc_placement": "physical_partial_sum",
        "tile_rows": case.tile_rows,
        **NOISE_PROFILES[case.perturbation_id],
    }
    for field, expected in expected_hardware.items():
        if hardware.get(field) != expected:
            raise ValueError(f"challenge hardware contract mismatch: {field}")

    expected_mode = "qat_finetune" if case.learned else "ptq_eval"
    if config.get("mode") != expected_mode:
        raise ValueError("challenge source mode does not match the method")
    if case.learned and config.get("training_module_mode") != "eval":
        raise ValueError(
            "learned challenge mitigation must freeze BatchNorm and dropout state"
        )
    mapped_mac_coverage = float(coverage.get("mapped_mac_ratio", -1.0))
    if mapped_mac_coverage < required_mapped_mac_coverage:
        raise ValueError("challenge mapped MAC coverage is below minimum")
    return {
        "trace_dir": str(trace_dir),
        "learned": case.learned,
        "train_samples": FORMAL_TRAIN_SAMPLES if case.learned else None,
        "validation_samples": validation_samples,
        "mapped_mac_coverage": mapped_mac_coverage,
        "top1": float(metrics["top1"]),
    }


def find_valid_source_trace(
    output_root: Path,
    *,
    case: ChallengeVisionCase,
    required_mapped_mac_coverage: float,
) -> Path | None:
    if not output_root.is_dir():
        return None
    for candidate in sorted(output_root.iterdir(), reverse=True):
        if not candidate.is_dir():
            continue
        try:
            validate_source_trace(
                candidate,
                case=case,
                required_mapped_mac_coverage=required_mapped_mac_coverage,
            )
        except (FileNotFoundError, OSError, ValueError):
            continue
        return candidate
    return None


def build_reevaluation_stage(
    case: ChallengeVisionCase,
    *,
    source_run: Path,
    root: Path,
) -> StageSpec:
    output_root = case.results_dir / "reevaluation"
    seeds = ",".join(str(seed) for seed in case.hardware_evaluation_seeds)
    return StageSpec(
        name="reevaluation",
        output_root=output_root,
        command=(
            sys.executable,
            str(root / "scripts" / "reevaluate_imagenet_qat_checkpoint.py"),
            str(source_run),
            "--hardware-seeds",
            seeds,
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
        ),
    )


def execute_challenge_vision_case(
    case: ChallengeVisionCase,
    *,
    root: Path,
    required_mapped_mac_coverage: float,
) -> dict[str, object]:
    if not 0.0 < required_mapped_mac_coverage <= 1.0:
        raise ValueError("required mapped MAC coverage must lie in (0, 1]")
    case.results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = case.results_dir / "logs"
    source_stage = build_source_stage(case, root=root)
    source_trace = find_valid_source_trace(
        source_stage.output_root,
        case=case,
        required_mapped_mac_coverage=required_mapped_mac_coverage,
    )
    source_resumed = source_trace is not None
    if source_trace is None:
        _run_stage_command(
            source_stage.command,
            root=root,
            logs_dir=logs_dir,
            stage_name=source_stage.name,
        )
        source_trace = find_valid_source_trace(
            source_stage.output_root,
            case=case,
            required_mapped_mac_coverage=required_mapped_mac_coverage,
        )
    if source_trace is None:
        raise RuntimeError("challenge source returned without a valid full-data trace")
    source_summary = validate_source_trace(
        source_trace,
        case=case,
        required_mapped_mac_coverage=required_mapped_mac_coverage,
    )

    reevaluation_stage = build_reevaluation_stage(
        case,
        source_run=source_trace,
        root=root,
    )
    method_id = effective_method_id(case)
    reevaluation_trace = find_valid_reevaluation_trace(
        reevaluation_stage.output_root,
        source_run=source_trace,
        expected_method_id=method_id,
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
            source_run=source_trace,
            expected_method_id=method_id,
            expected_seed=case.software_seed,
            hardware_seeds=case.hardware_evaluation_seeds,
            required_mapped_mac_coverage=required_mapped_mac_coverage,
        )
    if reevaluation_trace is None:
        raise RuntimeError(
            "challenge reevaluation returned without the configured full-data "
            "hardware replay set"
        )
    reevaluation_summary = validate_reevaluation_trace(
        reevaluation_trace,
        source_run=source_trace,
        expected_method_id=method_id,
        expected_seed=case.software_seed,
        hardware_seeds=case.hardware_evaluation_seeds,
        required_mapped_mac_coverage=required_mapped_mac_coverage,
    )
    summary: dict[str, object] = {
        "schema_version": 1,
        "track": "challenge",
        "method_id": case.method_id,
        "effective_method_id": method_id,
        "perturbation_id": case.perturbation_id,
        "model_path": str(case.model_path),
        "software_seed": case.software_seed,
        "formal_train_samples": (FORMAL_TRAIN_SAMPLES if case.learned else None),
        "formal_validation_samples": FORMAL_VALIDATION_SAMPLES,
        "hardware_evaluation_seeds": list(case.hardware_evaluation_seeds),
        "source_resumed": source_resumed,
        "source": source_summary,
        "reevaluation_resumed": reevaluation_resumed,
        "reevaluation": reevaluation_summary,
    }
    _write_json(case.results_dir / "formal_case_summary.json", summary)
    return summary
