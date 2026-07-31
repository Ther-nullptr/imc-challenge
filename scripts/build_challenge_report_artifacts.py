#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
FORMAL_TRAIN_SAMPLES = 1_281_167
FORMAL_VALIDATION_SAMPLES = 50_000
SOFTWARE_SEED = 0
HARDWARE_SEED = 101
ACCURACY_MODELS = (
    ("ResNet-18", "CNN"),
    ("DeiT-Small", "ViT"),
)
METHODS = (
    "layer_output_qat",
    "vanilla_graph_qat",
    "raoq_g",
    "gec_qat",
)
CUBIC_ALPHAS = (0.0, 0.1, 0.2)
TRAINING_INITS = ("pretrained", "random")
DISTRIBUTION_MODELS = (
    ("ResNet-18", "CNN", ("resnet-18", "resnet18")),
    ("ResNet-50", "CNN", ("resnet-50", "resnet50")),
    ("DeiT-Small", "ViT", ("deit-small",)),
    ("Swin-Tiny", "ViT", ("swin-tiny",)),
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build audited full-data artifacts for the challenge report."
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "results/paper/formal/vision_summary.json",
    )
    parser.add_argument(
        "--distribution-runs",
        type=Path,
        default=ROOT / "results/challenge/runs",
    )
    parser.add_argument(
        "--sensitivity-runs",
        type=Path,
        default=ROOT / "results/challenge/runs/cubic_full",
    )
    parser.add_argument(
        "--training-runs",
        type=Path,
        default=ROOT / "results/challenge/runs/nonlinearity_aware_full",
    )
    parser.add_argument(
        "--evidence-output",
        type=Path,
        default=ROOT / "challenge/report_evidence.json",
    )
    parser.add_argument(
        "--tex-output",
        type=Path,
        default=ROOT / "report/challenge_results.tex",
    )
    return parser


def _read_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT.resolve()))
    except ValueError:
        return str(resolved)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _accuracy_cell_key(row: dict) -> tuple[str, str]:
    return str(row.get("model", "")), str(row.get("method_id", ""))


def _accuracy_model(model_id: str) -> tuple[str, str] | None:
    lower = model_id.lower()
    patterns = (
        ("ResNet-18", "CNN", ("resnet-18", "resnet18")),
        ("DeiT-Small", "ViT", ("deit-small",)),
    )
    for model, family, candidates in patterns:
        if any(candidate in lower for candidate in candidates):
            return model, family
    return None


def _validate_accuracy_rows(payload: dict) -> list[dict]:
    aggregates = payload.get("aggregates")
    _require(isinstance(aggregates, list), "accuracy summary has no aggregate rows")
    gates = payload.get("claim_gates")
    _require(isinstance(gates, dict), "accuracy summary has no claim gates")
    _require(
        gates.get("formal_matrix_complete") is True,
        "focused full-data accuracy matrix is incomplete",
    )

    expected = {
        (model, method) for model, _family in ACCURACY_MODELS for method in METHODS
    }
    by_cell: dict[tuple[str, str], dict] = {}
    for row in aggregates:
        _require(isinstance(row, dict), "accuracy aggregate row is not an object")
        key = _accuracy_cell_key(row)
        if key not in expected:
            raise ValueError(f"unexpected accuracy cell: {key[0]}::{key[1]}")
        if key in by_cell:
            raise ValueError(f"duplicate accuracy cell: {key[0]}::{key[1]}")
        by_cell[key] = row
    missing = expected - set(by_cell)
    _require(
        not missing,
        "missing accuracy cells: "
        + ", ".join(f"{model}::{method}" for model, method in sorted(missing)),
    )

    normalized = []
    for model, expected_family in ACCURACY_MODELS:
        for method in METHODS:
            row = by_cell[(model, method)]
            _require(
                row.get("family") == expected_family,
                f"{model}/{method} has the wrong architecture family",
            )
            _require(
                row.get("all_runs_full_validation") is True,
                f"{model}/{method} did not use full validation",
            )
            _require(
                row.get("all_runs_direct_hardware_evaluation") is True,
                f"{model}/{method} is not a direct hardware replay",
            )
            _require(
                row.get("all_runs_clean_git_provenance") is True,
                f"{model}/{method} has dirty or missing Git provenance",
            )
            _require(
                int(row.get("software_seed_count", -1)) == 1
                and str(row.get("software_seed_set", "")) == str(SOFTWARE_SEED),
                f"{model}/{method} does not use the locked single software seed",
            )
            _require(
                int(row.get("hardware_evaluation_count", -1)) == 1
                and str(row.get("hardware_seed_set", "")) == str(HARDWARE_SEED),
                f"{model}/{method} does not use one deterministic hardware replay",
            )
            _require(
                row.get("seed_requirement_met") is True
                and row.get("canonical_run_selection_ambiguous") is False,
                f"{model}/{method} has ambiguous run selection",
            )
            _require(
                row.get("aimc_datapath") == "generic_tile"
                and int(row.get("input_bits", -1)) == 8
                and int(row.get("weight_bits", -1)) == 8
                and int(row.get("adc_bits", -1)) == 6
                and int(row.get("tile_rows", -1)) == 128,
                f"{model}/{method} has a mismatched hardware contract",
            )
            coverage = (
                float(row.get("wrapped_module_ratio_min", -1.0)),
                float(row.get("wrapped_parameter_ratio_min", -1.0)),
                float(row.get("wrapped_mac_ratio_min", -1.0)),
            )
            _require(
                min(coverage) >= 1.0 - 1.0e-12,
                f"{model}/{method} is below complete mapped coverage",
            )
            _require(
                row.get("adc_telemetry_complete") is True,
                f"{model}/{method} has incomplete ADC telemetry",
            )
            top_layers = str(row.get("adc_top_saturated_layers", ""))
            _require(
                "__aggregate__" not in top_layers,
                f"{model}/{method} contains the aggregate ADC pseudo-layer",
            )
            _require(top_layers, f"{model}/{method} has no ADC layer telemetry")

            normalized.append(
                {
                    "model": model,
                    "family": expected_family,
                    "method_id": method,
                    "software_seed": SOFTWARE_SEED,
                    "hardware_seed": HARDWARE_SEED,
                    "full_precision_top1": float(row["base_full_precision_top1_mean"]),
                    "adapted_full_precision_top1": float(
                        row["adapted_full_precision_top1_mean"]
                    ),
                    "clean_quant_top1": float(row["adapted_clean_quant_top1_mean"]),
                    "hardware_top1": float(row["hardware_top1_mean"]),
                    "gap_to_full_precision_top1": float(
                        row["hardware_top1_gap_to_base_fp"]
                    ),
                    "adc_saturation_ratio": float(row["adc_saturation_ratio"]),
                    "conversion_weighted_layer_sqnr_db": float(
                        row["conversion_weighted_layer_sqnr_db"]
                    ),
                    "top_saturated_layers": top_layers,
                    "mapped_module_coverage": coverage[0],
                    "mapped_parameter_coverage": coverage[1],
                    "mapped_mac_coverage": coverage[2],
                    "source_runs": str(row["selected_run_names"]).split(";"),
                }
            )
    return normalized


def _distribution_model(model_id: str) -> tuple[str, str] | None:
    lower = model_id.lower()
    for model, family, patterns in DISTRIBUTION_MODELS:
        if any(pattern in lower for pattern in patterns):
            return model, family
    return None


def _finite_values(rows: list[dict[str, str]], field: str) -> list[float]:
    values = []
    for row in rows:
        raw = row.get(field, "")
        if raw in ("", None):
            continue
        value = float(raw)
        if math.isfinite(value):
            values.append(value)
    return values


def _median(rows: list[dict[str, str]], field: str) -> float | None:
    values = _finite_values(rows, field)
    return statistics.median(values) if values else None


def _median_derived(rows: list[dict[str, str]], derive) -> float | None:
    values = []
    for row in rows:
        try:
            value = float(derive(row))
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
        if math.isfinite(value):
            values.append(value)
    return statistics.median(values) if values else None


def _collect_distribution_profiles(root: Path) -> tuple[list[dict], list[dict]]:
    by_model: dict[str, dict] = {}
    source_records = []
    for manifest_path in sorted(root.rglob("distribution_manifest.json")):
        trace_dir = manifest_path.parent
        required_paths = {
            "manifest": manifest_path,
            "environment": trace_dir / "env.json",
            "artifact_manifest": trace_dir / "artifact_manifest.json",
            "weights": trace_dir / "weight_distributions.csv",
            "activations": trace_dir / "activation_distributions.csv",
        }
        if any(not path.is_file() for path in required_paths.values()):
            continue
        manifest = _read_json(manifest_path)
        resolved_model = _distribution_model(str(manifest.get("model_id", "")))
        if resolved_model is None:
            continue
        model, family = resolved_model
        if model in by_model:
            raise ValueError(f"duplicate distribution profile: {model}")
        environment = _read_json(required_paths["environment"])
        _require(
            manifest.get("track") == "challenge"
            and manifest.get("data_protocol") == "formal_full",
            f"{model} distribution profile is not formal challenge evidence",
        )
        _require(
            int(manifest.get("source_training_samples", -1)) == FORMAL_TRAIN_SAMPLES
            and int(manifest.get("num_calibration_samples", -1))
            == FORMAL_TRAIN_SAMPLES,
            f"{model} distribution profile did not use the complete training split",
        )
        _require(
            manifest.get("missing_activation_layers") in ([], ()),
            f"{model} distribution profile has missing activation layers",
        )
        _require(
            bool(environment.get("git_commit"))
            and environment.get("git_dirty") is False,
            f"{model} distribution profile has dirty or missing Git provenance",
        )

        weight_rows = _read_csv(required_paths["weights"])
        activation_rows = _read_csv(required_paths["activations"])
        weight_layers = {row.get("layer_name") for row in weight_rows}
        activation_layers = {row.get("layer_name") for row in activation_rows}
        _require(
            weight_layers
            and weight_layers == activation_layers
            and len(weight_layers)
            == int(manifest.get("weight_layer_count", -1))
            == int(manifest.get("activation_layer_count", -1)),
            f"{model} distribution layer sets do not match",
        )
        _require(
            all(row.get("tensor_kind") == "weight" for row in weight_rows)
            and all(
                row.get("tensor_kind") == "activation_input" for row in activation_rows
            ),
            f"{model} distribution tensor kinds are invalid",
        )

        profile = {
            "model": model,
            "family": family,
            "source_training_samples": FORMAL_TRAIN_SAMPLES,
            "weight_layer_count": len(weight_layers),
            "activation_layer_count": len(activation_layers),
            "weight_kurtosis_median": _median(weight_rows, "kurtosis"),
            "weight_tail_mass_3sigma_median": _median(weight_rows, "tail_mass_3sigma"),
            "activation_kurtosis_median": _median(activation_rows, "kurtosis"),
            "activation_absmax_median": _median(activation_rows, "absmax"),
            "activation_q99_9_abs_median": _median(activation_rows, "q99_9_abs"),
            "activation_zero_fraction_median": _median(
                activation_rows, "zero_fraction"
            ),
            "activation_active_fraction_median": _median_derived(
                activation_rows,
                lambda row: 1.0 - float(row["zero_fraction"]),
            ),
            "activation_q99_9_compression_median": _median_derived(
                activation_rows,
                lambda row: 1.0 - (float(row["q99_9_abs"]) / float(row["absmax"])) ** 2,
            ),
            "activation_exposure_compression_median": _median_derived(
                activation_rows,
                lambda row: (
                    (1.0 - float(row["zero_fraction"]))
                    * (1.0 - (float(row["q99_9_abs"]) / float(row["absmax"])) ** 2)
                ),
            ),
            "activation_top_1pct_energy_share_median": _median(
                activation_rows, "top_1pct_energy_share"
            ),
            "activation_channel_range_cv_median": _median(
                activation_rows, "channel_range_cv"
            ),
            "activation_token_range_cv_median": _median(
                activation_rows, "token_range_cv"
            ),
            "source_trace": _display_path(trace_dir),
            "git_commit": str(environment["git_commit"]),
        }
        by_model[model] = profile
        source_records.append(
            {
                "model": model,
                "manifest": _display_path(manifest_path),
                "manifest_sha256": _sha256(manifest_path),
                "weight_csv_sha256": _sha256(required_paths["weights"]),
                "activation_csv_sha256": _sha256(required_paths["activations"]),
            }
        )

    missing = [
        model
        for model, _family, _patterns in DISTRIBUTION_MODELS
        if model not in by_model
    ]
    _require(
        not missing,
        "missing complete distribution profiles: " + ", ".join(missing),
    )
    profiles = [by_model[model] for model, _family, _patterns in DISTRIBUTION_MODELS]
    source_records.sort(
        key=lambda record: next(
            index
            for index, (model, _family, _patterns) in enumerate(DISTRIBUTION_MODELS)
            if model == record["model"]
        )
    )
    return profiles, source_records


def _parse_alphas(value: object) -> tuple[float, ...]:
    if isinstance(value, list):
        return tuple(float(item) for item in value)
    return tuple(float(item.strip()) for item in str(value).split(",") if item.strip())


def _alpha_key(value: object) -> float:
    alpha = float(value)
    for expected in CUBIC_ALPHAS:
        if math.isclose(alpha, expected, rel_tol=0.0, abs_tol=1.0e-12):
            return expected
    raise ValueError(f"unexpected cubic alpha: {alpha}")


def _require_complete_operator_coverage(row: dict, *, context: str) -> int:
    quantizable = int(row.get("quantizable_modules", -1))
    wrapped = int(row.get("wrapped_modules", -1))
    unwrapped = int(row.get("unwrapped_modules", -1))
    ratio = float(row.get("wrapped_module_ratio", -1.0))
    _require(
        quantizable > 0
        and wrapped == quantizable
        and unwrapped == 0
        and math.isclose(ratio, 1.0, rel_tol=0.0, abs_tol=1.0e-12),
        f"{context} does not have 100% eligible operator coverage",
    )
    return quantizable


def _collect_cubic_sensitivity(root: Path) -> tuple[list[dict], list[dict]]:
    _require(root.is_dir(), f"missing cubic sensitivity root: {root}")
    by_model: dict[str, dict] = {}
    source_records = []
    for trace_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        required_paths = {
            "config": trace_dir / "config.json",
            "dataset": trace_dir / "dataset_manifest.json",
            "metrics": trace_dir / "metrics.csv",
            "drift": trace_dir / "layer_drift.csv",
            "environment": trace_dir / "env.json",
            "artifact_manifest": trace_dir / "artifact_manifest.json",
        }
        if not required_paths["config"].is_file():
            continue
        _require(
            all(path.is_file() for path in required_paths.values()),
            f"incomplete cubic sensitivity trace: {trace_dir}",
        )
        config = _read_json(required_paths["config"])
        resolved_model = _accuracy_model(str(config.get("model_path_resolved", "")))
        _require(
            resolved_model is not None,
            f"unknown cubic sensitivity model: {trace_dir}",
        )
        model, family = resolved_model
        _require(model not in by_model, f"duplicate cubic sensitivity run: {model}")
        environment = _read_json(required_paths["environment"])
        dataset = _read_json(required_paths["dataset"])
        _require(
            config.get("formal_full_data") is True
            and config.get("data_protocol") == "formal_full"
            and config.get("limit") is None
            and int(config.get("dataset_size", -1)) == FORMAL_VALIDATION_SAMPLES,
            f"{model} is not a formal full-data sensitivity run",
        )
        _require(
            _parse_alphas(config.get("alphas")) == CUBIC_ALPHAS
            and config.get("backend") == "aimc"
            and config.get("adc_bits") is None
            and config.get("compensate") is False
            and int(config.get("seed", -1)) == SOFTWARE_SEED,
            f"{model} has a mismatched cubic sensitivity contract",
        )
        _require(
            int(config.get("drift_batches", -1)) == 1
            and config.get("max_drift_layers") is None,
            f"{model} did not capture all layers on one drift batch",
        )
        _require(
            dataset.get("name") == "imagenet-val-full"
            and int(dataset.get("num_samples", -1)) == FORMAL_VALIDATION_SAMPLES,
            f"{model} sensitivity manifest is not complete validation",
        )
        _require(
            bool(environment.get("git_commit"))
            and environment.get("git_dirty") is False,
            f"{model} sensitivity run has dirty or missing Git provenance",
        )

        metric_rows = _read_csv(required_paths["metrics"])
        _require(
            len(metric_rows) == len(CUBIC_ALPHAS),
            f"{model} sensitivity run must have three alpha rows",
        )
        by_alpha: dict[float, dict[str, str]] = {}
        layer_count = -1
        for row in metric_rows:
            alpha = _alpha_key(row.get("alpha"))
            _require(
                alpha not in by_alpha,
                f"{model} has a duplicate alpha={alpha:g} metric",
            )
            _require(
                row.get("data_protocol") == "formal_full"
                and int(row.get("seed", -1)) == SOFTWARE_SEED
                and int(row.get("num_samples", -1)) == FORMAL_VALIDATION_SAMPLES,
                f"{model} alpha={alpha:g} is not complete validation",
            )
            current_layer_count = _require_complete_operator_coverage(
                row,
                context=f"{model} alpha={alpha:g}",
            )
            if layer_count < 0:
                layer_count = current_layer_count
            _require(
                current_layer_count == layer_count,
                f"{model} sensitivity coverage changes across alpha",
            )
            for field in ("loss", "top1", "top5"):
                _require(
                    math.isfinite(float(row[field])),
                    f"{model} alpha={alpha:g} has non-finite {field}",
                )
            by_alpha[alpha] = row
        _require(
            set(by_alpha) == set(CUBIC_ALPHAS),
            f"{model} sensitivity alpha grid is incomplete",
        )

        drift_rows = _read_csv(required_paths["drift"])
        drift_by_alpha: dict[float, list[dict[str, str]]] = {
            alpha: [] for alpha in CUBIC_ALPHAS
        }
        for row in drift_rows:
            drift_by_alpha[_alpha_key(row.get("alpha"))].append(row)
        reference_layers = [
            row.get("layer", "") for row in drift_by_alpha[CUBIC_ALPHAS[0]]
        ]
        _require(
            len(reference_layers) == layer_count
            and len(set(reference_layers)) == layer_count,
            f"{model} drift layer set does not match operator coverage",
        )

        alpha_results = []
        drift_curves: dict[str, list[dict]] = {}
        baseline_top1 = float(by_alpha[0.0]["top1"])
        for alpha in CUBIC_ALPHAS:
            rows = drift_by_alpha[alpha]
            _require(
                [row.get("layer", "") for row in rows] == reference_layers,
                f"{model} drift layer order changes at alpha={alpha:g}",
            )
            cumulative_values = [float(row["cumulative_mse"]) for row in rows]
            _require(
                all(
                    math.isfinite(value) and value >= 0.0 for value in cumulative_values
                )
                and all(
                    current >= previous
                    for previous, current in zip(
                        cumulative_values, cumulative_values[1:]
                    )
                ),
                f"{model} alpha={alpha:g} has invalid cumulative drift",
            )
            curve = []
            for index, row in enumerate(rows, start=1):
                values = {
                    field: float(row[field])
                    for field in ("mae", "mse", "cosine", "cumulative_mse")
                }
                _require(
                    all(math.isfinite(value) for value in values.values()),
                    f"{model} alpha={alpha:g} has non-finite layer drift",
                )
                curve.append(
                    {
                        "layer_index": index,
                        "layer": str(row["layer"]),
                        **values,
                    }
                )
            drift_curves[f"{alpha:.1f}"] = curve
            metric = by_alpha[alpha]
            top1 = float(metric["top1"])
            ranked = sorted(
                curve,
                key=lambda item: float(item["mse"]),
                reverse=True,
            )
            alpha_results.append(
                {
                    "alpha": alpha,
                    "top1": top1,
                    "top5": float(metric["top5"]),
                    "loss": float(metric["loss"]),
                    "top1_drop_from_alpha_0": baseline_top1 - top1,
                    "final_cumulative_mse": cumulative_values[-1],
                    "final_layer_cosine": float(curve[-1]["cosine"]),
                    "most_drifted_layers": [
                        {
                            "layer": str(item["layer"]),
                            "mse": float(item["mse"]),
                        }
                        for item in ranked[:3]
                    ],
                }
            )
        profile = {
            "model": model,
            "family": family,
            "software_seed": SOFTWARE_SEED,
            "validation_samples": FORMAL_VALIDATION_SAMPLES,
            "mapped_operator_coverage": 1.0,
            "layer_count": layer_count,
            "alpha_results": alpha_results,
            "drift_curves": drift_curves,
            "source_trace": _display_path(trace_dir),
            "git_commit": str(environment["git_commit"]),
        }
        by_model[model] = profile
        source_records.append(
            {
                "model": model,
                "trace": _display_path(trace_dir),
                "config_sha256": _sha256(required_paths["config"]),
                "metrics_sha256": _sha256(required_paths["metrics"]),
                "layer_drift_sha256": _sha256(required_paths["drift"]),
                "dataset_manifest_sha256": _sha256(required_paths["dataset"]),
            }
        )

    missing = [model for model, _family in ACCURACY_MODELS if model not in by_model]
    _require(
        not missing,
        "missing cubic sensitivity runs: " + ", ".join(missing),
    )
    profiles = [by_model[model] for model, _family in ACCURACY_MODELS]
    source_records.sort(
        key=lambda record: next(
            index
            for index, (model, _family) in enumerate(ACCURACY_MODELS)
            if model == record["model"]
        )
    )
    return profiles, source_records


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise ValueError(f"invalid boolean value: {value!r}")


def _collect_nonlinearity_training(root: Path) -> tuple[list[dict], list[dict]]:
    _require(root.is_dir(), f"missing nonlinearity-aware training root: {root}")
    by_cell: dict[tuple[str, str], dict] = {}
    source_records = []
    for trace_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        required_paths = {
            "config": trace_dir / "config.json",
            "train_manifest": trace_dir / "train_dataset_manifest.json",
            "validation_manifest": trace_dir / "validation_dataset_manifest.json",
            "metrics": trace_dir / "metrics.csv",
            "curve": trace_dir / "training_curve.csv",
            "environment": trace_dir / "env.json",
            "artifact_manifest": trace_dir / "artifact_manifest.json",
        }
        if not required_paths["config"].is_file():
            continue
        _require(
            all(path.is_file() for path in required_paths.values()),
            f"incomplete nonlinearity-aware training trace: {trace_dir}",
        )
        config = _read_json(required_paths["config"])
        resolved_model = _accuracy_model(str(config.get("model_path_resolved", "")))
        _require(
            resolved_model is not None,
            f"unknown nonlinearity-aware model: {trace_dir}",
        )
        model, family = resolved_model
        init = str(config.get("init", ""))
        key = (model, init)
        _require(init in TRAINING_INITS, f"{model} has unsupported init={init}")
        _require(
            key not in by_cell,
            f"duplicate nonlinearity-aware training run: {model}/{init}",
        )
        environment = _read_json(required_paths["environment"])
        train_manifest = _read_json(required_paths["train_manifest"])
        validation_manifest = _read_json(required_paths["validation_manifest"])
        _require(
            config.get("formal_full_data") is True
            and config.get("data_protocol") == "formal_full"
            and config.get("train_limit") is None
            and config.get("val_limit") is None
            and int(config.get("train_dataset_size", -1)) == FORMAL_TRAIN_SAMPLES
            and int(config.get("validation_dataset_size", -1))
            == FORMAL_VALIDATION_SAMPLES,
            f"{model}/{init} is not formal full-data training",
        )
        _require(
            config.get("mode") == "aware"
            and math.isclose(
                float(config.get("alpha", math.nan)),
                0.1,
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
            and int(config.get("epochs", -1)) == 1
            and int(config.get("seed", -1)) == SOFTWARE_SEED,
            f"{model}/{init} has a mismatched training contract",
        )
        expected_module_mode = "eval" if init == "pretrained" else "train"
        _require(
            config.get("training_module_mode") == expected_module_mode,
            f"{model}/{init} has a mismatched training module mode",
        )
        _require(
            _as_bool(config.get("clean_teacher")) == (init == "pretrained"),
            f"{model}/{init} has the wrong clean-teacher contract",
        )
        layer_count = _require_complete_operator_coverage(
            config,
            context=f"{model}/{init} config",
        )
        _require(
            train_manifest.get("name") == "imagenet-train-full"
            and int(train_manifest.get("num_samples", -1)) == FORMAL_TRAIN_SAMPLES
            and validation_manifest.get("name") == "imagenet-validation-full"
            and int(validation_manifest.get("num_samples", -1))
            == FORMAL_VALIDATION_SAMPLES,
            f"{model}/{init} has incomplete dataset manifests",
        )
        _require(
            bool(environment.get("git_commit"))
            and environment.get("git_dirty") is False,
            f"{model}/{init} has dirty or missing Git provenance",
        )

        metrics = _read_csv(required_paths["metrics"])
        _require(
            len(metrics) == 2,
            f"{model}/{init} must report clean and hardware evaluation",
        )
        by_path: dict[str, dict[str, str]] = {}
        for row in metrics:
            path = str(row.get("evaluation_path", ""))
            _require(
                path in {"clean", "hardware"} and path not in by_path,
                f"{model}/{init} has invalid evaluation paths",
            )
            expected_alpha = 0.0 if path == "clean" else 0.1
            _require(
                math.isclose(
                    float(row.get("alpha", math.nan)),
                    expected_alpha,
                    rel_tol=0.0,
                    abs_tol=1.0e-12,
                )
                and row.get("data_protocol") == "formal_full"
                and int(row.get("num_samples", -1)) == FORMAL_VALIDATION_SAMPLES
                and int(row.get("train_samples_per_epoch", -1)) == FORMAL_TRAIN_SAMPLES
                and int(row.get("train_samples_seen", -1)) == FORMAL_TRAIN_SAMPLES
                and int(row.get("epochs", -1)) == 1,
                f"{model}/{init} {path} row is not full-data evidence",
            )
            _require(
                _require_complete_operator_coverage(
                    row,
                    context=f"{model}/{init} {path}",
                )
                == layer_count,
                f"{model}/{init} coverage changes at evaluation",
            )
            for field in ("loss", "top1", "top5", "train_loss"):
                _require(
                    math.isfinite(float(row[field])),
                    f"{model}/{init} has non-finite {field}",
                )
            by_path[path] = row
        _require(
            set(by_path) == {"clean", "hardware"},
            f"{model}/{init} evaluation pair is incomplete",
        )

        curve = _read_csv(required_paths["curve"])
        _require(curve, f"{model}/{init} has no training curve")
        final_curve = curve[-1]
        _require(
            all(
                math.isclose(
                    float(row.get("alpha", math.nan)),
                    0.1,
                    rel_tol=0.0,
                    abs_tol=1.0e-12,
                )
                for row in curve
            )
            and int(final_curve.get("samples_seen", -1)) == FORMAL_TRAIN_SAMPLES,
            f"{model}/{init} did not finish target-alpha training",
        )
        training_curve = []
        previous_samples = -1
        for row in curve:
            samples_seen = int(row["samples_seen"])
            _require(
                previous_samples < samples_seen <= FORMAL_TRAIN_SAMPLES,
                f"{model}/{init} has a non-monotonic training curve",
            )
            values = {
                field: float(row[field])
                for field in (
                    "batch_loss",
                    "batch_ce_loss",
                    "batch_consistency_loss",
                    "running_train_loss",
                    "learning_rate",
                )
            }
            _require(
                all(math.isfinite(value) for value in values.values()),
                f"{model}/{init} has non-finite training-curve values",
            )
            training_curve.append(
                {
                    "global_step": int(row["global_step"]),
                    "samples_seen": samples_seen,
                    **values,
                }
            )
            previous_samples = samples_seen
        result = {
            "model": model,
            "family": family,
            "init": init,
            "mode": "aware",
            "training_module_mode": expected_module_mode,
            "software_seed": SOFTWARE_SEED,
            "epochs": 1,
            "training_samples": FORMAL_TRAIN_SAMPLES,
            "validation_samples": FORMAL_VALIDATION_SAMPLES,
            "clean_teacher": init == "pretrained",
            "mapped_operator_coverage": 1.0,
            "clean_top1": float(by_path["clean"]["top1"]),
            "clean_top5": float(by_path["clean"]["top5"]),
            "hardware_top1": float(by_path["hardware"]["top1"]),
            "hardware_top5": float(by_path["hardware"]["top5"]),
            "train_loss": float(by_path["hardware"]["train_loss"]),
            "training_curve": training_curve,
            "source_trace": _display_path(trace_dir),
            "git_commit": str(environment["git_commit"]),
        }
        by_cell[key] = result
        source_records.append(
            {
                "model": model,
                "init": init,
                "trace": _display_path(trace_dir),
                "config_sha256": _sha256(required_paths["config"]),
                "metrics_sha256": _sha256(required_paths["metrics"]),
                "training_curve_sha256": _sha256(required_paths["curve"]),
                "train_manifest_sha256": _sha256(required_paths["train_manifest"]),
                "validation_manifest_sha256": _sha256(
                    required_paths["validation_manifest"]
                ),
            }
        )

    expected = {
        (model, init) for model, _family in ACCURACY_MODELS for init in TRAINING_INITS
    }
    missing = expected - set(by_cell)
    _require(
        not missing,
        "missing nonlinearity-aware training: "
        + ", ".join(f"{model}/{init}" for model, init in sorted(missing)),
    )
    results = [
        by_cell[(model, init)]
        for model, _family in ACCURACY_MODELS
        for init in TRAINING_INITS
    ]
    source_records.sort(
        key=lambda record: (
            next(
                index
                for index, (model, _family) in enumerate(ACCURACY_MODELS)
                if model == record["model"]
            ),
            TRAINING_INITS.index(str(record["init"])),
        )
    )
    return results, source_records


def build_evidence(
    summary_path: Path,
    distribution_root: Path,
    sensitivity_root: Path,
    training_root: Path,
) -> dict:
    summary_path = summary_path.resolve()
    distribution_root = distribution_root.resolve()
    sensitivity_root = sensitivity_root.resolve()
    training_root = training_root.resolve()
    accuracy = _validate_accuracy_rows(_read_json(summary_path))
    distributions, distribution_sources = _collect_distribution_profiles(
        distribution_root
    )
    sensitivity, sensitivity_sources = _collect_cubic_sensitivity(sensitivity_root)
    training, training_sources = _collect_nonlinearity_training(training_root)
    indexed = {(row["model"], row["method_id"]): row for row in accuracy}
    sensitivity_index = {row["model"]: row for row in sensitivity}
    training_index = {(row["model"], row["init"]): row for row in training}
    graph_gain = {
        model: (
            indexed[(model, "vanilla_graph_qat")]["hardware_top1"]
            - indexed[(model, "layer_output_qat")]["hardware_top1"]
        )
        for model, _family in ACCURACY_MODELS
    }
    gec_gain = {
        model: (
            indexed[(model, "gec_qat")]["hardware_top1"]
            - indexed[(model, "vanilla_graph_qat")]["hardware_top1"]
        )
        for model, _family in ACCURACY_MODELS
    }
    graph_gap = {
        model: indexed[(model, "vanilla_graph_qat")]["gap_to_full_precision_top1"]
        for model, _family in ACCURACY_MODELS
    }
    nat_gain = {}
    nat_gap_to_full_precision = {}
    scratch_gap = {}
    for model, _family in ACCURACY_MODELS:
        raw_alpha_point = next(
            row
            for row in sensitivity_index[model]["alpha_results"]
            if math.isclose(float(row["alpha"]), 0.1)
        )
        nat_gain[model] = (
            training_index[(model, "pretrained")]["hardware_top1"]
            - raw_alpha_point["top1"]
        )
        full_precision_point = next(
            row
            for row in sensitivity_index[model]["alpha_results"]
            if math.isclose(float(row["alpha"]), 0.0)
        )
        nat_gap_to_full_precision[model] = (
            full_precision_point["top1"]
            - training_index[(model, "pretrained")]["hardware_top1"]
        )
        scratch_gap[model] = (
            training_index[(model, "pretrained")]["hardware_top1"]
            - training_index[(model, "random")]["hardware_top1"]
        )
    return {
        "schema_version": 2,
        "evidence_scope": "competition_report_full_data_single_seed",
        "sources": {
            "accuracy_summary": {
                "path": _display_path(summary_path),
                "sha256": _sha256(summary_path),
            },
            "distribution_profiles": distribution_sources,
            "cubic_sensitivity": sensitivity_sources,
            "nonlinearity_aware_training": training_sources,
        },
        "nonlinearity_contract": {
            "placement": "eligible Conv2d/Linear activation input",
            "response": "s * (alpha * (x/s)^3 + (1-alpha) * x/s)",
            "alphas": list(CUBIC_ALPHAS),
            "granularity": "tensor",
            "mapped_operator_coverage": 1.0,
            "protected_layers": False,
            "inverse_compensation": False,
        },
        "hardware_contract": {
            "backend": "AIMC",
            "datapath": "generic_tile",
            "input_bits": 8,
            "weight_bits": 8,
            "adc_precision_label": "low-bit ADCs",
            "evaluated_adc_bits": 6,
            "physical_tile_rows": 128,
            "adc_rounding": "nearest",
            "adc_range": "training-calibrated mapped range",
            "mapped_operator_coverage": 1.0,
            "mapped_mac_coverage": 1.0,
            "protected_layers": False,
            "mixed_adc_precision": False,
            "inverse_compensation": False,
        },
        "data_contract": {
            "training_samples": FORMAL_TRAIN_SAMPLES,
            "validation_samples": FORMAL_VALIDATION_SAMPLES,
            "software_seeds": [SOFTWARE_SEED],
            "hardware_replay_seeds": [HARDWARE_SEED],
            "hardware_graph_is_deterministic": True,
        },
        "accuracy_results": accuracy,
        "cubic_sensitivity": sensitivity,
        "nonlinearity_aware_training": training,
        "distribution_profiles": distributions,
        "derived_results": {
            "graph_gain_over_output_top1": graph_gain,
            "gec_gain_over_graph_top1": gec_gain,
            "graph_gap_to_full_precision_top1": graph_gap,
            "nat_gain_over_raw_alpha_0_1_top1": nat_gain,
            "nat_gap_to_full_precision_top1": nat_gap_to_full_precision,
            "scratch_gap_to_pretrained_hardware_top1": scratch_gap,
        },
        "validation": {
            "accuracy_cell_count": len(accuracy),
            "distribution_profile_count": len(distributions),
            "cubic_sensitivity_model_count": len(sensitivity),
            "nonlinearity_training_cell_count": len(training),
            "all_full_training": True,
            "all_full_validation": True,
            "all_mapped_operator_coverage": all(
                row["mapped_module_coverage"] == 1.0 for row in accuracy
            ),
            "all_mapped_mac_coverage": all(
                row["mapped_mac_coverage"] == 1.0 for row in accuracy
            ),
            "single_software_seed_no_significance_claim": True,
            "aggregate_adc_pseudo_layer_excluded": True,
        },
    }


def _format(value: float | None, digits: int = 3) -> str:
    return "--" if value is None else f"{value:.{digits}f}"


def render_tex(evidence: dict) -> str:
    accuracy = {
        (row["model"], row["method_id"]): row for row in evidence["accuracy_results"]
    }
    sensitivity = {row["model"]: row for row in evidence["cubic_sensitivity"]}
    training = {
        (row["model"], row["init"]): row
        for row in evidence["nonlinearity_aware_training"]
    }
    distributions = {row["model"]: row for row in evidence["distribution_profiles"]}
    lines = [
        "% Generated by scripts/build_challenge_report_artifacts.py.",
        "% Do not edit numeric values by hand.",
    ]
    model_prefixes = {"ResNet-18": "RN", "DeiT-Small": "DS"}
    method_names = {
        "layer_output_qat": "Output",
        "vanilla_graph_qat": "Graph",
        "raoq_g": "Raoq",
        "gec_qat": "GEC",
    }
    for model, prefix in model_prefixes.items():
        first = accuracy[(model, METHODS[0])]
        lines.append(
            f"\\def\\{prefix}FPTopOne{{{_format(first['full_precision_top1'])}}}"
        )
        for method in METHODS:
            row = accuracy[(model, method)]
            method_name = method_names[method]
            lines.extend(
                (
                    f"\\def\\{prefix}{method_name}TopOne"
                    f"{{{_format(row['hardware_top1'])}}}",
                    f"\\def\\{prefix}{method_name}Gap"
                    f"{{{_format(row['gap_to_full_precision_top1'])}}}",
                    f"\\def\\{prefix}{method_name}SatPct"
                    f"{{{_format(100.0 * row['adc_saturation_ratio'], 5)}}}",
                    f"\\def\\{prefix}{method_name}Sqnr"
                    f"{{{_format(row['conversion_weighted_layer_sqnr_db'], 2)}}}",
                )
            )
        lines.append(
            f"\\def\\{prefix}AccuracyCoordinates"
            f"{{(FP,{_format(first['full_precision_top1'])}) "
            f"(Output-QAT,{_format(accuracy[(model, 'layer_output_qat')]['hardware_top1'])}) "
            f"(Graph-QAT,{_format(accuracy[(model, 'vanilla_graph_qat')]['hardware_top1'])}) "
            f"(GEC-QAT,{_format(accuracy[(model, 'gec_qat')]['hardware_top1'])})}}"
        )
        lines.append(
            f"\\def\\{prefix}SaturationCoordinates"
            f"{{(Output-QAT,{_format(100.0 * accuracy[(model, 'layer_output_qat')]['adc_saturation_ratio'], 5)}) "
            f"(Graph-QAT,{_format(100.0 * accuracy[(model, 'vanilla_graph_qat')]['adc_saturation_ratio'], 5)}) "
            f"(GEC-QAT,{_format(100.0 * accuracy[(model, 'gec_qat')]['adc_saturation_ratio'], 5)}) "
            f"(RAOQ-G,{_format(100.0 * accuracy[(model, 'raoq_g')]['adc_saturation_ratio'], 5)})}}"
        )
        cubic_points = {
            float(row["alpha"]): row for row in sensitivity[model]["alpha_results"]
        }
        lines.extend(
            (
                f"\\def\\{prefix}CubicCoordinates"
                "{"
                + " ".join(
                    f"({alpha:.1f},{_format(cubic_points[alpha]['top1'])})"
                    for alpha in CUBIC_ALPHAS
                )
                + "}",
                f"\\def\\{prefix}CubicAlphaZeroTopOne"
                f"{{{_format(cubic_points[0.0]['top1'])}}}",
                f"\\def\\{prefix}CubicAlphaOneTopOne"
                f"{{{_format(cubic_points[0.1]['top1'])}}}",
                f"\\def\\{prefix}CubicAlphaTwoTopOne"
                f"{{{_format(cubic_points[0.2]['top1'])}}}",
                f"\\def\\{prefix}CubicAlphaZeroTopFive"
                f"{{{_format(cubic_points[0.0]['top5'])}}}",
                f"\\def\\{prefix}CubicAlphaOneTopFive"
                f"{{{_format(cubic_points[0.1]['top5'])}}}",
                f"\\def\\{prefix}CubicAlphaTwoTopFive"
                f"{{{_format(cubic_points[0.2]['top5'])}}}",
                f"\\def\\{prefix}CubicAlphaZeroLoss"
                f"{{{_format(cubic_points[0.0]['loss'])}}}",
                f"\\def\\{prefix}CubicAlphaOneLoss"
                f"{{{_format(cubic_points[0.1]['loss'])}}}",
                f"\\def\\{prefix}CubicAlphaTwoLoss"
                f"{{{_format(cubic_points[0.2]['loss'])}}}",
                f"\\def\\{prefix}CubicAlphaOneFinalMSE"
                f"{{{_format(cubic_points[0.1]['final_cumulative_mse'], 4)}}}",
                f"\\def\\{prefix}CubicAlphaOneFinalCosine"
                f"{{{_format(cubic_points[0.1]['final_layer_cosine'], 4)}}}",
                f"\\def\\{prefix}CubicAlphaTwoFinalMSE"
                f"{{{_format(cubic_points[0.2]['final_cumulative_mse'], 4)}}}",
                f"\\def\\{prefix}CubicAlphaTwoFinalCosine"
                f"{{{_format(cubic_points[0.2]['final_layer_cosine'], 4)}}}",
                f"\\def\\{prefix}CubicAlphaOneDrop"
                f"{{{_format(cubic_points[0.1]['top1_drop_from_alpha_0'])}}}",
                f"\\def\\{prefix}CubicAlphaTwoDrop"
                f"{{{_format(cubic_points[0.2]['top1_drop_from_alpha_0'])}}}",
            )
        )
        for alpha, alpha_name in ((0.1, "One"), (0.2, "Two")):
            curve = sensitivity[model]["drift_curves"][f"{alpha:.1f}"]
            lines.append(
                f"\\def\\{prefix}DriftAlpha{alpha_name}Coordinates"
                "{"
                + " ".join(
                    f"({int(row['layer_index'])},"
                    f"{_format(float(row['cumulative_mse']), 8)})"
                    for row in curve
                )
                + "}"
            )
        pretrained = training[(model, "pretrained")]
        scratch = training[(model, "random")]
        lines.extend(
            (
                f"\\def\\{prefix}PretrainedNATClean"
                f"{{{_format(pretrained['clean_top1'])}}}",
                f"\\def\\{prefix}PretrainedNATHardware"
                f"{{{_format(pretrained['hardware_top1'])}}}",
                f"\\def\\{prefix}PretrainedNATCleanTopFive"
                f"{{{_format(pretrained['clean_top5'])}}}",
                f"\\def\\{prefix}PretrainedNATHardwareTopFive"
                f"{{{_format(pretrained['hardware_top5'])}}}",
                f"\\def\\{prefix}PretrainedNATTrainLoss"
                f"{{{_format(pretrained['train_loss'])}}}",
                f"\\def\\{prefix}ScratchNATClean{{{_format(scratch['clean_top1'])}}}",
                f"\\def\\{prefix}ScratchNATHardware"
                f"{{{_format(scratch['hardware_top1'])}}}",
                f"\\def\\{prefix}ScratchNATCleanTopFive"
                f"{{{_format(scratch['clean_top5'])}}}",
                f"\\def\\{prefix}ScratchNATHardwareTopFive"
                f"{{{_format(scratch['hardware_top5'])}}}",
                f"\\def\\{prefix}ScratchNATTrainLoss"
                f"{{{_format(scratch['train_loss'])}}}",
                f"\\def\\{prefix}PretrainedNATTrainCoordinates"
                "{"
                + " ".join(
                    f"({_format(float(row['samples_seen']) / 1_000_000.0, 6)},"
                    f"{_format(float(row['running_train_loss']), 6)})"
                    for row in pretrained["training_curve"]
                )
                + "}",
                f"\\def\\{prefix}ScratchNATTrainCoordinates"
                "{"
                + " ".join(
                    f"({_format(float(row['samples_seen']) / 1_000_000.0, 6)},"
                    f"{_format(float(row['running_train_loss']), 6)})"
                    for row in scratch["training_curve"]
                )
                + "}",
                f"\\def\\{prefix}NATGain"
                f"{{{_format(evidence['derived_results']['nat_gain_over_raw_alpha_0_1_top1'][model])}}}",
                f"\\def\\{prefix}NATGapToFP"
                f"{{{_format(evidence['derived_results']['nat_gap_to_full_precision_top1'][model])}}}",
            )
        )

    distribution_prefixes = {
        "ResNet-18": "DistRN",
        "ResNet-50": "DistRF",
        "DeiT-Small": "DistDS",
        "Swin-Tiny": "DistSW",
    }
    for model, prefix in distribution_prefixes.items():
        row = distributions[model]
        lines.extend(
            (
                f"\\def\\{prefix}Layers{{{row['weight_layer_count']}}}",
                f"\\def\\{prefix}WeightKurtosis"
                f"{{{_format(row['weight_kurtosis_median'], 2)}}}",
                f"\\def\\{prefix}ActivationKurtosis"
                f"{{{_format(row['activation_kurtosis_median'], 2)}}}",
                f"\\def\\{prefix}ActivationAbsmax"
                f"{{{_format(row['activation_absmax_median'], 2)}}}",
                f"\\def\\{prefix}ActivationQNineNineNine"
                f"{{{_format(row['activation_q99_9_abs_median'], 2)}}}",
                f"\\def\\{prefix}ActivationSparsityPct"
                f"{{{_format(100.0 * row['activation_zero_fraction_median'], 1)}}}",
                f"\\def\\{prefix}ActivationActivePct"
                f"{{{_format(100.0 * row['activation_active_fraction_median'], 1)}}}",
                f"\\def\\{prefix}ActivationCompressionPct"
                f"{{{_format(100.0 * row['activation_q99_9_compression_median'], 1)}}}",
                f"\\def\\{prefix}ActivationExposureCompressionPct"
                f"{{{_format(100.0 * row['activation_exposure_compression_median'], 1)}}}",
                f"\\def\\{prefix}ActivationTopEnergyPct"
                f"{{{_format(100.0 * row['activation_top_1pct_energy_share_median'], 1)}}}",
                f"\\def\\{prefix}ChannelCV"
                f"{{{_format(row['activation_channel_range_cv_median'], 3)}}}",
                f"\\def\\{prefix}TokenCV"
                f"{{{_format(row['activation_token_range_cv_median'], 3)}}}",
            )
        )
    lines.append("")
    return "\n".join(lines)


def write_artifacts(evidence: dict, evidence_path: Path, tex_path: Path) -> None:
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tex_path.write_text(render_tex(evidence), encoding="utf-8")


def main() -> None:
    args = build_argparser().parse_args()
    evidence = build_evidence(
        args.summary,
        args.distribution_runs,
        args.sensitivity_runs,
        args.training_runs,
    )
    write_artifacts(evidence, args.evidence_output, args.tex_output)
    print(
        {
            "accuracy_cells": len(evidence["accuracy_results"]),
            "distribution_profiles": len(evidence["distribution_profiles"]),
            "cubic_sensitivity_models": len(evidence["cubic_sensitivity"]),
            "nonlinearity_training_cells": len(evidence["nonlinearity_aware_training"]),
            "evidence_output": str(args.evidence_output),
            "tex_output": str(args.tex_output),
        }
    )


if __name__ == "__main__":
    main()
