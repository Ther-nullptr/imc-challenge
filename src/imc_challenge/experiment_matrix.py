from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


_REQUIRED_MATRIX_FIELDS = {
    "schema_version",
    "matrix_id",
    "track",
    "results_root",
    "evidence_stage",
    "evidence_scope",
    "script",
    "base",
    "axes",
}


def canonical_json(payload: Mapping[str, object]) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def deterministic_run_key(row: Mapping[str, object]) -> str:
    payload = {key: value for key, value in row.items() if key != "run_key"}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:16]


def load_matrix(path: str | Path) -> dict[str, object]:
    matrix_path = Path(path)
    payload = json.loads(matrix_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Experiment matrix must be a JSON object: {matrix_path}")
    return payload


def _axis_values(axes: Mapping[str, object], axis_name: str) -> list[object]:
    values = axes[axis_name]
    if (
        not isinstance(values, Sequence)
        or isinstance(values, (str, bytes, bytearray))
        or not values
    ):
        raise ValueError(f"Axis {axis_name!r} must be a non-empty JSON array")
    return list(values)


def _validate_matrix_shape(matrix: Mapping[str, object]) -> None:
    missing = sorted(_REQUIRED_MATRIX_FIELDS - matrix.keys())
    if missing:
        raise ValueError(f"Experiment matrix is missing fields: {', '.join(missing)}")
    if matrix["track"] not in {"challenge", "paper"}:
        raise ValueError("Matrix track must be 'challenge' or 'paper'")
    if not isinstance(matrix["base"], Mapping):
        raise ValueError("Matrix base must be a JSON object")
    if not isinstance(matrix["axes"], Mapping):
        raise ValueError("Matrix axes must be a JSON object")


def _is_enabled(value: object) -> bool:
    return value not in (None, False, "", (), [], {})


def validate_row(row: Mapping[str, object]) -> None:
    track = row.get("track")
    if track not in {"challenge", "paper"}:
        raise ValueError("Experiment row must declare track=challenge or track=paper")

    task = str(row.get("task", "")).lower()
    protected = _is_enabled(row.get("protect_layer_patterns"))
    mixed_adc = _is_enabled(row.get("adc_bits_by_layer"))
    compensated = bool(
        row.get("compensate", False) or row.get("inverse_compensation", False)
    )

    if track == "paper":
        if row.get("backend") == "dimc":
            raise ValueError("Paper rows cannot use the DIMC backend")
        if "llm" in task:
            raise ValueError("Paper rows cannot use an LLM task")
        if row.get("aimc_datapath") != "generic_tile":
            raise ValueError("Paper rows must use the generic tiled AIMC graph")
        if mixed_adc:
            raise ValueError("Paper rows require one uniform ADC width per run")
        if protected:
            raise ValueError("Paper rows cannot use protected layer patterns")
        if compensated:
            raise ValueError("Paper rows cannot use inverse compensation")

    if track == "challenge" and (protected or mixed_adc or compensated):
        if row.get("evidence_scope") != "diagnostic":
            raise ValueError(
                "Adaptive challenge bypasses are permitted only as diagnostic evidence"
            )

    is_formal_distribution = (
        row.get("evidence_stage") == "formal"
        and task == "imagenet_distribution_profile"
    )
    if is_formal_distribution:
        if row.get("calibration_limit") is not None:
            raise ValueError(
                "Formal distribution rows require the complete training split"
            )
        if row.get("formal_full_data") is not True:
            raise ValueError("Formal distribution rows must set formal_full_data=true")
        return

    is_formal_vision = row.get("evidence_stage") == "formal" and (
        "vision" in task or "imagenet" in task
    )
    if not is_formal_vision:
        return

    if row.get("train_limit") is not None:
        raise ValueError("Formal vision rows require complete training data")
    if row.get("val_limit") is not None:
        raise ValueError("Formal vision rows require complete validation data")
    if row.get("formal_full_data") is not True:
        raise ValueError("Formal vision rows must set formal_full_data=true")
    if row.get("adc_mode") != "fixed":
        raise ValueError("Formal vision rows require a fixed ADC range")
    coverage = row.get("required_mapped_mac_coverage")
    if not isinstance(coverage, (int, float)) or coverage <= 0.0:
        raise ValueError("Formal vision rows must declare a MAC coverage requirement")
    if int(row.get("software_seed_count", 0)) < 3:
        raise ValueError("Formal vision rows require at least three software seeds")
    hardware_seed_count = int(row.get("hardware_seed_count", 0))
    if row.get("seed_invariant_hardware") is True:
        if hardware_seed_count != 1:
            raise ValueError(
                "Formal deterministic vision rows require exactly one hardware seed"
            )
    elif hardware_seed_count < 5:
        raise ValueError("Formal vision rows require at least five hardware seeds")


def expand_matrix(matrix: Mapping[str, object]) -> list[dict[str, object]]:
    _validate_matrix_shape(matrix)
    base = dict(matrix["base"])
    axes = matrix["axes"]
    assert isinstance(axes, Mapping)

    axis_names = sorted(axes)
    value_lists = [_axis_values(axes, axis_name) for axis_name in axis_names]
    metadata = {
        key: value for key, value in matrix.items() if key not in {"base", "axes"}
    }
    software_seed_count = (
        len(_axis_values(axes, "software_seed")) if "software_seed" in axes else 0
    )
    rows: list[dict[str, object]] = []
    for combination in itertools.product(*value_lists):
        row: dict[str, Any] = {
            **metadata,
            **base,
            "software_seed_count": software_seed_count,
        }
        selected: dict[str, object] = {}
        axis_defined_fields: set[str] = set()
        for axis_name, axis_value in zip(axis_names, combination, strict=True):
            selected[axis_name] = axis_value
            if isinstance(axis_value, Mapping):
                overlap = axis_defined_fields.intersection(axis_value)
                if overlap:
                    fields = ", ".join(sorted(overlap))
                    raise ValueError(
                        f"Axis values define conflicting row fields: {fields}"
                    )
                row.update(axis_value)
                axis_defined_fields.update(axis_value)
            else:
                row[axis_name] = axis_value
                axis_defined_fields.add(axis_name)
        hardware_seeds = row.get("hardware_evaluation_seeds", [])
        if "hardware_seed" in axes:
            row["hardware_seed_count"] = len(_axis_values(axes, "hardware_seed"))
        elif isinstance(hardware_seeds, Sequence) and not isinstance(
            hardware_seeds, (str, bytes, bytearray)
        ):
            row["hardware_seed_count"] = len(hardware_seeds)
        else:
            row["hardware_seed_count"] = 0
        row["axis_values"] = selected
        validate_row(row)
        row["run_key"] = deterministic_run_key(row)
        rows.append(row)
    return rows
