from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .trace import sha256_file


_DEFAULT_SOURCE_GLOBS = (
    "src/imc_challenge/*.py",
    "scripts/run_imagenet_qat.py",
    "scripts/reevaluate_imagenet_qat_checkpoint.py",
    "scripts/summarize_formal_vision_qat.py",
    "scripts/run_paper_matrix.py",
    "scripts/build_correctness_gate.py",
    "scripts/benchmark_generic_tile.py",
    "configs/paper/*.json",
    "tests/*.py",
)


@dataclass(frozen=True)
class GateValidation:
    valid: bool
    reason: str


def discover_source_paths(root: str | Path) -> list[str]:
    source_root = Path(root)
    paths: set[str] = set()
    for pattern in _DEFAULT_SOURCE_GLOBS:
        for path in source_root.glob(pattern):
            if path.is_file():
                paths.add(path.relative_to(source_root).as_posix())
    if not paths:
        raise ValueError(f"No correctness-gate source files found under {source_root}")
    return sorted(paths)


def _source_manifest(
    root: str | Path, source_paths: Sequence[str] | None = None
) -> list[dict[str, object]]:
    source_root = Path(root)
    relative_paths = (
        discover_source_paths(source_root)
        if source_paths is None
        else sorted(set(source_paths))
    )
    manifest: list[dict[str, object]] = []
    for relative_path in relative_paths:
        path = source_root / relative_path
        if not path.is_file():
            raise FileNotFoundError(
                f"Correctness-gate source file is missing: {relative_path}"
            )
        manifest.append(
            {
                "path": Path(relative_path).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return manifest


def compute_source_fingerprint(
    root: str | Path, source_paths: Sequence[str] | None = None
) -> str:
    manifest = _source_manifest(root, source_paths)
    encoded = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_gate_payload(
    *,
    root: str | Path,
    track: str,
    command_results: Sequence[Mapping[str, object]],
    parity_result: Mapping[str, object],
    external_cross_check: Mapping[str, object],
    git_commit: str | None,
    git_dirty: bool | None,
    diagnostic: bool,
    adc_rounding: str = "floor",
    source_paths: Sequence[str] | None = None,
) -> dict[str, object]:
    if adc_rounding not in {"nearest", "floor"}:
        raise ValueError(f"unsupported ADC rounding: {adc_rounding}")
    manifest = _source_manifest(root, source_paths)
    fingerprint = compute_source_fingerprint(root, source_paths)
    return {
        "schema_version": 1,
        "track": track,
        "diagnostic": diagnostic,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "source_fingerprint": fingerprint,
        "source_files": manifest,
        "commands": [dict(result) for result in command_results],
        "adc_contract": {
            "codebook": "signed_uniform_saturating",
            "supported_bits": [4, 6, 8],
            "rounding": adc_rounding,
            "range_lifecycle": "fixed_after_training_calibration",
        },
        "supported_mapped_operators": ["Conv2d", "Linear"],
        "generic_reference_cuda_parity": dict(parity_result),
        "external_cross_check": dict(external_cross_check),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _load_gate(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing correctness gate: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid correctness gate JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Correctness gate must be a JSON object")
    return payload


def validate_correctness_gate(
    gate_path: str | Path,
    *,
    root: str | Path,
    row: Mapping[str, object],
    source_paths: Sequence[str] | None = None,
) -> GateValidation:
    source_root = Path(root)
    path = Path(gate_path)
    if not path.is_absolute():
        path = source_root / path
    gate = _load_gate(path)

    if gate.get("track") != row.get("track"):
        raise ValueError("Correctness gate track does not match the experiment row")
    expected_fingerprint = compute_source_fingerprint(source_root, source_paths)
    if gate.get("source_fingerprint") != expected_fingerprint:
        raise ValueError("Correctness gate is stale for the current source fingerprint")

    formal = (
        row.get("evidence_stage") == "formal"
        and row.get("evidence_scope") != "diagnostic"
    )
    if formal and gate.get("diagnostic") is True:
        raise ValueError("Formal launch cannot use a diagnostic correctness gate")
    if formal and gate.get("git_dirty") is not False:
        raise ValueError("Formal correctness gate was generated from a dirty tree")

    commands = gate.get("commands")
    if not isinstance(commands, list):
        raise ValueError("Correctness gate has no command results")
    command_by_id = {
        result.get("id"): result for result in commands if isinstance(result, dict)
    }
    for command_id in ("cpu_suite", "cuda_parity"):
        result = command_by_id.get(command_id)
        if (
            not isinstance(result, dict)
            or result.get("status") != "passed"
            or result.get("exit_code") != 0
        ):
            raise ValueError(f"Correctness gate command {command_id} did not pass")

    parity = gate.get("generic_reference_cuda_parity")
    if not isinstance(parity, dict) or parity.get("status") != "passed":
        raise ValueError("Generic reference/CUDA parity evidence did not pass")
    if parity.get("implementation") != "generic_tile":
        raise ValueError("CUDA parity evidence is not for generic_tile")
    if parity.get("device") != "cuda":
        raise ValueError("CUDA parity evidence was not produced on CUDA")

    adc_contract = gate.get("adc_contract")
    if not isinstance(adc_contract, dict):
        raise ValueError("Correctness gate has no ADC contract")
    if adc_contract.get("codebook") != "signed_uniform_saturating":
        raise ValueError("Correctness gate ADC codebook does not match")
    supported_bits = adc_contract.get("supported_bits")
    if not isinstance(supported_bits, list):
        raise ValueError("Correctness gate has no supported ADC widths")
    if row.get("adc_bits") not in supported_bits:
        raise ValueError("Experiment ADC width is not covered by the gate")
    if row.get("adc_rounding") != adc_contract.get("rounding"):
        raise ValueError("Experiment ADC rounding is not covered by the gate")
    if parity.get("adc_rounding") != row.get("adc_rounding"):
        raise ValueError("CUDA parity ADC rounding does not match the row")

    operators = gate.get("supported_mapped_operators")
    if not isinstance(operators, list) or not {"Conv2d", "Linear"}.issubset(operators):
        raise ValueError("Correctness gate lacks Conv2d/Linear mapped coverage")

    external = gate.get("external_cross_check")
    if not isinstance(external, dict) or external.get("status") not in {
        "passed",
        "unavailable",
    }:
        raise ValueError("External cross-check failed or has an invalid status")
    return GateValidation(True, "fresh formal correctness evidence")
