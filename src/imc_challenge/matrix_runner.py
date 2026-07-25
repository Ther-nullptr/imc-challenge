from __future__ import annotations

import json
import hashlib
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .experiment_matrix import expand_matrix, load_matrix
from .trace import sha256_file


_COMMAND_METADATA_FIELDS = {
    "schema_version",
    "matrix_id",
    "track",
    "results_root",
    "evidence_stage",
    "evidence_scope",
    "script",
    "task",
    "run_key",
    "axis_values",
    "software_seed_count",
    "hardware_seed_count",
    "seed_invariant_hardware",
    "model_id",
    "architecture_family",
    "comparison_role",
    "perturbation_id",
    "noise_domain",
    "training_graph",
    "baseline",
    "required_mapped_mac_coverage",
    "required_mapped_operator_coverage",
    "adc_bits_by_layer",
    "correctness_gate",
    "resume_in_place",
}
_COMMAND_ALIASES = {
    "software_seed": "seed",
    "hardware_seed": "static_hardware_seeds",
    "noise_profile": "perturbation_id",
}


@dataclass(frozen=True)
class CompletionState:
    complete: bool
    reason: str


@dataclass(frozen=True)
class PlannedRun:
    row: dict[str, object]
    run_dir: Path
    command: list[str]


def _command_value(value: object) -> str:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return ",".join(str(item) for item in value)
    if isinstance(value, Mapping):
        raise TypeError("Nested mappings cannot be emitted as command arguments")
    return str(value)


def build_command(row: Mapping[str, object]) -> list[str]:
    script = row.get("script")
    if not isinstance(script, (str, Path)) or not str(script):
        raise ValueError("Experiment row must define a script")

    command = [sys.executable, str(script)]
    for key in sorted(row):
        if key in _COMMAND_METADATA_FIELDS:
            continue
        value = row[key]
        if value is None or value is False:
            continue
        argument_name = _COMMAND_ALIASES.get(key, key).replace("_", "-")
        command.append(f"--{argument_name}")
        if value is not True:
            command.append(_command_value(value))
    return command


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def inspect_completion(run_dir: Path, row: Mapping[str, object]) -> CompletionState:
    status = _read_json_object(run_dir / "status.json")
    if status is None:
        return CompletionState(False, "missing or invalid status.json")
    if status.get("status") != "complete":
        return CompletionState(False, "run status is not complete")
    if status.get("run_key") != row.get("run_key"):
        return CompletionState(False, "stored run_key does not match")

    manifest = _read_json_object(run_dir / "artifact_manifest.json")
    if manifest is None:
        return CompletionState(False, "missing or invalid artifact manifest")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        return CompletionState(False, "artifact manifest is empty")

    root = run_dir.resolve()
    seen_paths: set[str] = set()
    for item in artifacts:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            return CompletionState(False, "artifact manifest row is invalid")
        relative_path = item["path"]
        if relative_path in seen_paths:
            return CompletionState(False, "artifact manifest has duplicate paths")
        seen_paths.add(relative_path)
        artifact = (run_dir / relative_path).resolve()
        if not artifact.is_relative_to(root):
            return CompletionState(False, "artifact path escapes the run directory")
        if not artifact.is_file():
            return CompletionState(False, f"artifact is missing: {relative_path}")
        if item.get("bytes") != artifact.stat().st_size:
            return CompletionState(False, f"artifact size mismatch: {relative_path}")
        if item.get("sha256") != sha256_file(artifact):
            return CompletionState(False, f"artifact hash mismatch: {relative_path}")
    return CompletionState(True, "complete and hash-verified")


def _matches_selectors(
    row: Mapping[str, object],
    selectors: Mapping[str, set[object]] | None,
) -> bool:
    if not selectors:
        return True
    return all(row.get(field) in allowed for field, allowed in selectors.items())


def _serializable_selection(
    selectors: Mapping[str, set[object]] | None,
) -> dict[str, list[object]]:
    if not selectors:
        return {}
    return {
        field: sorted(values, key=str)
        for field, values in sorted(selectors.items())
        if values
    }


def plan_matrix(
    matrix_path: str | Path,
    *,
    selectors: Mapping[str, set[object]] | None = None,
) -> list[PlannedRun]:
    matrix = load_matrix(matrix_path)
    rows = expand_matrix(matrix)
    results_root = Path(str(matrix["results_root"]))
    planned: list[PlannedRun] = []
    for row in rows:
        if not _matches_selectors(row, selectors):
            continue
        run_dir = results_root / "runs" / str(row["run_key"])
        command_row = {
            **row,
            "results_dir": str(run_dir / "artifacts"),
        }
        planned.append(
            PlannedRun(
                row=row,
                run_dir=run_dir,
                command=build_command(command_row),
            )
        )
    return planned


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )


def _archive_stale_artifacts(run_dir: Path) -> None:
    artifacts = run_dir / "artifacts"
    if not artifacts.exists():
        return
    index = 1
    while (run_dir / f"artifacts.stale-{index}").exists():
        index += 1
    artifacts.rename(run_dir / f"artifacts.stale-{index}")


def _build_artifact_manifest(run_dir: Path) -> dict[str, object]:
    artifacts_root = run_dir / "artifacts"
    rows: list[dict[str, object]] = []
    if artifacts_root.is_dir():
        for artifact in sorted(artifacts_root.rglob("*")):
            if artifact.is_file():
                rows.append(
                    {
                        "path": str(artifact.relative_to(run_dir)),
                        "bytes": artifact.stat().st_size,
                        "sha256": sha256_file(artifact),
                    }
                )
    return {"artifacts": rows}


def _record_gpu_preflight(run_dir: Path) -> None:
    queries = (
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
    for label, command in queries:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
        (run_dir / f"gpu-preflight-{label}.csv").write_text(
            completed.stdout,
            encoding="utf-8",
        )


def execute_matrix(
    matrix_path: str | Path,
    *,
    dry_run: bool,
    max_parallel: int = 1,
    expected_track: str | None = None,
    selectors: Mapping[str, set[object]] | None = None,
) -> dict[str, object]:
    if max_parallel != 1:
        raise ValueError("Only serial matrix execution is currently supported")

    matrix = load_matrix(matrix_path)
    if expected_track is not None and matrix.get("track") != expected_track:
        raise ValueError(
            f"Expected track={expected_track}, got track={matrix.get('track')}"
        )
    plans = plan_matrix(matrix_path, selectors=selectors)
    if matrix.get("track") == "paper" and matrix.get("evidence_stage") == "formal":
        from .correctness_gate import validate_correctness_gate

        validated_contracts: set[tuple[str, object, object]] = set()
        for plan in plans:
            contract = (
                str(plan.row.get("correctness_gate", "")),
                plan.row.get("adc_bits"),
                plan.row.get("adc_rounding"),
            )
            if contract in validated_contracts:
                continue
            validate_correctness_gate(
                contract[0],
                root=Path.cwd(),
                row=plan.row,
            )
            validated_contracts.add(contract)
    counts = {
        "planned": len(plans),
        "completed": 0,
        "failed": 0,
        "skipped": 0,
        "dry_run": 0,
    }
    run_rows: list[dict[str, object]] = []

    for plan in plans:
        completion = inspect_completion(plan.run_dir, plan.row)
        if completion.complete:
            counts["skipped"] += 1
            state = "skipped"
        elif dry_run:
            counts["dry_run"] += 1
            state = "dry_run"
        else:
            plan.run_dir.mkdir(parents=True, exist_ok=True)
            if not plan.row.get("resume_in_place", False):
                _archive_stale_artifacts(plan.run_dir)
            _write_json(
                plan.run_dir / "status.json",
                {
                    "schema_version": 1,
                    "status": "running",
                    "run_key": plan.row["run_key"],
                    "command": plan.command,
                },
            )
            try:
                if str(plan.row.get("device", "")).startswith("cuda"):
                    _record_gpu_preflight(plan.run_dir)
                with (
                    (plan.run_dir / "stdout.log").open("w", encoding="utf-8") as stdout,
                    (plan.run_dir / "stderr.log").open("w", encoding="utf-8") as stderr,
                ):
                    completed = subprocess.run(
                        plan.command,
                        check=False,
                        stdout=stdout,
                        stderr=stderr,
                        text=True,
                    )
                if completed.returncode != 0:
                    state = "failed"
                    reason = f"child exited with code {completed.returncode}"
                else:
                    artifact_manifest = _build_artifact_manifest(plan.run_dir)
                    if not artifact_manifest["artifacts"]:
                        state = "failed"
                        reason = "child produced no artifacts"
                    else:
                        _write_json(
                            plan.run_dir / "artifact_manifest.json",
                            artifact_manifest,
                        )
                        state = "completed"
                        reason = "child completed and artifacts were hashed"
            except OSError as exc:
                state = "failed"
                reason = f"failed to start child: {exc}"

            if state == "completed":
                counts["completed"] += 1
                status_value = "complete"
            else:
                counts["failed"] += 1
                status_value = "failed"
            _write_json(
                plan.run_dir / "status.json",
                {
                    "schema_version": 1,
                    "status": status_value,
                    "run_key": plan.row["run_key"],
                    "command": plan.command,
                    "reason": reason,
                },
            )

        run_rows.append(
            {
                "run_key": plan.row["run_key"],
                "run_dir": str(plan.run_dir),
                "command": plan.command,
                "state": state,
            }
        )

    summary: dict[str, object] = {
        "schema_version": 1,
        "matrix_id": matrix["matrix_id"],
        "track": matrix["track"],
        "dry_run": dry_run,
        "selection": _serializable_selection(selectors),
        "counts": counts,
        "runs": run_rows,
    }
    manifest_stem = str(matrix["matrix_id"])
    if selectors:
        selection_payload = json.dumps(
            _serializable_selection(selectors),
            sort_keys=True,
            separators=(",", ":"),
        )
        selection_hash = hashlib.sha256(selection_payload.encode("utf-8")).hexdigest()[
            :12
        ]
        manifest_stem = f"{manifest_stem}__{selection_hash}"
    manifest_path = (
        Path(str(matrix["results_root"])) / "manifests" / (f"{manifest_stem}.json")
    )
    _write_json(manifest_path, summary)
    return summary
