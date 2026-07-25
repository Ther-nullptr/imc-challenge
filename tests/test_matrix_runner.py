import json
import sys
from pathlib import Path

from imc_challenge.matrix_runner import (
    build_command,
    execute_matrix,
    inspect_completion,
    plan_matrix,
)
from imc_challenge.trace import sha256_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_challenge_matrix  # noqa: E402
import run_paper_matrix  # noqa: E402


def test_build_command_uses_argv_without_shell_interpolation():
    row = {
        "script": "scripts/run.py",
        "track": "paper",
        "matrix_id": "unit",
        "task": "vision",
        "run_key": "abc",
        "model_path": "/tmp/a model; touch injected",
        "adc_bits": 6,
        "record_adc_metrics": True,
        "compensate": False,
        "protect_layer_patterns": None,
        "adc_bits_by_layer": None,
        "software_seed": 2,
        "hardware_seed": 101,
        "results_dir": "/tmp/output",
        "axis_values": {},
    }

    command = build_command(row)

    assert command[:2] == [sys.executable, "scripts/run.py"]
    assert "/tmp/a model; touch injected" in command
    assert "--record-adc-metrics" in command
    assert "--compensate" not in command
    assert "--protect-layer-patterns" not in command
    assert not any("adc-bits-by-layer" in token for token in command)
    assert command[command.index("--seed") + 1] == "2"
    assert command[command.index("--static-hardware-seeds") + 1] == "101"
    assert ";" not in {token for token in command if token != row["model_path"]}


def test_build_command_joins_sequence_values_without_shell_syntax():
    command = build_command(
        {
            "script": "run.py",
            "track": "challenge",
            "static_hardware_seeds": [1, 7, 9],
        }
    )

    assert command[-2:] == ["--static-hardware-seeds", "1,7,9"]


def test_track_wrappers_have_isolated_default_configs():
    challenge_args = run_challenge_matrix.build_argparser().parse_args(["--dry-run"])
    paper_args = run_paper_matrix.build_argparser().parse_args(["--dry-run"])

    assert challenge_args.config == Path("configs/challenge/vision_pilot.json")
    assert paper_args.config == Path("configs/paper/vision_pilot.json")


def _write_complete_run(run_dir: Path, run_key: str) -> Path:
    artifact = run_dir / "artifacts" / "result.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text('{"ok": true}', encoding="utf-8")
    (run_dir / "artifact_manifest.json").write_text(
        json.dumps(
            {
                "artifacts": [
                    {
                        "path": "artifacts/result.json",
                        "bytes": artifact.stat().st_size,
                        "sha256": sha256_file(artifact),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "status.json").write_text(
        json.dumps({"status": "complete", "run_key": run_key}),
        encoding="utf-8",
    )
    return artifact


def test_completion_requires_status_key_artifacts_and_hashes(tmp_path):
    row = {"run_key": "expected"}
    run_dir = tmp_path / "run"
    artifact = _write_complete_run(run_dir, row["run_key"])

    assert inspect_completion(run_dir, row).complete is True

    artifact.write_text("x" * artifact.stat().st_size, encoding="utf-8")
    stale = inspect_completion(run_dir, row)
    assert stale.complete is False
    assert "hash" in stale.reason


def test_completion_rejects_wrong_key_failed_or_empty_runs(tmp_path):
    wrong_key_dir = tmp_path / "wrong-key"
    _write_complete_run(wrong_key_dir, "old")
    assert not inspect_completion(wrong_key_dir, {"run_key": "new"}).complete

    failed_dir = tmp_path / "failed"
    failed_dir.mkdir()
    (failed_dir / "status.json").write_text(
        json.dumps({"status": "failed", "run_key": "new"}),
        encoding="utf-8",
    )
    assert not inspect_completion(failed_dir, {"run_key": "new"}).complete

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    (empty_dir / "status.json").write_text(
        json.dumps({"status": "complete", "run_key": "new"}),
        encoding="utf-8",
    )
    (empty_dir / "artifact_manifest.json").write_text(
        json.dumps({"artifacts": []}),
        encoding="utf-8",
    )
    assert not inspect_completion(empty_dir, {"run_key": "new"}).complete


def _write_matrix(tmp_path: Path, child_script: Path) -> Path:
    matrix = {
        "schema_version": 1,
        "matrix_id": "runner-unit",
        "track": "challenge",
        "results_root": str(tmp_path / "results"),
        "evidence_stage": "pilot",
        "evidence_scope": "diagnostic",
        "script": str(child_script),
        "base": {},
        "axes": {"value": ["ok", "fail", "ok-again"]},
    }
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps(matrix), encoding="utf-8")
    return path


def _write_child_script(tmp_path: Path) -> Path:
    path = tmp_path / "child.py"
    path.write_text(
        "\n".join(
            [
                "import argparse",
                "from pathlib import Path",
                "parser = argparse.ArgumentParser()",
                "parser.add_argument('--results-dir', required=True)",
                "parser.add_argument('--value', required=True)",
                "args = parser.parse_args()",
                "if args.value == 'fail':",
                "    raise SystemExit(3)",
                "output = Path(args.results_dir)",
                "output.mkdir(parents=True, exist_ok=True)",
                "(output / 'result.txt').write_text(args.value)",
            ]
        ),
        encoding="utf-8",
    )
    return path


def test_plan_matrix_has_deterministic_isolated_run_directories(tmp_path):
    matrix_path = _write_matrix(tmp_path, _write_child_script(tmp_path))

    first = plan_matrix(matrix_path)
    second = plan_matrix(matrix_path)

    assert first == second
    assert len({run.run_dir for run in first}) == 3
    assert all(
        str(run.run_dir).startswith(str(tmp_path / "results" / "runs")) for run in first
    )
    assert all("--results-dir" in run.command for run in first)


def test_execute_continues_after_failure_and_resumes_complete_rows(tmp_path):
    matrix_path = _write_matrix(tmp_path, _write_child_script(tmp_path))

    first = execute_matrix(matrix_path, dry_run=False)

    assert first["counts"] == {
        "planned": 3,
        "completed": 2,
        "failed": 1,
        "skipped": 0,
        "dry_run": 0,
    }
    second = execute_matrix(matrix_path, dry_run=False)
    assert second["counts"]["skipped"] == 2
    assert second["counts"]["failed"] == 1
    manifest = tmp_path / "results" / "manifests" / "runner-unit.json"
    assert manifest.is_file()


def test_dry_run_writes_manifest_without_starting_children(tmp_path):
    child = _write_child_script(tmp_path)
    matrix_path = _write_matrix(tmp_path, child)

    summary = execute_matrix(matrix_path, dry_run=True)

    assert summary["counts"]["dry_run"] == 3
    assert not (tmp_path / "results" / "runs").exists()
