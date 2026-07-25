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
        "method_id": "gem_qat",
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
    assert command[command.index("--method-id") + 1] == "gem_qat"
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


def test_build_command_maps_formal_challenge_noise_profile_to_cli():
    command = build_command(
        {
            "script": "scripts/run_formal_challenge_case.py",
            "track": "challenge",
            "noise_profile": "adc_code_noise",
            "noise_domain": "adc_code",
        }
    )

    assert command[-2:] == ["--perturbation-id", "adc_code_noise"]
    assert "--noise-domain" not in command


def test_track_wrappers_have_isolated_default_configs():
    challenge_args = run_challenge_matrix.build_argparser().parse_args(["--dry-run"])
    paper_args = run_paper_matrix.build_argparser().parse_args(["--dry-run"])

    assert challenge_args.config == Path("configs/challenge/vision_pilot.json")
    assert paper_args.config == Path("configs/paper/vision_pilot.json")


def test_track_wrappers_expose_disjoint_formal_row_selectors():
    arguments = [
        "--model-id",
        "resnet50",
        "--method-id",
        "gec_qat",
        "--seed",
        "2",
        "--run-key",
        "abc123",
    ]

    challenge = run_challenge_matrix.build_argparser().parse_args(arguments)
    paper = run_paper_matrix.build_argparser().parse_args(arguments)

    for parsed in (challenge, paper):
        assert parsed.model_ids == ["resnet50"]
        assert parsed.method_ids == ["gec_qat"]
        assert parsed.software_seeds == [2]
        assert parsed.run_keys == ["abc123"]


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


def test_plan_and_execute_matrix_filter_disjoint_rows(tmp_path):
    matrix_path = _write_matrix(tmp_path, _write_child_script(tmp_path))
    selectors = {"value": {"ok", "ok-again"}}

    plans = plan_matrix(matrix_path, selectors=selectors)
    summary = execute_matrix(matrix_path, dry_run=True, selectors=selectors)

    assert {plan.row["value"] for plan in plans} == {"ok", "ok-again"}
    assert summary["counts"]["planned"] == 2
    assert summary["selection"] == {"value": ["ok", "ok-again"]}
    manifests = list((tmp_path / "results/manifests").glob("runner-unit__*.json"))
    assert len(manifests) == 1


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


def test_resume_in_place_preserves_partial_pipeline_artifacts(tmp_path):
    child = tmp_path / "resumable_child.py"
    child.write_text(
        "\n".join(
            [
                "import argparse",
                "from pathlib import Path",
                "parser = argparse.ArgumentParser()",
                "parser.add_argument('--results-dir', required=True)",
                "parser.add_argument('--case')",
                "args = parser.parse_args()",
                "output = Path(args.results_dir)",
                "output.mkdir(parents=True, exist_ok=True)",
                "marker = output / 'stage-one.done'",
                "if not marker.exists():",
                "    marker.write_text('complete')",
                "    raise SystemExit(3)",
                "(output / 'result.txt').write_text('resumed')",
            ]
        ),
        encoding="utf-8",
    )
    matrix = {
        "schema_version": 1,
        "matrix_id": "resumable",
        "track": "challenge",
        "results_root": str(tmp_path / "results"),
        "evidence_stage": "pilot",
        "evidence_scope": "diagnostic",
        "script": str(child),
        "base": {"resume_in_place": True},
        "axes": {"case": ["only"]},
    }
    matrix_path = tmp_path / "matrix.json"
    matrix_path.write_text(json.dumps(matrix), encoding="utf-8")

    first = execute_matrix(matrix_path, dry_run=False)
    second = execute_matrix(matrix_path, dry_run=False)
    run_dir = plan_matrix(matrix_path)[0].run_dir

    assert first["counts"]["failed"] == 1
    assert second["counts"]["completed"] == 1
    assert (run_dir / "artifacts" / "stage-one.done").is_file()
    assert not list(run_dir.glob("artifacts.stale-*"))


def test_dry_run_writes_manifest_without_starting_children(tmp_path):
    child = _write_child_script(tmp_path)
    matrix_path = _write_matrix(tmp_path, child)

    summary = execute_matrix(matrix_path, dry_run=True)

    assert summary["counts"]["dry_run"] == 3
    assert not (tmp_path / "results" / "runs").exists()
