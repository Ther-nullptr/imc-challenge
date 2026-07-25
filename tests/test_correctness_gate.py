import json
import os
import sys
from pathlib import Path

import pytest

from imc_challenge.correctness_gate import (
    build_gate_payload,
    compute_source_fingerprint,
    validate_correctness_gate,
)
from imc_challenge.matrix_runner import execute_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_correctness_gate  # noqa: E402


def _make_source_tree(tmp_path: Path) -> list[str]:
    paths = [
        "src/imc_challenge/cim_simulator.py",
        "src/imc_challenge/quantization.py",
        "src/imc_challenge/qat.py",
        "src/imc_challenge/matrix_runner.py",
    ]
    for index, relative_path in enumerate(paths):
        path = tmp_path / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"value = {index}\n", encoding="utf-8")
    return paths


def _passing_gate(
    root: Path,
    source_paths: list[str],
    *,
    git_dirty: bool = False,
    diagnostic: bool = False,
) -> dict[str, object]:
    return build_gate_payload(
        root=root,
        track="paper",
        source_paths=source_paths,
        git_commit="abc123",
        git_dirty=git_dirty,
        diagnostic=diagnostic,
        command_results=[
            {
                "id": "cpu_suite",
                "argv": ["python", "-m", "pytest"],
                "exit_code": 0,
                "status": "passed",
            },
            {
                "id": "cuda_parity",
                "argv": ["python", "benchmark.py"],
                "exit_code": 0,
                "status": "passed",
            },
        ],
        parity_result={
            "status": "passed",
            "implementation": "generic_tile",
            "device": "cuda",
            "adc_rounding": "floor",
            "max_abs_error": 0.0,
        },
        external_cross_check={
            "status": "unavailable",
            "reason": "No external simulator was configured.",
        },
    )


def _formal_row(gate_path: Path) -> dict[str, object]:
    return {
        "track": "paper",
        "evidence_stage": "formal",
        "evidence_scope": "formal_candidate",
        "correctness_gate": str(gate_path),
        "adc_bits": 6,
        "adc_rounding": "floor",
    }


def test_source_fingerprint_changes_with_source_content_not_timestamps(
    tmp_path,
):
    source_paths = _make_source_tree(tmp_path)
    first = compute_source_fingerprint(tmp_path, source_paths)

    target = tmp_path / source_paths[0]
    os.utime(target, (target.stat().st_atime + 10, target.stat().st_mtime + 10))
    assert compute_source_fingerprint(tmp_path, source_paths) == first

    target.write_text("value = 'changed'\n", encoding="utf-8")
    assert compute_source_fingerprint(tmp_path, source_paths) != first


def test_source_fingerprint_changes_for_each_required_component(tmp_path):
    source_paths = _make_source_tree(tmp_path)
    baseline = compute_source_fingerprint(tmp_path, source_paths)

    for relative_path in source_paths:
        path = tmp_path / relative_path
        original = path.read_text(encoding="utf-8")
        path.write_text(original + "# changed\n", encoding="utf-8")
        assert compute_source_fingerprint(tmp_path, source_paths) != baseline
        path.write_text(original, encoding="utf-8")


def test_valid_formal_gate_accepts_unavailable_external_cross_check(tmp_path):
    source_paths = _make_source_tree(tmp_path)
    gate_path = tmp_path / "gate.json"
    gate_path.write_text(
        json.dumps(_passing_gate(tmp_path, source_paths)),
        encoding="utf-8",
    )

    result = validate_correctness_gate(
        gate_path,
        root=tmp_path,
        row=_formal_row(gate_path),
        source_paths=source_paths,
    )

    assert result.valid is True


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda gate: gate["commands"][0].update(
                {"status": "failed", "exit_code": 1}
            ),
            "cpu_suite",
        ),
        (
            lambda gate: gate["generic_reference_cuda_parity"].update(
                {"status": "failed"}
            ),
            "CUDA parity",
        ),
        (
            lambda gate: gate.update({"git_dirty": True}),
            "dirty",
        ),
        (
            lambda gate: gate.update({"diagnostic": True}),
            "diagnostic",
        ),
    ],
)
def test_formal_gate_rejects_failed_or_diagnostic_evidence(tmp_path, mutation, message):
    source_paths = _make_source_tree(tmp_path)
    gate = _passing_gate(tmp_path, source_paths)
    mutation(gate)
    gate_path = tmp_path / "gate.json"
    gate_path.write_text(json.dumps(gate), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        validate_correctness_gate(
            gate_path,
            root=tmp_path,
            row=_formal_row(gate_path),
            source_paths=source_paths,
        )


def test_formal_gate_rejects_stale_fingerprint(tmp_path):
    source_paths = _make_source_tree(tmp_path)
    gate_path = tmp_path / "gate.json"
    gate_path.write_text(
        json.dumps(_passing_gate(tmp_path, source_paths)),
        encoding="utf-8",
    )
    (tmp_path / source_paths[1]).write_text("changed = True\n", encoding="utf-8")

    with pytest.raises(ValueError, match="stale"):
        validate_correctness_gate(
            gate_path,
            root=tmp_path,
            row=_formal_row(gate_path),
            source_paths=source_paths,
        )


def test_missing_gate_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError, match="correctness gate"):
        validate_correctness_gate(
            tmp_path / "missing.json",
            root=tmp_path,
            row=_formal_row(tmp_path / "missing.json"),
            source_paths=_make_source_tree(tmp_path),
        )


def test_formal_matrix_launch_checks_gate_before_starting_children(tmp_path):
    child = tmp_path / "must-not-run.py"
    child.write_text(
        "raise RuntimeError('formal gate was bypassed')\n",
        encoding="utf-8",
    )
    matrix = {
        "schema_version": 1,
        "matrix_id": "formal-gate-unit",
        "track": "paper",
        "results_root": str(tmp_path / "results"),
        "evidence_stage": "formal",
        "evidence_scope": "formal_candidate",
        "script": str(child),
        "base": {
            "task": "vision",
            "backend": "aimc",
            "aimc_datapath": "generic_tile",
            "adc_mode": "fixed",
            "adc_bits": 6,
            "adc_rounding": "floor",
            "train_limit": None,
            "val_limit": None,
            "formal_full_data": True,
            "compensate": False,
            "protect_layer_patterns": None,
            "required_mapped_mac_coverage": 1.0,
            "correctness_gate": str(tmp_path / "missing.json"),
        },
        "axes": {
            "hardware_seed": [1, 2, 3, 4, 5],
            "software_seed": [1, 2, 3],
        },
    }
    matrix_path = tmp_path / "matrix.json"
    matrix_path.write_text(json.dumps(matrix), encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="correctness gate"):
        execute_matrix(matrix_path, dry_run=False)
    assert not (tmp_path / "results" / "runs").exists()


def test_gate_builder_parser_defaults_to_full_checks():
    args = build_correctness_gate.build_argparser().parse_args(
        ["--output", "gate.json"]
    )

    assert args.track == "paper"
    assert args.adc_rounding == "nearest"
    assert args.skip_cpu is False
    assert args.skip_cuda is False


def test_gate_payload_records_the_requested_adc_rounding(tmp_path):
    source_paths = _make_source_tree(tmp_path)

    payload = build_gate_payload(
        root=tmp_path,
        track="paper",
        source_paths=source_paths,
        git_commit="abc123",
        git_dirty=False,
        diagnostic=False,
        adc_rounding="nearest",
        command_results=[],
        parity_result={},
        external_cross_check={"status": "unavailable"},
    )

    assert payload["adc_contract"]["rounding"] == "nearest"
