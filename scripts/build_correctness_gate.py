#!/usr/bin/env python
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from imc_challenge.correctness_gate import (  # noqa: E402
    build_gate_payload,
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a source-fresh correctness gate for formal runs."
    )
    parser.add_argument("--track", choices=["paper"], default="paper")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--adc-rounding",
        choices=["nearest", "floor"],
        default="nearest",
    )
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--skip-cpu", action="store_true")
    parser.add_argument("--skip-cuda", action="store_true")
    parser.add_argument(
        "--external-cross-check",
        choices=["passed", "unavailable", "failed"],
        default="unavailable",
    )
    parser.add_argument(
        "--external-cross-check-reason",
        default="No external simulator was configured.",
    )
    return parser


def _run_command(
    command_id: str,
    argv: list[str],
    *,
    root: Path,
    env_overrides: dict[str, str] | None = None,
) -> dict[str, object]:
    environment = os.environ.copy()
    environment.update(env_overrides or {})
    completed = subprocess.run(
        argv,
        cwd=root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    return {
        "id": command_id,
        "argv": argv,
        "exit_code": completed.returncode,
        "status": "passed" if completed.returncode == 0 else "failed",
        "stdout_sha256": hashlib.sha256(completed.stdout.encode("utf-8")).hexdigest(),
        "stderr_sha256": hashlib.sha256(completed.stderr.encode("utf-8")).hexdigest(),
        "stdout_tail": completed.stdout[-4000:],
        "stderr_tail": completed.stderr[-4000:],
    }


def _skipped_result(command_id: str, reason: str) -> dict[str, object]:
    return {
        "id": command_id,
        "argv": [],
        "exit_code": None,
        "status": "unavailable",
        "reason": reason,
    }


def _git_state(root: Path) -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        return commit, bool(status.strip())
    except (OSError, subprocess.CalledProcessError):
        return None, None


def _build_parity_result(
    command_result: dict[str, object],
    parity_path: Path,
    *,
    adc_rounding: str,
) -> dict[str, object]:
    if command_result["status"] != "passed":
        return {
            "status": "failed",
            "implementation": "generic_tile",
            "device": "cuda",
            "adc_rounding": adc_rounding,
            "reason": "CUDA parity command failed.",
        }
    try:
        benchmark = json.loads(parity_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "status": "failed",
            "implementation": "generic_tile",
            "device": "cuda",
            "adc_rounding": adc_rounding,
            "reason": f"Parity artifact is invalid: {exc}",
        }
    return {
        "status": "passed",
        "implementation": benchmark["hardware_instance"],
        "device": benchmark["device"],
        "device_name": benchmark["device_name"],
        "adc_bits": benchmark["adc_bits"],
        "adc_rounding": benchmark["adc_rounding"],
        "max_abs_error": benchmark["max_abs_error"],
        "max_relative_error": benchmark["max_relative_error"],
        "artifact": str(parity_path),
    }


def main() -> None:
    args = build_argparser().parse_args()
    root = args.root.resolve()
    output = args.output
    if not output.is_absolute():
        output = root / output
    if (args.skip_cpu or args.skip_cuda) and not args.diagnostic:
        raise ValueError("Skipping required checks is diagnostic-only")

    pythonpath = str(root / "src")
    existing_pythonpath = os.environ.get("PYTHONPATH")
    if existing_pythonpath:
        pythonpath = os.pathsep.join((pythonpath, existing_pythonpath))

    command_results: list[dict[str, object]] = []
    if args.skip_cpu:
        command_results.append(_skipped_result("cpu_suite", "Skipped by --skip-cpu"))
    else:
        command_results.append(
            _run_command(
                "cpu_suite",
                [sys.executable, "-m", "pytest", "-q"],
                root=root,
                env_overrides={
                    "PYTHONPATH": pythonpath,
                    "CUDA_VISIBLE_DEVICES": "",
                },
            )
        )

    parity_path = output.parent / "generic_cuda_parity.json"
    if args.skip_cuda:
        cuda_result = _skipped_result("cuda_parity", "Skipped by --skip-cuda")
        command_results.append(cuda_result)
        parity_result = {
            "status": "unavailable",
            "implementation": "generic_tile",
            "device": "cuda",
            "adc_rounding": args.adc_rounding,
            "reason": "Skipped by --skip-cuda",
        }
    else:
        command_results.append(
            _run_command(
                "gpu_inventory",
                [
                    "nvidia-smi",
                    "--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                root=root,
            )
        )
        command_results.append(
            _run_command(
                "gpu_process_inventory",
                [
                    "nvidia-smi",
                    "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
                    "--format=csv,noheader",
                ],
                root=root,
            )
        )
        cuda_result = _run_command(
            "cuda_parity",
            [
                sys.executable,
                "scripts/benchmark_generic_tile.py",
                "--batch",
                "2",
                "--tokens",
                "4",
                "--input-features",
                "17",
                "--output-features",
                "9",
                "--tile-rows",
                "8",
                "--adc-bits",
                "6",
                "--adc-step",
                "0.125",
                "--adc-rounding",
                args.adc_rounding,
                "--alpha",
                "0.1",
                "--warmup",
                "1",
                "--iterations",
                "2",
                "--device",
                "cuda",
                "--output",
                str(parity_path),
            ],
            root=root,
            env_overrides={"PYTHONPATH": pythonpath},
        )
        command_results.append(cuda_result)
        parity_result = _build_parity_result(
            cuda_result,
            parity_path,
            adc_rounding=args.adc_rounding,
        )

    git_commit, git_dirty = _git_state(root)
    payload = build_gate_payload(
        root=root,
        track=args.track,
        git_commit=git_commit,
        git_dirty=git_dirty,
        diagnostic=args.diagnostic,
        adc_rounding=args.adc_rounding,
        command_results=command_results,
        parity_result=parity_result,
        external_cross_check={
            "status": args.external_cross_check,
            "reason": args.external_cross_check_reason,
        },
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
