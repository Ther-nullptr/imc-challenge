#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from imc_challenge.matrix_runner import execute_matrix  # noqa: E402


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the evidence-isolated challenge experiment matrix."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/challenge/vision_pilot.json"),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument("--model-id", dest="model_ids", action="append")
    parser.add_argument("--method-id", dest="method_ids", action="append")
    parser.add_argument("--noise-profile", dest="noise_profiles", action="append")
    parser.add_argument("--seed", dest="software_seeds", type=int, action="append")
    parser.add_argument("--run-key", dest="run_keys", action="append")
    return parser


def selectors_from_args(args: argparse.Namespace) -> dict[str, set[object]]:
    candidates = {
        "model_id": args.model_ids,
        "method_id": args.method_ids,
        "noise_profile": args.noise_profiles,
        "software_seed": args.software_seeds,
        "run_key": args.run_keys,
    }
    return {
        field: set(values) for field, values in candidates.items() if values is not None
    }


def main() -> None:
    args = build_argparser().parse_args()
    summary = execute_matrix(
        args.config,
        dry_run=args.dry_run,
        max_parallel=args.max_parallel,
        expected_track="challenge",
        selectors=selectors_from_args(args),
    )
    print(json.dumps(summary["counts"], sort_keys=True))
    if not args.dry_run and summary["counts"]["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
