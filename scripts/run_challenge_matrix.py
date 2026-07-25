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
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    summary = execute_matrix(
        args.config,
        dry_run=args.dry_run,
        max_parallel=args.max_parallel,
        expected_track="challenge",
    )
    print(json.dumps(summary["counts"], sort_keys=True))
    if not args.dry_run and summary["counts"]["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
