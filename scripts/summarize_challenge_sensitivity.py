#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from imc_challenge.sensitivity_analysis import (  # noqa: E402
    join_distribution_and_sensitivity,
    summarize_sensitivity,
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize CNN/ViT distribution-sensitivity evidence with model "
            "as the family-level replication unit."
        )
    )
    parser.add_argument("--distribution-csv", type=Path, required=True)
    parser.add_argument("--sensitivity-csv", type=Path, required=True)
    parser.add_argument("--distribution-metric", default="distribution_value")
    parser.add_argument("--sensitivity-metric", default="sensitivity_value")
    parser.add_argument(
        "--distribution-domain",
        choices=["weight", "activation"],
        default="weight",
    )
    parser.add_argument(
        "--sensitivity-domain",
        choices=["conversion", "task"],
        default="task",
    )
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    args = build_argparser().parse_args()
    distribution_rows = _read_csv(args.distribution_csv)
    sensitivity_rows = _read_csv(args.sensitivity_csv)
    if not distribution_rows or not sensitivity_rows:
        raise ValueError("Both evidence files must contain at least one row")

    normalized_distributions: list[dict[str, object]] = []
    for row in distribution_rows:
        if args.distribution_metric not in row:
            raise ValueError(
                f"Distribution metric {args.distribution_metric!r} is missing"
            )
        normalized_distributions.append(
            {
                **row,
                "distribution_domain": args.distribution_domain,
                "distribution_value": row[args.distribution_metric],
            }
        )

    normalized_sensitivities: list[dict[str, object]] = []
    for row in sensitivity_rows:
        if args.sensitivity_metric not in row:
            raise ValueError(
                f"Sensitivity metric {args.sensitivity_metric!r} is missing"
            )
        normalized_sensitivities.append(
            {
                **row,
                "sensitivity_domain": args.sensitivity_domain,
                "sensitivity_value": row[args.sensitivity_metric],
            }
        )

    joined = join_distribution_and_sensitivity(
        normalized_distributions, normalized_sensitivities
    )
    summary = summarize_sensitivity(
        joined,
        bootstrap_iterations=args.bootstrap_iterations,
        bootstrap_seed=args.bootstrap_seed,
    )
    summary["inputs"] = {
        "distribution_csv": str(args.distribution_csv),
        "sensitivity_csv": str(args.sensitivity_csv),
        "distribution_metric": args.distribution_metric,
        "sensitivity_metric": args.sensitivity_metric,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(args.output)


if __name__ == "__main__":
    main()
