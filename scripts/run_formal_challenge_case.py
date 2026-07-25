#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from imc_challenge.challenge_vision_pipeline import (  # noqa: E402
    CHALLENGE_METHODS,
    DETERMINISTIC_HARDWARE_SEEDS,
    NOISE_PROFILES,
    STOCHASTIC_HARDWARE_SEEDS,
    STOCHASTIC_NOISE_PROFILES,
    ChallengeVisionCase,
    execute_challenge_vision_case,
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run one resumable full-ImageNet challenge noise case and its "
            "profile-specific physical hardware reevaluation."
        )
    )
    parser.add_argument("--method-id", choices=sorted(CHALLENGE_METHODS), required=True)
    parser.add_argument(
        "--perturbation-id",
        choices=sorted(NOISE_PROFILES),
        required=True,
    )
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--backend", choices=["aimc"], default="aimc")
    parser.add_argument(
        "--aimc-datapath",
        choices=["generic_tile"],
        default="generic_tile",
    )
    parser.add_argument("--adc-mode", choices=["fixed"], default="fixed")
    parser.add_argument("--adc-rounding", choices=["nearest"], default="nearest")
    parser.add_argument("--adc-range-model", choices=["mapped"], default="mapped")
    parser.add_argument("--train-root", type=Path, default=Path("/data/ImageNet/train"))
    parser.add_argument(
        "--train-label-file",
        type=Path,
        default=Path("/data/ImageNet/train.txt"),
    )
    parser.add_argument(
        "--val-root",
        type=Path,
        default=Path("/data/ImageNet/ILSVRC2012_img_val"),
    )
    parser.add_argument(
        "--val-label-file",
        type=Path,
        default=Path("/data/ImageNet/val.txt"),
    )
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--calibration-batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--adc-bits", type=int, default=6)
    parser.add_argument("--adc-clip", type=float, default=4.0)
    parser.add_argument("--tile-rows", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=5.0e-6)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument(
        "--hardware-evaluation-seeds",
        default=None,
    )
    parser.add_argument("--minimum-mapped-mac-coverage", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--formal-full-data", action="store_true")
    return parser


def _parse_hardware_seeds(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def case_from_args(args: argparse.Namespace) -> ChallengeVisionCase:
    if not args.formal_full_data:
        raise ValueError("formal challenge case requires --formal-full-data")
    if args.hardware_evaluation_seeds is None:
        hardware_seeds = (
            STOCHASTIC_HARDWARE_SEEDS
            if args.perturbation_id in STOCHASTIC_NOISE_PROFILES
            else DETERMINISTIC_HARDWARE_SEEDS
        )
    else:
        hardware_seeds = _parse_hardware_seeds(args.hardware_evaluation_seeds)
    return ChallengeVisionCase(
        method_id=args.method_id,
        perturbation_id=args.perturbation_id,
        model_path=args.model_path.expanduser(),
        software_seed=args.seed,
        train_root=args.train_root.expanduser(),
        train_label_file=args.train_label_file.expanduser(),
        val_root=args.val_root.expanduser(),
        val_label_file=args.val_label_file.expanduser(),
        results_dir=args.results_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        calibration_batch_size=args.calibration_batch_size,
        num_workers=args.num_workers,
        hardware_evaluation_seeds=hardware_seeds,
        adc_bits=args.adc_bits,
        adc_clip=args.adc_clip,
        tile_rows=args.tile_rows,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        device=args.device,
    )


def main() -> None:
    args = build_argparser().parse_args()
    summary = execute_challenge_vision_case(
        case_from_args(args),
        root=ROOT,
        required_mapped_mac_coverage=args.minimum_mapped_mac_coverage,
    )
    print(summary)


if __name__ == "__main__":
    main()
