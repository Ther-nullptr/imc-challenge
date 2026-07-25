#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, AutoModelForImageClassification

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from imc_challenge.datasets import (  # noqa: E402
    ImageNetTxtDataset,
    sample_records,
    select_subset,
)
from imc_challenge.distribution_analysis import (  # noqa: E402
    ActivationDistributionAccumulator,
    activation_distribution_hooks,
    profile_weight_distributions,
)
from imc_challenge.model_utils import resolve_device, resolve_path  # noqa: E402
from imc_challenge.trace import RunTrace  # noqa: E402


def optional_int(value: str) -> int | None:
    if value.lower() in {"none", "null", "all"}:
        return None
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("limit must be positive or 'none'")
    return parsed


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Profile CNN/ViT weight and training-calibration activation distributions."
        )
    )
    parser.add_argument("--model-path", default="~/models/deit-small-patch16-224")
    parser.add_argument("--model-id", default=None)
    parser.add_argument(
        "--split",
        choices=["train_calibration"],
        default="train_calibration",
        help="Activations may only be calibrated from the training split.",
    )
    parser.add_argument("--train-root", default="/data/ImageNet/train")
    parser.add_argument("--train-label-file", default="/data/ImageNet/train.txt")
    parser.add_argument(
        "--calibration-limit",
        type=optional_int,
        default=None,
        help=(
            "Training images to profile. Formal mode defaults to all images; "
            "diagnostic mode defaults to 2048."
        ),
    )
    parser.add_argument("--formal-full-data", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-weight-values-per-layer", type=int, default=262_144)
    parser.add_argument("--max-activation-values-per-layer", type=int, default=65_536)
    parser.add_argument("--manifest-limit", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--results-dir", default="results/challenge/distributions")
    return parser


def validate_data_protocol(args: argparse.Namespace) -> None:
    if args.formal_full_data and args.calibration_limit is not None:
        raise ValueError(
            "formal distribution profiling requires the complete ImageNet "
            "training split; use --calibration-limit none"
        )
    if not args.formal_full_data and args.calibration_limit is None:
        args.calibration_limit = 2048
    if args.calibration_limit is not None and args.calibration_limit <= 0:
        raise ValueError("--calibration-limit must be positive")


def make_collate(processor):
    def collate(raw_batch):
        images, labels, paths = zip(*raw_batch)
        inputs = processor(images=list(images), return_tensors="pt")
        return inputs, torch.tensor(labels), [str(path) for path in paths]

    return collate


def main() -> None:
    args = build_argparser().parse_args()
    validate_data_protocol(args)

    device = resolve_device(args.device)
    model_path = resolve_path(args.model_path)
    model_id = args.model_id or model_path.name
    processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForImageClassification.from_pretrained(
        model_path, local_files_only=True
    ).to(device)
    model.eval()

    source_dataset = ImageNetTxtDataset(args.train_root, args.train_label_file)
    dataset = select_subset(source_dataset, args.calibration_limit, seed=args.seed)
    loader_generator = torch.Generator().manual_seed(args.seed)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=args.formal_full_data,
        num_workers=args.num_workers,
        collate_fn=make_collate(processor),
        pin_memory=device.type == "cuda",
        generator=loader_generator,
    )

    trace = RunTrace.create(
        args.results_dir,
        f"{model_id}-distributions",
        {
            **vars(args),
            "model_path_resolved": str(model_path),
            "model_id_resolved": model_id,
            "device_resolved": str(device),
            "num_calibration_samples": len(dataset),
            "source_training_samples": len(source_dataset),
            "data_protocol": (
                "formal_full" if args.formal_full_data else "diagnostic_subset"
            ),
        },
    )
    trace.write_dataset_manifest(
        name="imagenet-train-calibration",
        root=args.train_root,
        samples=sample_records(dataset, args.manifest_limit),
        total_samples=len(dataset),
    )

    weight_rows = profile_weight_distributions(
        model,
        max_values_per_layer=args.max_weight_values_per_layer,
    )
    accumulator = ActivationDistributionAccumulator(
        max_values_per_layer=args.max_activation_values_per_layer
    )
    with torch.no_grad(), activation_distribution_hooks(model, accumulator):
        for inputs, _labels, _paths in dataloader:
            device_inputs = {
                key: value.to(device, non_blocking=True)
                if isinstance(value, torch.Tensor)
                else value
                for key, value in inputs.items()
            }
            model(**device_inputs)
    activation_rows = accumulator.rows()

    weight_layers = {str(row["layer_name"]) for row in weight_rows}
    activation_layers = {str(row["layer_name"]) for row in activation_rows}
    trace.write_csv("weight_distributions.csv", weight_rows)
    trace.write_csv("activation_distributions.csv", activation_rows)
    trace.write_json(
        "distribution_manifest.json",
        {
            "schema_version": 1,
            "track": "challenge",
            "model_id": model_id,
            "activation_split": args.split,
            "data_protocol": (
                "formal_full" if args.formal_full_data else "diagnostic_subset"
            ),
            "source_training_samples": len(source_dataset),
            "num_calibration_samples": len(dataset),
            "weight_layer_count": len(weight_layers),
            "activation_layer_count": len(activation_layers),
            "missing_activation_layers": sorted(weight_layers - activation_layers),
            "max_weight_values_per_layer": args.max_weight_values_per_layer,
            "max_activation_values_per_layer": (args.max_activation_values_per_layer),
            "activation_tensor": "mapped operator input",
            "full_stream_metrics": [
                "num_values_seen",
                "mean",
                "std",
                "absmax",
                "zero_fraction",
                "channel_range_cv",
                "token_range_cv",
            ],
            "bounded_sample_metrics": [
                "kurtosis",
                "tail_mass_3sigma",
                "q99_9_over_q50",
                "top_1pct_energy_share",
            ],
            "moments": "population",
            "group_range": "coefficient of variation of per-group absmax",
            "quantile_ratio": "absolute q99.9 divided by absolute q50",
            "zero_denominator_policy": "null value plus explicit flag",
        },
    )
    trace.finalize(
        required_artifacts={
            "weight_distributions.csv",
            "activation_distributions.csv",
            "distribution_manifest.json",
        }
    )
    print(trace.run_dir)


if __name__ == "__main__":
    main()
