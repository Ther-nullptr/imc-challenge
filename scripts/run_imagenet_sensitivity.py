#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, AutoModelForImageClassification

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from imc_challenge.backends import AIMCBackend, AIMCConfig, DIMCBackend, DIMCConfig
from imc_challenge.datasets import ImageNetTxtDataset, sample_records, select_subset
from imc_challenge.evaluation import capture_layer_outputs, evaluate_classifier, layer_drift_table
from imc_challenge.instrumentation import coverage_metric_fields, wrap_model
from imc_challenge.model_utils import resolve_device, resolve_path
from imc_challenge.trace import RunTrace


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ImageNet sensitivity analysis for AIMC/DIMC non-idealities.")
    parser.add_argument("--model-source", choices=["hf", "torchvision"], default="hf")
    parser.add_argument("--model-path", default="~/models/deit-tiny-patch16-224")
    parser.add_argument("--torchvision-weights", default="DEFAULT")
    parser.add_argument("--image-root", default="/data/ImageNet/ILSVRC2012_img_val")
    parser.add_argument("--label-file", default="/data/ImageNet/val.txt")
    parser.add_argument("--backend", choices=["aimc", "dimc"], default="aimc")
    parser.add_argument("--alphas", default="-0.5,-0.25,0,0.25,0.5")
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--gain-std", type=float, default=0.0)
    parser.add_argument("--offset-std", type=float, default=0.0)
    parser.add_argument("--drift-std", type=float, default=0.0)
    parser.add_argument("--adc-bits", type=int, default=None)
    parser.add_argument("--compensate", action="store_true")
    parser.add_argument("--activation-bits", type=int, default=8)
    parser.add_argument("--bit-flip-prob", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--results-dir", default="results/runs")
    parser.add_argument("--drift-batches", type=int, default=1)
    parser.add_argument("--max-drift-layers", type=int, default=64)
    return parser


class TorchvisionLogitsWrapper(nn.Module):
    """Expose torchvision classifier outputs through a Transformers-like logits field."""

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module

    def forward(self, pixel_values: torch.Tensor, **kwargs):
        return SimpleNamespace(logits=self.module(pixel_values))


def make_hf_collate(processor):
    def collate(raw_batch):
        images, labels, paths = zip(*raw_batch)
        inputs = processor(images=list(images), return_tensors="pt")
        return inputs, torch.tensor(labels, dtype=torch.long), [str(path) for path in paths]

    return collate


def make_torchvision_collate(transform):
    def collate(raw_batch):
        images, labels, paths = zip(*raw_batch)
        pixel_values = torch.stack([transform(image) for image in images])
        return {"pixel_values": pixel_values}, torch.tensor(labels, dtype=torch.long), [str(path) for path in paths]

    return collate


def load_classifier_and_collate(args, device: torch.device):
    if args.model_source == "hf":
        model_path = resolve_path(args.model_path)
        processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)

        def load_model():
            return AutoModelForImageClassification.from_pretrained(model_path, local_files_only=True).to(device)

        return load_model, make_hf_collate(processor), str(model_path)

    import torchvision.models as tv_models

    if not hasattr(tv_models, args.model_path):
        raise ValueError(f"Unknown torchvision model: {args.model_path}")
    constructor = getattr(tv_models, args.model_path)
    weights_enum = tv_models.get_model_weights(args.model_path)
    weights = None if args.torchvision_weights.lower() in {"", "none"} else weights_enum[args.torchvision_weights]
    transform = weights.transforms() if weights is not None else weights_enum.DEFAULT.transforms()

    def load_model():
        return TorchvisionLogitsWrapper(constructor(weights=weights)).to(device)

    return load_model, make_torchvision_collate(transform), f"torchvision:{args.model_path}:{args.torchvision_weights}"


def main() -> None:
    args = build_argparser().parse_args()
    device = resolve_device(args.device)
    dataset = ImageNetTxtDataset(args.image_root, args.label_file)
    dataset = select_subset(dataset, args.limit, args.seed)
    load_model, collate, model_id = load_classifier_and_collate(args, device)

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=lambda batch: batch,
        pin_memory=device.type == "cuda",
    )
    config = vars(args) | {"device_resolved": str(device), "model_path_resolved": model_id}
    trace = RunTrace.create(args.results_dir, f"imagenet-{args.backend}", config)
    trace.write_dataset_manifest("imagenet-val-subset", args.image_root, sample_records(dataset))

    drift_rows: list[dict[str, str | float]] = []
    alphas = parse_float_list(args.alphas) if args.backend == "aimc" else [0.0]
    for alpha in alphas:
        model = load_model()
        if args.backend == "aimc":
            backend = AIMCBackend(
                AIMCConfig(
                    alpha=alpha,
                    noise_std=args.noise_std,
                    gain_std=args.gain_std,
                    offset_std=args.offset_std,
                    drift_std=args.drift_std,
                    adc_bits=args.adc_bits,
                    compensate=args.compensate,
                    seed=args.seed,
                )
            )
        else:
            backend = DIMCBackend(
                DIMCConfig(
                    activation_bits=args.activation_bits,
                    bit_flip_prob=args.bit_flip_prob,
                    seed=args.seed,
                )
            )
        wrapped = wrap_model(model, backend)
        coverage = coverage_metric_fields(wrapped)
        metrics = evaluate_classifier(wrapped, dataloader, device, collate)
        row = {
            "backend": args.backend,
            "alpha": alpha,
            "activation_bits": args.activation_bits,
            "bit_flip_prob": args.bit_flip_prob,
            **coverage,
            **metrics,
        }
        trace.append_metric(row)
        print(row)

        if args.drift_batches > 0:
            clean_model = load_model()
            first_batch = next(iter(dataloader))
            inputs, _, _ = collate(first_batch)
            inputs = {key: value.to(device) for key, value in inputs.items()}
            clean_outputs = capture_layer_outputs(clean_model, inputs, max_layers=args.max_drift_layers)
            noisy_outputs = capture_layer_outputs(wrapped, inputs, max_layers=args.max_drift_layers)
            for drift in layer_drift_table(clean_outputs, noisy_outputs):
                drift_rows.append({"backend": args.backend, "alpha": alpha, **drift})

    if drift_rows:
        with (trace.run_dir / "layer_drift.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(drift_rows[0].keys()))
            writer.writeheader()
            writer.writerows(drift_rows)
    trace.finalize()
    print(f"run_dir={trace.run_dir}")


if __name__ == "__main__":
    main()
