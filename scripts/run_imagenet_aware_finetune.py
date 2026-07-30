#!/usr/bin/env python
# ruff: noqa: E402
from __future__ import annotations

import argparse
import copy
import math
import random
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoModelForImageClassification,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from imc_challenge.backends import AIMCBackend, AIMCConfig
from imc_challenge.datasets import ImageNetTxtDataset, sample_records, select_subset
from imc_challenge.evaluation import evaluate_classifier
from imc_challenge.instrumentation import (
    coverage_metric_fields,
    set_backend,
    wrap_model,
)
from imc_challenge.model_utils import resolve_device, resolve_path
from imc_challenge.trace import RunTrace


FORMAL_IMAGENET_TRAIN_SAMPLES = 1_281_167
FORMAL_IMAGENET_VALIDATION_SAMPLES = 50_000


def parse_optional_positive_int(value: str) -> int | None:
    if value.strip().lower() in {"none", "all", "full"}:
        return None
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive or 'none'")
    return parsed


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Nonlinearity-aware ImageNet fine-tuning."
    )
    parser.add_argument("--model-path", default="~/models/deit-tiny-patch16-224")
    parser.add_argument("--train-root", default="/data/ImageNet/train")
    parser.add_argument("--train-label-file", default="/data/ImageNet/train.txt")
    parser.add_argument("--val-root", default="/data/ImageNet/ILSVRC2012_img_val")
    parser.add_argument("--val-label-file", default="/data/ImageNet/val.txt")
    parser.add_argument(
        "--init", choices=["pretrained", "random"], default="pretrained"
    )
    parser.add_argument(
        "--mode",
        choices=["clean", "aware", "progressive", "compensated"],
        default="progressive",
    )
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--progressive-ramp-fraction", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-limit", type=parse_optional_positive_int, default=128)
    parser.add_argument("--val-limit", type=parse_optional_positive_int, default=128)
    parser.add_argument("--formal-full-data", action="store_true")
    parser.add_argument("--manifest-limit", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument(
        "--lr-scheduler", choices=["constant", "cosine"], default="cosine"
    )
    parser.add_argument("--consistency-weight", type=float, default=0.5)
    parser.add_argument("--distill-temperature", type=float, default=2.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--classifier-only", action="store_true")
    parser.add_argument(
        "--training-amp-dtype",
        choices=["none", "bfloat16"],
        default="bfloat16",
    )
    parser.add_argument(
        "--training-module-mode", choices=["train", "eval"], default="eval"
    )
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", default="results/runs")
    parser.add_argument("--save-checkpoint", action="store_true")
    return parser


def validate_data_protocol(
    args: argparse.Namespace, *, train_size: int, val_size: int
) -> str:
    eval_batch_size = args.eval_batch_size or args.batch_size
    if (
        args.epochs <= 0
        or args.batch_size <= 0
        or eval_batch_size <= 0
        or args.num_workers < 0
        or args.prefetch_factor <= 0
        or args.manifest_limit <= 0
        or args.log_interval <= 0
    ):
        raise ValueError("epochs, batch sizes, and logging controls must be positive")
    if (
        args.lr <= 0
        or args.weight_decay < 0
        or args.consistency_weight < 0
        or args.distill_temperature <= 0
        or args.max_grad_norm < 0
        or not 0 < args.progressive_ramp_fraction <= 1
    ):
        raise ValueError("optimizer and loss controls are invalid")
    if not args.formal_full_data:
        return "pilot_or_diagnostic"
    if args.mode == "compensated":
        raise ValueError("formal challenge runs forbid inverse compensation")
    if args.mode == "clean":
        raise ValueError("formal training must use a nonlinearity-aware mode")
    if args.train_limit is not None or args.val_limit is not None:
        raise ValueError("--formal-full-data rejects subset limits")
    if train_size != FORMAL_IMAGENET_TRAIN_SAMPLES:
        raise ValueError(
            "--formal-full-data requires exactly 1,281,167 ImageNet training samples"
        )
    if val_size != FORMAL_IMAGENET_VALIDATION_SAMPLES:
        raise ValueError(
            "--formal-full-data requires exactly 50,000 ImageNet validation samples"
        )
    if args.alpha <= 0:
        raise ValueError("formal nonlinearity-aware training requires alpha > 0")
    if args.classifier_only:
        raise ValueError("formal runs require all model parameters to be trainable")
    return "formal_full"


def scheduled_alpha(
    *,
    mode: str,
    target_alpha: float,
    global_step: int,
    total_steps: int,
    ramp_fraction: float = 1.0,
) -> float:
    if total_steps <= 0 or not 0 <= global_step < total_steps:
        raise ValueError("global step must lie inside a positive training schedule")
    if mode == "clean":
        return 0.0
    if mode == "progressive":
        ramp_steps = max(1, math.ceil(total_steps * ramp_fraction))
        progress = min(float(global_step + 1) / float(ramp_steps), 1.0)
        return target_alpha * progress
    return target_alpha


def use_clean_teacher(*, init: str, mode: str, consistency_weight: float) -> bool:
    return (
        init == "pretrained"
        and mode in {"aware", "progressive"}
        and consistency_weight > 0
    )


class ImageProcessorCollator:
    def __init__(self, processor) -> None:
        self.processor = processor

    def __call__(self, raw_batch):
        images, labels, paths = zip(*raw_batch)
        inputs = self.processor(images=list(images), return_tensors="pt")
        return (
            inputs,
            torch.tensor(labels, dtype=torch.long),
            [str(path) for path in paths],
        )


def identity_collate(batch):
    return batch


def make_data_loaders(
    *,
    train_dataset,
    val_dataset,
    batch_size: int,
    eval_batch_size: int,
    num_workers: int,
    prefetch_factor: int,
    pin_memory: bool,
    seed: int,
    collate_fn,
) -> tuple[DataLoader, DataLoader]:
    common_loader_options = {
        "num_workers": num_workers,
        "collate_fn": collate_fn,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        common_loader_options["prefetch_factor"] = prefetch_factor
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        **common_loader_options,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        **common_loader_options,
    )
    return train_loader, val_loader


def validate_formal_coverage(
    coverage: dict[str, int | float], *, formal_full_data: bool
) -> None:
    if not formal_full_data:
        return
    if (
        int(coverage["quantizable_modules"]) <= 0
        or int(coverage["unwrapped_modules"]) != 0
        or float(coverage["wrapped_module_ratio"]) != 1.0
    ):
        raise ValueError("--formal-full-data requires 100% eligible operator coverage")


def make_model(model_path: Path, init: str):
    if init == "pretrained":
        return AutoModelForImageClassification.from_pretrained(
            model_path, local_files_only=True
        )
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    return AutoModelForImageClassification.from_config(config)


def trainable_parameters(model: torch.nn.Module, classifier_only: bool):
    if not classifier_only:
        return model.parameters()
    for parameter in model.parameters():
        parameter.requires_grad = False
    for name, parameter in model.named_parameters():
        if "classifier" in name or "head" in name:
            parameter.requires_grad = True
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def distillation_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    student = student_logits.float() / temperature
    teacher = teacher_logits.float() / temperature
    return (
        F.kl_div(
            F.log_softmax(student, dim=-1),
            F.softmax(teacher, dim=-1),
            reduction="batchmean",
        )
        * temperature**2
    )


def training_autocast(device: torch.device, dtype_name: str):
    if dtype_name == "none" or device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def make_scheduler(optimizer: torch.optim.Optimizer, *, name: str, total_steps: int):
    if name == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _step: 1.0)

    def cosine(step: int) -> float:
        progress = min(float(step) / max(total_steps, 1), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, cosine)


def write_dataset_manifest(
    trace: RunTrace,
    *,
    filename: str,
    name: str,
    root: str,
    dataset,
    manifest_limit: int,
) -> None:
    trace.write_json(
        filename,
        {
            "name": name,
            "root": root,
            "num_samples": len(dataset),
            "manifested_samples": min(len(dataset), manifest_limit),
            "samples": sample_records(dataset, max_samples=manifest_limit),
        },
    )


def main() -> None:
    args = build_argparser().parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = resolve_device(args.device)
    model_path = resolve_path(args.model_path)
    processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)
    collate = ImageProcessorCollator(processor)

    full_train_dataset = ImageNetTxtDataset(args.train_root, args.train_label_file)
    full_val_dataset = ImageNetTxtDataset(args.val_root, args.val_label_file)
    data_protocol = validate_data_protocol(
        args,
        train_size=len(full_train_dataset),
        val_size=len(full_val_dataset),
    )
    train_dataset = select_subset(
        full_train_dataset,
        args.train_limit,
        args.seed,
    )
    val_dataset = select_subset(
        full_val_dataset,
        args.val_limit,
        args.seed,
    )
    train_loader, val_loader = make_data_loaders(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size or args.batch_size,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        pin_memory=device.type == "cuda",
        seed=args.seed,
        collate_fn=collate,
    )

    model = make_model(model_path, args.init).to(device)
    teacher = None
    if use_clean_teacher(
        init=args.init,
        mode=args.mode,
        consistency_weight=args.consistency_weight,
    ):
        teacher = copy.deepcopy(model).to(device).eval()
        for parameter in teacher.parameters():
            parameter.requires_grad = False

    coverage = {
        "quantizable_modules": 0,
        "wrapped_modules": 0,
        "unwrapped_modules": 0,
        "wrapped_module_ratio": 0.0,
    }
    if args.mode != "clean":
        wrap_model(
            model,
            AIMCBackend(
                AIMCConfig(
                    alpha=0.0 if args.mode == "progressive" else args.alpha,
                    compensate=args.mode == "compensated",
                    seed=args.seed,
                )
            ),
        )
        coverage = coverage_metric_fields(model)
        validate_formal_coverage(coverage, formal_full_data=args.formal_full_data)

    config = vars(args) | {
        "device_resolved": str(device),
        "model_path_resolved": str(model_path),
        "data_protocol": data_protocol,
        "train_dataset_size": len(train_dataset),
        "validation_dataset_size": len(val_dataset),
        "clean_teacher": teacher is not None,
        **coverage,
    }
    trace = RunTrace.create(args.results_dir, f"imagenet-finetune-{args.mode}", config)
    write_dataset_manifest(
        trace,
        filename="train_dataset_manifest.json",
        name=(
            "imagenet-train-full"
            if data_protocol == "formal_full"
            else "imagenet-train-subset"
        ),
        root=args.train_root,
        dataset=train_dataset,
        manifest_limit=args.manifest_limit,
    )
    write_dataset_manifest(
        trace,
        filename="validation_dataset_manifest.json",
        name=(
            "imagenet-validation-full"
            if data_protocol == "formal_full"
            else "imagenet-validation-subset"
        ),
        root=args.val_root,
        dataset=val_dataset,
        manifest_limit=args.manifest_limit,
    )

    optimizer = torch.optim.AdamW(
        trainable_parameters(model, args.classifier_only),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    total_steps = args.epochs * len(train_loader)
    scheduler = make_scheduler(
        optimizer, name=args.lr_scheduler, total_steps=total_steps
    )
    training_curve: list[dict[str, float | int]] = []
    samples_seen = 0
    epoch_train_loss = 0.0
    for epoch in range(args.epochs):
        if args.training_module_mode == "train":
            model.train()
        else:
            model.eval()
        epoch_loss_sum = 0.0
        epoch_samples = 0
        for step, (inputs, labels, _) in enumerate(train_loader):
            global_step = epoch * len(train_loader) + step
            alpha = scheduled_alpha(
                mode=args.mode,
                target_alpha=args.alpha,
                global_step=global_step,
                total_steps=total_steps,
                ramp_fraction=args.progressive_ramp_fraction,
            )
            if args.mode != "clean":
                set_backend(
                    model,
                    AIMCBackend(
                        AIMCConfig(
                            alpha=alpha,
                            compensate=args.mode == "compensated",
                            seed=args.seed,
                        )
                    ),
                )
            inputs = {
                key: value.to(device, non_blocking=True)
                for key, value in inputs.items()
            }
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with training_autocast(device, args.training_amp_dtype):
                logits = model(**inputs).logits
                ce_loss = F.cross_entropy(logits.float(), labels)
                consistency_loss = torch.zeros((), device=device)
                if teacher is not None:
                    with torch.no_grad():
                        teacher_logits = teacher(**inputs).logits
                    consistency_loss = distillation_kl(
                        logits,
                        teacher_logits,
                        args.distill_temperature,
                    )
                loss = ce_loss + args.consistency_weight * consistency_loss
            loss.backward()
            if args.max_grad_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()

            batch_samples = labels.numel()
            samples_seen += batch_samples
            epoch_samples += batch_samples
            epoch_loss_sum += float(loss.item()) * batch_samples
            if global_step % args.log_interval == 0 or global_step + 1 == total_steps:
                row = {
                    "epoch": epoch,
                    "global_step": global_step,
                    "alpha": alpha,
                    "samples_seen": samples_seen,
                    "batch_loss": float(loss.item()),
                    "batch_ce_loss": float(ce_loss.item()),
                    "batch_consistency_loss": float(consistency_loss.item()),
                    "running_train_loss": epoch_loss_sum / max(epoch_samples, 1),
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                }
                training_curve.append(row)
                print(row, flush=True)
        epoch_train_loss = epoch_loss_sum / max(epoch_samples, 1)

    expected_samples_seen = args.epochs * len(train_dataset)
    if args.formal_full_data and samples_seen != expected_samples_seen:
        raise RuntimeError(
            f"formal training saw {samples_seen} samples, expected "
            f"{expected_samples_seen}"
        )
    trace.write_csv("training_curve.csv", training_curve)

    evaluation_paths = [("clean", 0.0)]
    if args.mode != "clean":
        evaluation_paths.append(("hardware", args.alpha))
    for evaluation_path, alpha in evaluation_paths:
        if args.mode != "clean":
            set_backend(
                model,
                AIMCBackend(
                    AIMCConfig(
                        alpha=alpha,
                        compensate=args.mode == "compensated",
                        seed=args.seed,
                    )
                ),
            )
        metrics = evaluate_classifier(model, val_loader, device, identity_collate)
        row = {
            "evaluation_path": evaluation_path,
            "backend": "clean" if evaluation_path == "clean" else "aimc",
            "mode": args.mode,
            "init": args.init,
            "alpha": alpha,
            "seed": args.seed,
            "data_protocol": data_protocol,
            "train_samples_per_epoch": len(train_dataset),
            "train_samples_seen": samples_seen,
            "epochs": args.epochs,
            "train_loss": epoch_train_loss,
            "clean_teacher": teacher is not None,
            **coverage,
            **metrics,
        }
        trace.append_metric(row)
        print(row, flush=True)

    if args.save_checkpoint:
        torch.save(model.state_dict(), trace.run_dir / "model_state.pt")
    required = [
        "metrics.csv",
        "training_curve.csv",
        "train_dataset_manifest.json",
        "validation_dataset_manifest.json",
    ]
    if args.save_checkpoint:
        required.append("model_state.pt")
    trace.finalize(required)
    print(f"run_dir={trace.run_dir}", flush=True)


if __name__ == "__main__":
    main()
