#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from imc_challenge.backends import AIMCBackend, AIMCConfig
from imc_challenge.datasets import ImageNetTxtDataset, sample_records, select_subset
from imc_challenge.evaluation import evaluate_classifier
from imc_challenge.instrumentation import set_backend, wrap_model
from imc_challenge.model_utils import resolve_device, resolve_path
from imc_challenge.trace import RunTrace


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Nonlinearity-aware ImageNet fine-tuning.")
    parser.add_argument("--model-path", default="~/models/deit-tiny-patch16-224")
    parser.add_argument("--train-root", default="/data/ImageNet/train")
    parser.add_argument("--train-label-file", default="/data/ImageNet/train.txt")
    parser.add_argument("--val-root", default="/data/ImageNet/ILSVRC2012_img_val")
    parser.add_argument("--val-label-file", default="/data/ImageNet/val.txt")
    parser.add_argument("--init", choices=["pretrained", "random"], default="pretrained")
    parser.add_argument("--mode", choices=["clean", "aware", "progressive", "compensated"], default="progressive")
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-limit", type=int, default=128)
    parser.add_argument("--val-limit", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--consistency-weight", type=float, default=0.5)
    parser.add_argument("--classifier-only", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", default="results/runs")
    return parser


def make_model(model_path: Path, init: str):
    if init == "pretrained":
        return AutoModelForImageClassification.from_pretrained(model_path, local_files_only=True)
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    return AutoModelForImageClassification.from_config(config)


def trainable_parameters(model: torch.nn.Module, classifier_only: bool):
    if not classifier_only:
        return model.parameters()
    for param in model.parameters():
        param.requires_grad = False
    for name, param in model.named_parameters():
        if "classifier" in name or "head" in name:
            param.requires_grad = True
    return [param for param in model.parameters() if param.requires_grad]


def main() -> None:
    args = build_argparser().parse_args()
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    model_path = resolve_path(args.model_path)
    processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)

    def collate(raw_batch):
        images, labels, paths = zip(*raw_batch)
        inputs = processor(images=list(images), return_tensors="pt")
        return inputs, torch.tensor(labels, dtype=torch.long), [str(path) for path in paths]

    train_dataset = select_subset(
        ImageNetTxtDataset(args.train_root, args.train_label_file),
        args.train_limit,
        args.seed,
    )
    val_dataset = select_subset(
        ImageNetTxtDataset(args.val_root, args.val_label_file),
        args.val_limit,
        args.seed,
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: b)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=lambda b: b)
    model = make_model(model_path, args.init).to(device)
    teacher = None
    if args.mode in {"aware", "progressive"} and args.consistency_weight > 0:
        teacher = copy.deepcopy(model).to(device).eval()
        for param in teacher.parameters():
            param.requires_grad = False
    if args.mode != "clean":
        initial_backend = AIMCBackend(AIMCConfig(alpha=0.0, compensate=args.mode == "compensated", seed=args.seed))
        wrap_model(model, initial_backend)
    optimizer = torch.optim.AdamW(trainable_parameters(model, args.classifier_only), lr=args.lr)

    trace = RunTrace.create(args.results_dir, f"imagenet-finetune-{args.mode}", vars(args))
    trace.write_dataset_manifest("imagenet-train-subset", args.train_root, sample_records(train_dataset))
    for epoch in range(args.epochs):
        if args.mode == "progressive":
            alpha = args.alpha * float(epoch + 1) / max(args.epochs, 1)
        elif args.mode in {"aware", "compensated"}:
            alpha = args.alpha
        else:
            alpha = 0.0
        if args.mode != "clean":
            set_backend(model, AIMCBackend(AIMCConfig(alpha=alpha, compensate=args.mode == "compensated", seed=args.seed)))
        model.train()
        total_loss = 0.0
        total = 0
        for raw_batch in train_loader:
            inputs, labels, _ = collate(raw_batch)
            inputs = {key: value.to(device) for key, value in inputs.items()}
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(**inputs).logits
            loss = F.cross_entropy(logits, labels)
            if teacher is not None:
                with torch.no_grad():
                    teacher_logits = teacher(**inputs).logits
                loss = loss + args.consistency_weight * F.kl_div(
                    F.log_softmax(logits, dim=-1),
                    F.softmax(teacher_logits, dim=-1),
                    reduction="batchmean",
                )
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * labels.numel()
            total += labels.numel()
        metrics = evaluate_classifier(model, val_loader, device, collate)
        trace.append_metric({"epoch": epoch, "alpha": alpha, "train_loss": total_loss / max(total, 1), **metrics})
        print({"epoch": epoch, "alpha": alpha, **metrics})
    trace.finalize()
    print(f"run_dir={trace.run_dir}")


if __name__ == "__main__":
    main()
