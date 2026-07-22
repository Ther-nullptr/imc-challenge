from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from .instrumentation import DEFAULT_TARGET_TYPES, NonIdealWrapper
from .metrics import topk_accuracy


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    collate_to_inputs: Callable[[Any], tuple[dict[str, torch.Tensor], torch.Tensor, list[str]]],
) -> dict[str, float | int]:
    model.eval()
    total = 0
    loss_sum = 0.0
    top1_sum = 0.0
    top5_sum = 0.0
    for raw_batch in dataloader:
        inputs, labels, _ = collate_to_inputs(raw_batch)
        inputs = _move_batch(inputs, device)
        labels = labels.to(device, non_blocking=True)
        logits = model(**inputs).logits
        loss = F.cross_entropy(logits, labels, reduction="sum")
        top1, top5 = topk_accuracy(logits, labels, topk=(1, min(5, logits.shape[1])))
        batch_size = labels.numel()
        total += batch_size
        loss_sum += float(loss.item())
        top1_sum += top1 * batch_size
        top5_sum += top5 * batch_size
    return {
        "num_samples": total,
        "loss": loss_sum / max(total, 1),
        "top1": top1_sum / max(total, 1),
        "top5": top5_sum / max(total, 1),
    }


def _recordable_module(module: nn.Module) -> bool:
    return isinstance(module, NonIdealWrapper) or isinstance(module, DEFAULT_TARGET_TYPES)


@torch.no_grad()
def capture_layer_outputs(
    model: nn.Module,
    inputs: dict[str, torch.Tensor],
    max_layers: int | None = None,
) -> dict[str, torch.Tensor]:
    outputs: dict[str, torch.Tensor] = {}
    handles = []
    for name, module in model.named_modules():
        if name.endswith(".module"):
            continue
        if not _recordable_module(module):
            continue
        if max_layers is not None and len(handles) >= max_layers:
            break

        def hook(_module, _args, out, layer_name=name):
            tensor = out[0] if isinstance(out, tuple) else out
            if torch.is_tensor(tensor):
                outputs[layer_name] = tensor.detach().float().cpu()

        handles.append(module.register_forward_hook(hook))
    try:
        model.eval()
        model(**inputs)
    finally:
        for handle in handles:
            handle.remove()
    return outputs


def layer_drift_table(
    clean_outputs: dict[str, torch.Tensor],
    noisy_outputs: dict[str, torch.Tensor],
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    cumulative_mse = 0.0
    for name in clean_outputs:
        if name not in noisy_outputs:
            continue
        clean = clean_outputs[name].reshape(-1)
        noisy = noisy_outputs[name].reshape(-1)
        if clean.numel() != noisy.numel():
            continue
        diff = noisy - clean
        mse = float(diff.pow(2).mean().item())
        cumulative_mse += mse
        cosine = float(F.cosine_similarity(clean, noisy, dim=0).item()) if clean.numel() else 0.0
        rows.append(
            {
                "layer": name,
                "clean_mean": float(clean.mean().item()),
                "clean_std": float(clean.std(unbiased=False).item()),
                "noisy_mean": float(noisy.mean().item()),
                "noisy_std": float(noisy.std(unbiased=False).item()),
                "mae": float(diff.abs().mean().item()),
                "mse": mse,
                "cosine": cosine,
                "cumulative_mse": cumulative_mse,
            }
        )
    return rows


def average_metric_dicts(items: list[dict[str, float | int]]) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for item in items:
        for key, value in item.items():
            grouped[key].append(float(value))
    return {key: sum(values) / len(values) for key, values in grouped.items()}
