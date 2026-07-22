from __future__ import annotations

import torch
import torch.nn.functional as F


def topk_accuracy(
    logits: torch.Tensor,
    target: torch.Tensor,
    topk: tuple[int, ...] = (1, 5),
) -> list[float]:
    """Return top-k accuracy percentages for a batch."""
    if logits.ndim != 2:
        raise ValueError("logits must have shape [batch, classes]")
    if target.ndim != 1:
        target = target.view(-1)
    maxk = min(max(topk), logits.shape[1])
    _, pred = logits.topk(maxk, dim=1)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    result: list[float] = []
    for k in topk:
        kk = min(k, logits.shape[1])
        correct_k = correct[:kk].reshape(-1).float().sum().item()
        result.append(correct_k * 100.0 / target.numel())
    return result


def classification_metrics(logits: torch.Tensor, target: torch.Tensor) -> dict[str, float | int]:
    top1, top5 = topk_accuracy(logits, target, topk=(1, min(5, logits.shape[1])))
    loss = F.cross_entropy(logits, target).item()
    return {
        "num_samples": int(target.numel()),
        "loss": float(loss),
        "top1": float(top1),
        "top5": float(top5),
    }
