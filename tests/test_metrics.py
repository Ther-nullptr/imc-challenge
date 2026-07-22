import torch

from imc_challenge.metrics import classification_metrics, topk_accuracy


def test_topk_accuracy_reports_percentages():
    logits = torch.tensor([[0.1, 0.9, 0.0], [0.8, 0.1, 0.2]])
    target = torch.tensor([1, 2])

    top1, top2 = topk_accuracy(logits, target, topk=(1, 2))

    assert top1 == 50.0
    assert top2 == 100.0


def test_classification_metrics_includes_loss_and_batch_size():
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    target = torch.tensor([0, 1])

    metrics = classification_metrics(logits, target)

    assert metrics["num_samples"] == 2
    assert metrics["top1"] == 100.0
    assert metrics["loss"] < 0.2
