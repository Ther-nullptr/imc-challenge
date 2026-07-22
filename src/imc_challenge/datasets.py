from __future__ import annotations

import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset, Subset


class ImageNetTxtDataset(Dataset):
    """ImageNet-style dataset backed by a two-column txt file: path label."""

    def __init__(self, image_root: str | Path, label_file: str | Path):
        self.image_root = Path(image_root)
        self.label_file = Path(label_file)
        self.samples: list[tuple[Path, int]] = []
        for line_no, raw in enumerate(self.label_file.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"Invalid label line {line_no}: {raw!r}")
            rel_path = " ".join(parts[:-1])
            label = int(parts[-1])
            self.samples.append((self.image_root / rel_path, label))
        if not self.samples:
            raise ValueError(f"No samples found in {self.label_file}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        return image, label, path


def select_subset(dataset: Dataset, limit: int | None, seed: int = 0) -> Dataset:
    """Select a deterministic random subset without mutating the source dataset."""
    if limit is None or limit >= len(dataset):
        return dataset
    if limit <= 0:
        raise ValueError("limit must be positive")
    rng = random.Random(seed)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    return Subset(dataset, indices[:limit])


def sample_records(dataset: Dataset, max_samples: int = 128) -> list[dict[str, str | int]]:
    """Return trace-friendly records for a dataset or subset."""
    records: list[dict[str, str | int]] = []
    count = min(len(dataset), max_samples)
    for idx in range(count):
        _, label, path = dataset[idx]
        records.append({"index": idx, "path": str(path), "label": int(label)})
    return records
