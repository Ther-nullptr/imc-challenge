from __future__ import annotations

from pathlib import Path

import torch


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def resolve_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def make_backend(kind: str, **kwargs):
    from .backends import AIMCBackend, AIMCConfig, DIMCBackend, DIMCConfig

    if kind == "aimc":
        allowed = AIMCConfig.__dataclass_fields__.keys()
        return AIMCBackend(AIMCConfig(**{k: v for k, v in kwargs.items() if k in allowed}))
    if kind == "dimc":
        allowed = DIMCConfig.__dataclass_fields__.keys()
        return DIMCBackend(DIMCConfig(**{k: v for k, v in kwargs.items() if k in allowed}))
    raise ValueError(f"Unknown backend kind: {kind}")
