from __future__ import annotations

import hashlib
import secrets

import torch


def _device_key(device: torch.device) -> str:
    device = torch.device(device)
    return f"{device.type}:{device.index if device.index is not None else 'default'}"


class LayerRandomStream:
    """Reproducible per-layer random state with static and dynamic lifetimes.

    Static draws are cached and model hardware state that remains fixed after
    mapping. Dynamic draws use persistent generators and advance once per read.
    Tags isolate independent mechanisms so adding one source does not shift the
    random sequence of another source.
    """

    def __init__(self, base_seed: int | None, layer_name: str):
        self.base_seed = base_seed
        self.layer_name = layer_name
        self._entropy_seed = secrets.randbits(63) if base_seed is None else base_seed
        self._static_cache: dict[
            tuple[str, tuple[int, ...], str, torch.dtype], torch.Tensor
        ] = {}
        self._dynamic_generators: dict[tuple[str, str], torch.Generator] = {}
        self._dynamic_draw_counts: dict[tuple[str, str], int] = {}

    def _seed(self, tag: str, device: torch.device, lifetime: str) -> int:
        payload = (
            f"{self._entropy_seed}:{self.layer_name}:{lifetime}:"
            f"{tag}:{_device_key(device)}"
        ).encode("utf-8")
        digest = hashlib.sha256(payload).digest()
        return int.from_bytes(digest[:8], byteorder="little") & ((1 << 63) - 1)

    def static_generator(self, *, device: torch.device, tag: str) -> torch.Generator:
        """Return a fresh generator that replays one static mechanism."""

        device = torch.device(device)
        generator = torch.Generator(device=device)
        generator.manual_seed(self._seed(tag, device, "static"))
        return generator

    def dynamic_generator(self, *, device: torch.device, tag: str) -> torch.Generator:
        """Return a persistent generator whose state advances across calls."""

        device = torch.device(device)
        key = (tag, _device_key(device))
        generator = self._dynamic_generators.get(key)
        if generator is None:
            generator = torch.Generator(device=device)
            generator.manual_seed(self._seed(tag, device, "dynamic"))
            self._dynamic_generators[key] = generator
            self._dynamic_draw_counts[key] = 0
        self._dynamic_draw_counts[key] += 1
        return generator

    def _static_draw(
        self,
        shape: tuple[int, ...],
        *,
        device: torch.device,
        dtype: torch.dtype,
        tag: str,
        normal: bool,
    ) -> torch.Tensor:
        device = torch.device(device)
        distribution = "normal" if normal else "uniform"
        cache_tag = f"{tag}:{distribution}"
        key = (cache_tag, tuple(shape), _device_key(device), dtype)
        value = self._static_cache.get(key)
        if value is None:
            generator = self.static_generator(device=device, tag=cache_tag)
            draw = torch.randn if normal else torch.rand
            value = draw(shape, device=device, dtype=dtype, generator=generator)
            self._static_cache[key] = value
        return value

    def randn_static(
        self,
        shape: tuple[int, ...],
        *,
        device: torch.device,
        dtype: torch.dtype,
        tag: str,
    ) -> torch.Tensor:
        return self._static_draw(
            shape, device=device, dtype=dtype, tag=tag, normal=True
        )

    def rand_static(
        self,
        shape: tuple[int, ...],
        *,
        device: torch.device,
        dtype: torch.dtype,
        tag: str,
    ) -> torch.Tensor:
        return self._static_draw(
            shape, device=device, dtype=dtype, tag=tag, normal=False
        )

    def randn_dynamic(
        self,
        shape: tuple[int, ...],
        *,
        device: torch.device,
        dtype: torch.dtype,
        tag: str,
    ) -> torch.Tensor:
        generator = self.dynamic_generator(device=device, tag=f"{tag}:normal")
        return torch.randn(shape, device=device, dtype=dtype, generator=generator)

    def rand_dynamic(
        self,
        shape: tuple[int, ...],
        *,
        device: torch.device,
        dtype: torch.dtype,
        tag: str,
    ) -> torch.Tensor:
        generator = self.dynamic_generator(device=device, tag=f"{tag}:uniform")
        return torch.rand(shape, device=device, dtype=dtype, generator=generator)

    def dynamic_draw_count(self, *, device: torch.device, tag: str) -> int:
        """Return the number of generator requests for diagnostics and tests."""

        key = (tag, _device_key(torch.device(device)))
        return self._dynamic_draw_counts.get(key, 0)
