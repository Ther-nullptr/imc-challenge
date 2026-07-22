from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from .nonlinearity import (
    Granularity,
    cubic_nonlinearity,
    inverse_cubic_nonlinearity,
    tensor_absmax,
)
from .quantization import adc_fake_quantize
from .random_state import LayerRandomStream


def uniform_quantize(
    x: torch.Tensor,
    bits: int,
    clip: float | torch.Tensor | None = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Uniformly quantize to 2**bits levels over [-clip, clip]."""
    if bits <= 0:
        raise ValueError("bits must be positive")
    if clip is None:
        clip_t = tensor_absmax(x).to(device=x.device, dtype=x.dtype).clamp_min(eps)
    else:
        clip_t = torch.as_tensor(clip, device=x.device, dtype=x.dtype).clamp_min(eps)
    levels = (1 << bits) - 1
    clamped = x.clamp(-clip_t, clip_t)
    q = torch.round((clamped + clip_t) / (2.0 * clip_t) * levels)
    return q / levels * (2.0 * clip_t) - clip_t


@dataclass(frozen=True)
class AIMCConfig:
    """Analog IMC input-path and readout non-ideality configuration."""

    alpha: float = 0.0
    granularity: Granularity = "tensor"
    channel_axis: int = 1
    noise_std: float = 0.0
    gain_std: float = 0.0
    offset_std: float = 0.0
    drift_std: float = 0.0
    adc_bits: int | None = None
    adc_mode: Literal["dynamic", "fixed"] = "dynamic"
    adc_clip: float | None = None
    adc_step: float | None = None
    compensate: bool = False
    seed: int | None = None


class AIMCBackend:
    """Analog IMC backend for activation-input distortion.

    The backend composes a deterministic cubic response with optional stochastic
    gain, offset, drift/read noise, and ADC quantization.  Compensation applies
    a cubic inverse before the simulated analog response.
    """

    def __init__(self, config: AIMCConfig):
        self.config = config
        self._random_streams: dict[tuple[int | None, str], LayerRandomStream] = {}

    def _random_stream(self, layer_name: str | None) -> LayerRandomStream:
        name = layer_name or "__unnamed_input__"
        key = (self.config.seed, name)
        stream = self._random_streams.get(key)
        if stream is None:
            stream = LayerRandomStream(self.config.seed, name)
            self._random_streams[key] = stream
        return stream

    def apply_input(
        self, x: torch.Tensor, layer_name: str | None = None
    ) -> torch.Tensor:
        cfg = self.config
        if cfg.compensate:
            analog_in = inverse_cubic_nonlinearity(
                x,
                alpha=cfg.alpha,
                granularity=cfg.granularity,
                channel_axis=cfg.channel_axis,
            )
        else:
            analog_in = x
        y = cubic_nonlinearity(
            analog_in,
            alpha=cfg.alpha,
            granularity=cfg.granularity,
            channel_axis=cfg.channel_axis,
        )
        random_stream = self._random_stream(layer_name)
        scale = tensor_absmax(
            x, granularity=cfg.granularity, channel_axis=cfg.channel_axis
        ).to(device=x.device, dtype=x.dtype)
        if cfg.gain_std:
            gain = random_stream.randn_static(
                tuple(y.shape),
                device=y.device,
                dtype=y.dtype,
                tag="gain_mismatch",
            )
            y = y * (1.0 + cfg.gain_std * gain)
        if cfg.drift_std:
            y = y * (1.0 + cfg.drift_std)
        if cfg.offset_std:
            offset = random_stream.randn_static(
                tuple(y.shape),
                device=y.device,
                dtype=y.dtype,
                tag="offset_mismatch",
            )
            y = y + cfg.offset_std * scale * offset
        if cfg.noise_std:
            noise = random_stream.randn_dynamic(
                tuple(y.shape),
                device=y.device,
                dtype=y.dtype,
                tag="read_noise",
            )
            y = y + cfg.noise_std * scale * noise
        if cfg.adc_bits is not None:
            if cfg.adc_mode == "dynamic":
                y = uniform_quantize(y, cfg.adc_bits, cfg.adc_clip)
            else:
                y = adc_fake_quantize(
                    y,
                    cfg.adc_bits,
                    mode=cfg.adc_mode,
                    clip=cfg.adc_clip,
                    step=cfg.adc_step,
                )
        return y


@dataclass(frozen=True)
class DIMCConfig:
    """Digital IMC bit-level activation model."""

    activation_bits: int = 8
    bit_flip_prob: float = 0.0
    stuck_at_prob: float = 0.0
    stuck_at_value: Literal[0, 1] = 0
    clip: float | None = None
    seed: int | None = None


class DIMCBackend:
    """Digital IMC backend using explicit activation bit-slice perturbations."""

    def __init__(self, config: DIMCConfig):
        self.config = config
        self._random_streams: dict[tuple[int | None, str], LayerRandomStream] = {}

    def _random_stream(self, layer_name: str | None) -> LayerRandomStream:
        name = layer_name or "__unnamed_input__"
        key = (self.config.seed, name)
        stream = self._random_streams.get(key)
        if stream is None:
            stream = LayerRandomStream(self.config.seed, name)
            self._random_streams[key] = stream
        return stream

    def apply_input(
        self, x: torch.Tensor, layer_name: str | None = None
    ) -> torch.Tensor:
        cfg = self.config
        if cfg.activation_bits <= 0:
            raise ValueError("activation_bits must be positive")
        random_stream = self._random_stream(layer_name)
        clip = (
            torch.as_tensor(cfg.clip, device=x.device, dtype=x.dtype)
            if cfg.clip is not None
            else tensor_absmax(x).to(device=x.device, dtype=x.dtype)
        ).clamp_min(1e-12)
        levels = (1 << cfg.activation_bits) - 1
        q = torch.round((x.clamp(-clip, clip) + clip) / (2.0 * clip) * levels).to(
            torch.int64
        )
        if cfg.bit_flip_prob:
            for bit in range(cfg.activation_bits):
                mask = (
                    random_stream.rand_dynamic(
                        tuple(x.shape),
                        device=x.device,
                        dtype=torch.float32,
                        tag=f"activation_bit_flip:{bit}",
                    )
                    < cfg.bit_flip_prob
                )
                q = torch.bitwise_xor(q, mask.to(torch.int64) << bit)
        if cfg.stuck_at_prob:
            for bit in range(cfg.activation_bits):
                mask = (
                    random_stream.rand_static(
                        tuple(x.shape),
                        device=x.device,
                        dtype=torch.float32,
                        tag=f"activation_stuck_at:{bit}",
                    )
                    < cfg.stuck_at_prob
                )
                if cfg.stuck_at_value:
                    q = torch.bitwise_or(q, mask.to(torch.int64) << bit)
                else:
                    q = torch.bitwise_and(q, ~(mask.to(torch.int64) << bit))
        q = q.clamp(0, levels).to(dtype=x.dtype)
        return q / levels * (2.0 * clip) - clip
