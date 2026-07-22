from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch


def _absmax_scale(
    x: torch.Tensor,
    qmax: int,
    per_channel_axis: int | None = None,
    per_row: bool = False,
    eps: float = 1e-12,
) -> torch.Tensor:
    if per_channel_axis is not None and per_row:
        raise ValueError("per_channel_axis and per_row are mutually exclusive")
    if per_row:
        scale = x.detach().abs().amax(dim=-1, keepdim=True) / max(qmax, 1)
    elif per_channel_axis is None:
        scale = x.detach().abs().amax() / max(qmax, 1)
    else:
        axis = per_channel_axis if per_channel_axis >= 0 else x.ndim + per_channel_axis
        reduce_dims = tuple(dim for dim in range(x.ndim) if dim != axis)
        scale = x.detach().abs().amax(dim=reduce_dims, keepdim=True) / max(qmax, 1)
    return scale.clamp_min(eps)


def quantize_symmetric(
    x: torch.Tensor,
    bits: int,
    per_channel_axis: int | None = None,
    per_row: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return signed integer quantization codes and scale."""
    if bits <= 1:
        raise ValueError(
            "bits must be greater than one for signed symmetric quantization"
        )
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    scale = _absmax_scale(x, qmax, per_channel_axis, per_row)
    q = torch.round(x / scale).clamp(qmin, qmax).to(torch.int32)
    return q, scale


def dequantize_symmetric(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.to(dtype=scale.dtype) * scale


def fake_quantize(
    x: torch.Tensor,
    bits: int,
    per_channel_axis: int | None = None,
    per_row: bool = False,
) -> torch.Tensor:
    """Straight-through-estimator fake quantization."""
    q, scale = quantize_symmetric(
        x,
        bits=bits,
        per_channel_axis=per_channel_axis,
        per_row=per_row,
    )
    y = dequantize_symmetric(q, scale.to(device=x.device, dtype=x.dtype))
    return x + (y - x).detach()


def fake_quantize_static_range(
    x: torch.Tensor,
    bits: int,
    clip: float | torch.Tensor,
) -> torch.Tensor:
    """STE symmetric quantization with a range fixed independently of the batch."""

    if bits <= 1:
        raise ValueError("bits must be greater than one")
    qmax = (1 << (bits - 1)) - 1
    clip_t = torch.as_tensor(clip, device=x.device, dtype=x.dtype).clamp_min(1e-12)
    scale = clip_t / qmax
    bounded = x.clamp(-clip_t, clip_t)
    codes = torch.round(bounded / scale).clamp(-qmax, qmax)
    quantized = codes * scale
    return x + (quantized - x).detach()


def raoq_activation_shift(
    x: torch.Tensor,
    bits: int,
    *,
    per_row: bool = False,
    minimum: float | torch.Tensor | None = None,
    maximum: float | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return shifted signed array values and their digital correction.

    The affine activation is encoded with unsigned codes, shifted by the
    midpoint into the signed array range, and corrected after ADC conversion.
    Their sum reconstructs the affine fake-quantized activation.
    """

    if bits <= 1:
        raise ValueError("bits must be greater than one")
    if (minimum is None) != (maximum is None):
        raise ValueError("minimum and maximum must be provided together")
    working = x.detach().to(torch.float32)
    if minimum is not None and maximum is not None:
        minimum = torch.as_tensor(minimum, device=x.device, dtype=torch.float32)
        maximum = torch.as_tensor(maximum, device=x.device, dtype=torch.float32)
        if torch.any(maximum <= minimum):
            raise ValueError("maximum must be greater than minimum")
    elif per_row:
        minimum = working.amin(dim=-1, keepdim=True)
        maximum = working.amax(dim=-1, keepdim=True)
    else:
        minimum = working.amin()
        maximum = working.amax()
    qmax = (1 << bits) - 1
    center = 1 << (bits - 1)
    scale = ((maximum - minimum) / qmax).clamp_min(1e-12)
    unsigned_codes = torch.round((working - minimum) / scale).clamp(0, qmax)
    shifted = ((unsigned_codes - center) * scale).to(dtype=x.dtype)
    shifted_ste = x + (shifted - x).detach()
    correction = (minimum + center * scale).to(device=x.device, dtype=x.dtype)
    return shifted_ste, correction


@dataclass(frozen=True)
class ADCQuantizationResult:
    value: torch.Tensor
    codes: torch.Tensor
    step: torch.Tensor
    effective_step: torch.Tensor
    saturated: torch.Tensor
    low_saturated: torch.Tensor
    high_saturated: torch.Tensor
    qmin: int
    qmax: int


def adc_quantize(
    x: torch.Tensor,
    bits: int,
    mode: Literal["dynamic", "fixed"] = "dynamic",
    clip: float | torch.Tensor | None = None,
    step: float | torch.Tensor | None = None,
    gain_shift: int = 0,
    code_transform: Callable[[torch.Tensor, int, int], torch.Tensor] | None = None,
    ste: bool = True,
) -> ADCQuantizationResult:
    """Quantize an ADC input and expose its signed codes and saturation mask.

    ``gain_shift`` applies a power-of-two analog gain before conversion and the
    reciprocal digital shift after conversion. It changes the effective range
    without changing the ADC precision or codebook.
    """

    if bits <= 1:
        raise ValueError("bits must be greater than one")
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    if mode == "dynamic":
        if clip is not None or step is not None:
            raise ValueError("dynamic ADC derives its range from the current tensor")
        step_t = _absmax_scale(x, qmax).to(device=x.device, dtype=x.dtype)
    elif mode == "fixed":
        if step is None:
            if clip is None:
                raise ValueError("fixed ADC quantization requires clip or step")
            clip_t = torch.as_tensor(clip, device=x.device, dtype=x.dtype).clamp_min(
                1e-12
            )
            step_t = clip_t / max(qmax, 1)
        else:
            step_t = torch.as_tensor(step, device=x.device, dtype=x.dtype).clamp_min(
                1e-12
            )
    else:
        raise ValueError(f"unsupported adc quantization mode: {mode}")

    gain_t = torch.as_tensor(2.0**gain_shift, device=x.device, dtype=x.dtype)
    analog_codes = x * gain_t / step_t
    if code_transform is not None:
        analog_codes = code_transform(analog_codes, qmin, qmax)
    raw_codes = torch.round(analog_codes)
    low_saturated = raw_codes < qmin
    high_saturated = raw_codes > qmax
    saturated = low_saturated | high_saturated
    codes = raw_codes.clamp(qmin, qmax).to(torch.int32)
    quantized = codes.to(dtype=x.dtype) * step_t / gain_t
    value = x + (quantized - x).detach() if ste else quantized
    return ADCQuantizationResult(
        value=value,
        codes=codes,
        step=step_t,
        effective_step=step_t / gain_t,
        saturated=saturated,
        low_saturated=low_saturated,
        high_saturated=high_saturated,
        qmin=qmin,
        qmax=qmax,
    )


def adc_fake_quantize(
    x: torch.Tensor,
    bits: int | None,
    mode: Literal["dynamic", "fixed"] = "dynamic",
    clip: float | torch.Tensor | None = None,
    step: float | torch.Tensor | None = None,
) -> torch.Tensor:
    """Straight-through ADC output quantization.

    ``dynamic`` keeps the legacy simulation behavior and derives the scale from
    the current tensor. ``fixed`` models a hardware ADC whose step/clipping are
    set before inference, as in RAOQ-style IMC output quantization.
    """
    if bits is None:
        return x
    return adc_quantize(x, bits=bits, mode=mode, clip=clip, step=step).value
