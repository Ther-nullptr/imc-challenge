from __future__ import annotations

from typing import Literal

import torch

from .nonlinearity import cubic_nonlinearity
from .quantization import ADCQuantizationResult, adc_quantize, fake_quantize

CubicGranularity = Literal["tensor", "channel"]

try:  # pragma: no cover - import availability is environment dependent
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _fake_quant_cubic_kernel(
        x_ptr,
        y_ptr,
        n_elements: tl.constexpr,
        qscale,
        qmin,
        qmax,
        cubic_scale,
        alpha,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        q = tl.floor(x / qscale + 0.5)
        q = tl.minimum(tl.maximum(q, qmin), qmax)
        xq = q * qscale
        z = xq / cubic_scale
        y = (alpha * z * z * z + (1.0 - alpha) * z) * cubic_scale
        tl.store(y_ptr + offsets, y, mask=mask)

    @triton.jit
    def _fake_quant_cubic_channel_kernel(
        x_ptr,
        channel_scale_ptr,
        y_ptr,
        n_elements: tl.constexpr,
        qscale,
        qmin,
        qmax,
        alpha,
        channel_stride: tl.constexpr,
        channels: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        q = tl.floor(x / qscale + 0.5)
        q = tl.minimum(tl.maximum(q, qmin), qmax)
        xq = q * qscale
        channel = (offsets // channel_stride) % channels
        cubic_scale = tl.load(channel_scale_ptr + channel, mask=mask, other=1.0)
        z = xq / cubic_scale
        y = (alpha * z * z * z + (1.0 - alpha) * z) * cubic_scale
        tl.store(y_ptr + offsets, y, mask=mask)

    @triton.jit
    def _fixed_adc_kernel(
        x_ptr,
        step_ptr,
        quantized_ptr,
        codes_ptr,
        low_saturated_ptr,
        high_saturated_ptr,
        n_elements: tl.constexpr,
        step_elements: tl.constexpr,
        gain,
        qmin,
        qmax,
        ROUNDING_FLOOR: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        step = tl.load(step_ptr + offsets % step_elements, mask=mask, other=1.0).to(
            tl.float32
        )
        scaled = x * gain / step
        if ROUNDING_FLOOR:
            raw_codes = tl.floor(scaled)
        else:
            raw_codes = libdevice.rint(scaled)
        low_saturated = raw_codes < qmin
        high_saturated = raw_codes > qmax
        clipped_codes = tl.minimum(tl.maximum(raw_codes, qmin), qmax)
        quantized = clipped_codes * step / gain
        tl.store(quantized_ptr + offsets, quantized, mask=mask)
        tl.store(codes_ptr + offsets, clipped_codes.to(tl.int32), mask=mask)
        tl.store(low_saturated_ptr + offsets, low_saturated, mask=mask)
        tl.store(high_saturated_ptr + offsets, high_saturated, mask=mask)


def _channel_scale_from_quantized(
    x: torch.Tensor,
    qscale: float,
    qmax: int,
    channel_axis: int,
) -> torch.Tensor:
    axis = channel_axis if channel_axis >= 0 else x.ndim + channel_axis
    if axis < 0 or axis >= x.ndim:
        raise ValueError(
            f"channel_axis={channel_axis} is invalid for shape {tuple(x.shape)}"
        )
    reduce_dims = tuple(dim for dim in range(x.ndim) if dim != axis)
    q_abs = torch.floor(x.detach().abs() / qscale + 0.5).clamp_(0, qmax)
    return (q_abs.amax(dim=reduce_dims) * qscale).clamp_min_(1e-12).contiguous()


def _contiguous_channel_stride(shape: torch.Size, channel_axis: int) -> int:
    axis = channel_axis if channel_axis >= 0 else len(shape) + channel_axis
    if axis < 0 or axis >= len(shape):
        raise ValueError(
            f"channel_axis={channel_axis} is invalid for shape {tuple(shape)}"
        )
    stride = 1
    for dim in shape[axis + 1 :]:
        stride *= dim
    return stride


def _check_probability(name: str, value: float) -> None:
    if value < 0.0 or value > 1.0:
        raise ValueError(f"{name} must be in [0, 1]")


def _to_signed_twos_complement(q: torch.Tensor, bits: int) -> torch.Tensor:
    mask = (1 << bits) - 1
    dtype = torch.int32 if bits < 32 else torch.int64
    code = torch.bitwise_and(q.to(dtype), mask)
    sign = 1 << (bits - 1)
    full = 1 << bits
    signed = torch.where(code >= sign, code - full, code)
    return signed.to(torch.int32)


def _perturb_twos_complement_loop(
    q: torch.Tensor,
    bits: int,
    bit_flip_prob: float,
    stuck_at_prob: float,
    stuck_at_value: int,
    generator: torch.Generator | None,
) -> torch.Tensor:
    mask = (1 << bits) - 1
    dtype = torch.int32 if bits < 32 else torch.int64
    code = torch.bitwise_and(q.to(dtype), mask)
    if bit_flip_prob:
        for bit in range(bits):
            flip = (
                torch.rand(
                    q.shape, device=q.device, dtype=torch.float32, generator=generator
                )
                < bit_flip_prob
            ).to(dtype)
            code = torch.bitwise_xor(code, flip << bit)
    if stuck_at_prob:
        for bit in range(bits):
            stuck = (
                torch.rand(
                    q.shape, device=q.device, dtype=torch.float32, generator=generator
                )
                < stuck_at_prob
            ).to(dtype)
            if stuck_at_value:
                code = torch.bitwise_or(code, stuck << bit)
            else:
                code = torch.bitwise_and(code, torch.bitwise_not(stuck << bit))
    return _to_signed_twos_complement(code, bits)


def perturb_twos_complement_codes(
    q: torch.Tensor,
    bits: int,
    bit_flip_prob: float = 0.0,
    stuck_at_prob: float = 0.0,
    stuck_at_value: int = 0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply DIMC bit flip/stuck-at faults to signed two's-complement codes.

    The simulator keeps the explicit bit loop for modeling clarity, but uses
    int32 masks for common <=31-bit CIM codes to avoid int64 bandwidth overhead.
    """
    if bits <= 0:
        raise ValueError("bits must be positive")
    _check_probability("bit_flip_prob", bit_flip_prob)
    _check_probability("stuck_at_prob", stuck_at_prob)
    if not bit_flip_prob and not stuck_at_prob:
        return _to_signed_twos_complement(q, bits)
    return _perturb_twos_complement_loop(
        q, bits, bit_flip_prob, stuck_at_prob, stuck_at_value, generator
    )


class _FusedFakeQuantCubic(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        bits: int,
        alpha: float,
        cubic_granularity: CubicGranularity,
        channel_axis: int,
    ) -> torch.Tensor:
        if cubic_granularity not in {"tensor", "channel"}:
            raise ValueError(f"Unsupported granularity: {cubic_granularity}")
        if not _HAS_TRITON or not x.is_cuda:
            return cubic_nonlinearity(
                fake_quantize(x, bits),
                alpha=alpha,
                granularity=cubic_granularity,
                channel_axis=channel_axis,
            )
        if bits <= 1:
            raise ValueError("bits must be greater than one")
        qmin = -(1 << (bits - 1))
        qmax = (1 << (bits - 1)) - 1
        x_contig = x.contiguous()
        scale = (x_contig.detach().abs().amax() / max(qmax, 1)).clamp_min(1e-12)
        scale_value = float(scale.item())
        cubic_scale_value = max(scale_value * qmax, 1e-12)
        y = torch.empty_like(x_contig)
        block = 256
        grid = (triton.cdiv(x_contig.numel(), block),)
        if cubic_granularity == "tensor" or x_contig.ndim == 0:
            _fake_quant_cubic_kernel[grid](
                x_contig,
                y,
                x_contig.numel(),
                scale_value,
                float(qmin),
                float(qmax),
                cubic_scale_value,
                float(alpha),
                BLOCK=block,
            )
        else:
            axis = channel_axis if channel_axis >= 0 else x_contig.ndim + channel_axis
            channel_scales = _channel_scale_from_quantized(
                x_contig, scale_value, qmax, axis
            )
            channel_stride = _contiguous_channel_stride(x_contig.shape, axis)
            _fake_quant_cubic_channel_kernel[grid](
                x_contig,
                channel_scales,
                y,
                x_contig.numel(),
                scale_value,
                float(qmin),
                float(qmax),
                float(alpha),
                channel_stride,
                x_contig.shape[axis],
                BLOCK=block,
            )
        return y.reshape_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None, None, None, None


def fused_fake_quant_cubic(
    x: torch.Tensor,
    bits: int,
    alpha: float,
    cubic_granularity: CubicGranularity = "tensor",
    channel_axis: int = 1,
) -> torch.Tensor:
    """Fused STE fake-quantization followed by cubic AIMC response.

    CUDA tensors use a Triton elementwise kernel after a PyTorch absmax reduction;
    CPU tensors and unavailable Triton environments fall back to regular PyTorch.
    """
    return _FusedFakeQuantCubic.apply(x, bits, alpha, cubic_granularity, channel_axis)


def fused_fake_quant(x: torch.Tensor, bits: int) -> torch.Tensor:
    return fused_fake_quant_cubic(x, bits=bits, alpha=0.0)


def fused_fixed_adc_quantize(
    x: torch.Tensor,
    bits: int,
    *,
    step: float | torch.Tensor,
    gain_shift: int = 0,
    rounding: Literal["nearest", "floor"] = "nearest",
) -> ADCQuantizationResult:
    """Fixed-range ADC quantization with a fused CUDA implementation when supported."""
    if bits <= 1:
        raise ValueError("bits must be greater than one")
    step_t = torch.as_tensor(step, device=x.device, dtype=x.dtype).clamp_min(1e-12)
    suffix_matches = step_t.ndim <= x.ndim and tuple(x.shape[-step_t.ndim :]) == tuple(
        step_t.shape
    )
    supported = bool(
        _HAS_TRITON
        and rounding in {"nearest", "floor"}
        and x.is_cuda
        and x.is_contiguous()
        and step_t.is_contiguous()
        and x.dtype in {torch.float16, torch.bfloat16, torch.float32}
        and (step_t.ndim == 0 or suffix_matches)
        and x.numel()
    )
    if not supported:
        return adc_quantize(
            x,
            bits=bits,
            mode="fixed",
            step=step_t,
            gain_shift=gain_shift,
            rounding=rounding,
        )

    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    gain = float(2.0**gain_shift)
    quantized = torch.empty_like(x)
    codes = torch.empty_like(x, dtype=torch.int32)
    low_saturated = torch.empty_like(x, dtype=torch.bool)
    high_saturated = torch.empty_like(x, dtype=torch.bool)
    block = 256
    grid = (triton.cdiv(x.numel(), block),)
    _fixed_adc_kernel[grid](
        x,
        step_t.reshape(-1),
        quantized,
        codes,
        low_saturated,
        high_saturated,
        x.numel(),
        step_t.numel(),
        gain,
        float(qmin),
        float(qmax),
        ROUNDING_FLOOR=rounding == "floor",
        BLOCK=block,
    )
    value = x + (quantized - x).detach()
    return ADCQuantizationResult(
        value=value,
        codes=codes,
        step=step_t,
        effective_step=step_t / gain,
        saturated=low_saturated | high_saturated,
        low_saturated=low_saturated,
        high_saturated=high_saturated,
        qmin=qmin,
        qmax=qmax,
    )


def has_triton_fast_ops() -> bool:
    return _HAS_TRITON
