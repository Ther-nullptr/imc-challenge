from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch

from .random_state import LayerRandomStream


@lru_cache(maxsize=None)
def _inl_basis_second_moment(adc_bits: int) -> torch.Tensor:
    levels = 1 << adc_bits
    indices = torch.arange(levels, dtype=torch.int64)
    shifts = torch.arange(adc_bits, dtype=torch.int64)
    bit_values = torch.bitwise_and(
        torch.bitwise_right_shift(indices.unsqueeze(-1), shifts), 1
    ).to(torch.float64)
    fraction = indices.to(torch.float64).unsqueeze(-1) / float(levels - 1)
    basis = bit_values - fraction
    return basis.transpose(0, 1) @ basis / levels


def _normalize_axes(ndim: int, axes: tuple[int, ...]) -> tuple[int, ...]:
    normalized = tuple(axis if axis >= 0 else ndim + axis for axis in axes)
    if len(set(normalized)) != len(normalized):
        raise ValueError("lane_axes must be unique")
    if any(axis < 0 or axis >= ndim for axis in normalized):
        raise ValueError(f"lane_axes={axes} are invalid for a {ndim}-D tensor")
    return normalized


def _broadcast_lane_tensor(
    value: torch.Tensor,
    target: torch.Tensor,
    lane_axes: tuple[int, ...],
    *,
    trailing_dimensions: int = 0,
) -> torch.Tensor:
    axes = _normalize_axes(target.ndim, lane_axes)
    lane_dimensions = value.ndim - trailing_dimensions
    lane_shape = value.shape[:lane_dimensions]
    if tuple(target.shape[axis] for axis in axes) != tuple(lane_shape):
        raise ValueError(
            f"lane state shape {tuple(lane_shape)} does not match target axes "
            f"{tuple(target.shape[axis] for axis in axes)}"
        )
    shape = [1] * target.ndim
    for axis, size in zip(axes, lane_shape, strict=True):
        shape[axis] = size
    if trailing_dimensions:
        shape.extend(value.shape[-trailing_dimensions:])
    return value.reshape(shape)


@dataclass(frozen=True)
class ADCTransferState:
    """Static code-domain ADC mismatch shared across repeated reads."""

    adc_bits: int
    gain_error: torch.Tensor | None = None
    offset_lsb: torch.Tensor | None = None
    inl_coefficients_lsb: torch.Tensor | None = None

    def index_lanes(self, index) -> "ADCTransferState":
        def select(value: torch.Tensor | None) -> torch.Tensor | None:
            return None if value is None else value[index]

        inl_index = index if isinstance(index, tuple) else (index,)
        return ADCTransferState(
            adc_bits=self.adc_bits,
            gain_error=select(self.gain_error),
            offset_lsb=select(self.offset_lsb),
            inl_coefficients_lsb=None
            if self.inl_coefficients_lsb is None
            else self.inl_coefficients_lsb[inl_index + (slice(None),)],
        )

    @classmethod
    def sample(
        cls,
        *,
        random_stream: LayerRandomStream,
        lane_shape: tuple[int, ...],
        adc_bits: int,
        device: torch.device,
        dtype: torch.dtype,
        tag: str,
        gain_mismatch_std: float = 0.0,
        offset_mismatch_std_lsb: float = 0.0,
        inl_std_lsb: float = 0.0,
    ) -> "ADCTransferState":
        if adc_bits <= 0:
            raise ValueError("adc_bits must be positive")
        for name, value in (
            ("gain_mismatch_std", gain_mismatch_std),
            ("offset_mismatch_std_lsb", offset_mismatch_std_lsb),
            ("inl_std_lsb", inl_std_lsb),
        ):
            if value < 0.0:
                raise ValueError(f"{name} must be nonnegative")

        state_dtype = (
            torch.float32 if dtype in {torch.float16, torch.bfloat16} else dtype
        )

        gain_error = None
        if gain_mismatch_std:
            gain_error = gain_mismatch_std * random_stream.randn_static(
                lane_shape,
                device=device,
                dtype=state_dtype,
                tag=f"{tag}:gain",
            )
        offset_lsb = None
        if offset_mismatch_std_lsb:
            offset_lsb = offset_mismatch_std_lsb * random_stream.randn_static(
                lane_shape,
                device=device,
                dtype=state_dtype,
                tag=f"{tag}:offset",
            )
        inl_coefficients_lsb = None
        if inl_std_lsb:
            raw = random_stream.randn_static(
                lane_shape + (adc_bits,),
                device=device,
                dtype=state_dtype,
                tag=f"{tag}:inl",
            )
            second_moment = _inl_basis_second_moment(adc_bits).to(
                device=device, dtype=state_dtype
            )
            rms = torch.sqrt(
                torch.einsum("...i,ij,...j->...", raw, second_moment, raw)
            ).clamp_min(torch.finfo(state_dtype).eps)
            inl_coefficients_lsb = raw * (inl_std_lsb / rms).unsqueeze(-1)
        return cls(
            adc_bits=adc_bits,
            gain_error=gain_error,
            offset_lsb=offset_lsb,
            inl_coefficients_lsb=inl_coefficients_lsb,
        )

    def apply(
        self,
        ideal_codes: torch.Tensor,
        *,
        qmin: int,
        qmax: int,
        lane_axes: tuple[int, ...],
        random_stream: LayerRandomStream | None = None,
        dynamic_tag: str = "adc_read_noise",
        read_noise_std_lsb: float = 0.0,
    ) -> torch.Tensor:
        if qmax - qmin + 1 != 1 << self.adc_bits:
            raise ValueError("ADC transfer state does not match the codebook")
        if read_noise_std_lsb < 0.0:
            raise ValueError("read_noise_std_lsb must be nonnegative")
        transformed = ideal_codes
        if self.gain_error is not None:
            gain_error = _broadcast_lane_tensor(self.gain_error, ideal_codes, lane_axes)
            transformed = transformed * (1.0 + gain_error)
        if self.offset_lsb is not None:
            offset = _broadcast_lane_tensor(self.offset_lsb, ideal_codes, lane_axes)
            transformed = transformed + offset
        if self.inl_coefficients_lsb is not None:
            code_index = torch.round(ideal_codes).clamp(qmin, qmax).to(torch.int64)
            unsigned_index = code_index - qmin
            shifts = torch.arange(
                self.adc_bits, device=ideal_codes.device, dtype=torch.int64
            )
            bit_values = torch.bitwise_and(
                torch.bitwise_right_shift(unsigned_index.unsqueeze(-1), shifts), 1
            ).to(ideal_codes.dtype)
            fraction = unsigned_index.to(ideal_codes.dtype) / float(qmax - qmin)
            basis = bit_values - fraction.unsqueeze(-1)
            coefficients = _broadcast_lane_tensor(
                self.inl_coefficients_lsb,
                ideal_codes,
                lane_axes,
                trailing_dimensions=1,
            )
            transformed = transformed + torch.sum(basis * coefficients, dim=-1)
        if read_noise_std_lsb:
            if random_stream is None:
                raise ValueError("dynamic read noise requires a LayerRandomStream")
            noise = random_stream.randn_dynamic(
                tuple(ideal_codes.shape),
                device=ideal_codes.device,
                dtype=ideal_codes.dtype,
                tag=dynamic_tag,
            )
            transformed = transformed + read_noise_std_lsb * noise
        return transformed
