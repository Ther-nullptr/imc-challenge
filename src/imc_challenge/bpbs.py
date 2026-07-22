from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn.functional as F

from .adc_observer import ADCObserver
from .adc_transfer import ADCTransferState
from .fast_ops import perturb_twos_complement_codes
from .quantization import quantize_symmetric
from .random_state import LayerRandomStream

if TYPE_CHECKING:
    from .cim_simulator import CIMConfig


BPBSImplementation = Literal["reference", "vectorized"]


def twos_complement_coefficient_energy(bits: int) -> int:
    """Squared L2 norm of LSB-first two's-complement radix coefficients."""

    if bits <= 1:
        raise ValueError("bits must be greater than one")
    return ((1 << (2 * bits)) - 1) // 3


def bpbs_read_noise_variance(
    *,
    input_bits: int,
    weight_bits: int,
    adc_bits: int,
    full_scale_rows: int,
    num_tiles: int,
    read_noise_std_lsb: float,
) -> float:
    """Approximate BPBS output variance from independent ADC-code read noise.

    The result is in squared integer-MVM units and excludes ADC rounding,
    clipping, static mismatch and correlations between conversions.
    """

    if adc_bits <= 0:
        raise ValueError("adc_bits must be positive")
    if full_scale_rows <= 0 or num_tiles <= 0:
        raise ValueError("full_scale_rows and num_tiles must be positive")
    if read_noise_std_lsb < 0.0:
        raise ValueError("read_noise_std_lsb must be nonnegative")
    count_step = full_scale_rows / float((1 << adc_bits) - 1)
    return (
        num_tiles
        * count_step**2
        * read_noise_std_lsb**2
        * twos_complement_coefficient_energy(input_bits)
        * twos_complement_coefficient_energy(weight_bits)
    )


@dataclass(frozen=True)
class BPBSADCResult:
    """Unsigned column-ADC result for a binary population count."""

    value: torch.Tensor
    codes: torch.Tensor
    saturated: torch.Tensor
    low_saturated: torch.Tensor
    high_saturated: torch.Tensor
    qmin: int
    qmax: int
    count_step: float


def twos_complement_bitplanes(
    q: torch.Tensor, bits: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return LSB-first binary planes and signed radix coefficients."""

    if bits <= 1:
        raise ValueError("bits must be greater than one")
    mask = (1 << bits) - 1
    unsigned = torch.bitwise_and(q.to(torch.int32), mask)
    shifts = torch.arange(bits, device=q.device, dtype=torch.int32)
    planes = torch.bitwise_and(
        torch.bitwise_right_shift(unsigned.unsqueeze(-1), shifts), 1
    )
    coefficients = torch.bitwise_left_shift(torch.ones_like(shifts), shifts)
    coefficients[-1] = -(1 << (bits - 1))
    return planes, coefficients


def bpbs_adc_quantize_counts(
    counts: torch.Tensor,
    bits: int,
    full_scale_rows: int,
    *,
    read_noise_std_lsb: float = 0.0,
    generator: torch.Generator | None = None,
    transfer_state: ADCTransferState | None = None,
    transfer_lane_axes: tuple[int, ...] | None = None,
    ste: bool = True,
) -> BPBSADCResult:
    """Digitize a nonnegative binary column count with an unsigned ADC.

    A configured column with ``N`` active rows has ``N + 1`` possible ideal
    levels. The ADC maps the interval ``[0, N]`` onto ``2**bits`` codes. This
    is the quantization model used by the Jia BPBS analysis: when
    ``N == 2**bits - 1``, every binary count is represented exactly.
    """

    if bits <= 0:
        raise ValueError("ADC bits must be positive")
    if full_scale_rows <= 0:
        raise ValueError("full_scale_rows must be positive")
    if read_noise_std_lsb < 0.0:
        raise ValueError("read_noise_std_lsb must be nonnegative")

    qmin = 0
    qmax = (1 << bits) - 1
    code_scale = float(qmax) / float(full_scale_rows)
    analog_codes = counts.to(torch.float32) * code_scale
    if transfer_state is not None:
        if transfer_lane_axes is None:
            raise ValueError("transfer_lane_axes are required with transfer_state")
        analog_codes = transfer_state.apply(
            analog_codes,
            qmin=qmin,
            qmax=qmax,
            lane_axes=transfer_lane_axes,
        )
    if read_noise_std_lsb:
        noise = torch.randn(
            analog_codes.shape,
            device=analog_codes.device,
            dtype=analog_codes.dtype,
            generator=generator,
        )
        analog_codes = analog_codes + read_noise_std_lsb * noise
    rounded_codes = torch.round(analog_codes)
    low_saturated = rounded_codes < qmin
    high_saturated = rounded_codes > qmax
    saturated = low_saturated | high_saturated
    codes = rounded_codes.clamp(qmin, qmax).to(torch.int32)
    quantized_counts = codes.to(torch.float32) / code_scale
    counts_float = counts.to(torch.float32)
    value = (
        counts_float + (quantized_counts - counts_float).detach()
        if ste
        else quantized_counts
    )
    return BPBSADCResult(
        value=value,
        codes=codes,
        saturated=saturated,
        low_saturated=low_saturated,
        high_saturated=high_saturated,
        qmin=qmin,
        qmax=qmax,
        count_step=float(full_scale_rows) / float(qmax),
    )


def _validate_integer_operands(qx: torch.Tensor, qw: torch.Tensor) -> None:
    if qx.ndim < 2:
        raise ValueError("BPBS input must have at least two dimensions")
    if qw.ndim != 2:
        raise ValueError("BPBS weight must be a matrix")
    if qx.shape[-1] != qw.shape[-1]:
        raise ValueError("BPBS input and weight inner dimensions must match")


def _tile_full_scale(
    configured_full_scale: int | None,
    active_rows: int,
) -> int:
    return active_rows if configured_full_scale is None else configured_full_scale


def _bpbs_count_codebook_is_exact(
    *,
    rows: int,
    tile_rows: int,
    full_scale_rows: int | None,
    adc_bits: int | None,
) -> bool:
    if adc_bits is None:
        return True
    if adc_bits <= 0:
        return False
    qmax = (1 << adc_bits) - 1
    for start in range(0, rows, tile_rows):
        active_rows = min(tile_rows, rows - start)
        configured_rows = _tile_full_scale(full_scale_rows, active_rows)
        if configured_rows <= 0 or active_rows > configured_rows:
            return False
        if qmax % configured_rows:
            return False
    return True


def bpbs_integer_matmul_reference(
    qx: torch.Tensor,
    qw: torch.Tensor,
    *,
    input_bits: int,
    weight_bits: int,
    adc_bits: int | None,
    tile_rows: int | None = None,
    full_scale_rows: int | None = None,
    read_noise_std_lsb: float = 0.0,
    generator: torch.Generator | None = None,
    max_plane_elements: int | None = None,
    adc_observer: ADCObserver | None = None,
    adc_gain_mismatch_std: float = 0.0,
    adc_offset_mismatch_std_lsb: float = 0.0,
    adc_inl_std_lsb: float = 0.0,
    adc_mismatch_sharing: Literal["layer", "row_tile"] = "layer",
    random_stream: LayerRandomStream | None = None,
    random_tag_prefix: str = "bpbs",
) -> torch.Tensor:
    """Correctness-first AND/BPBS two's-complement matrix multiply."""

    _validate_integer_operands(qx, qw)
    rows = qx.shape[-1]
    tile_rows = rows if tile_rows is None else tile_rows
    if tile_rows <= 0:
        raise ValueError("tile_rows must be positive")
    x_planes, x_coefficients = twos_complement_bitplanes(qx, input_bits)
    w_planes, w_coefficients = twos_complement_bitplanes(qw, weight_bits)
    output = torch.zeros(
        *qx.shape[:-1], qw.shape[0], device=qx.device, dtype=torch.float32
    )

    for start in range(0, rows, tile_rows):
        end = min(start + tile_rows, rows)
        configured_rows = _tile_full_scale(full_scale_rows, end - start)
        transfer_state = None
        if adc_bits is not None and (
            adc_gain_mismatch_std or adc_offset_mismatch_std_lsb or adc_inl_std_lsb
        ):
            if random_stream is None:
                raise ValueError("static ADC mismatch requires a LayerRandomStream")
            if adc_mismatch_sharing not in {"layer", "row_tile"}:
                raise ValueError("adc_mismatch_sharing must be 'layer' or 'row_tile'")
            transfer_tag = f"{random_tag_prefix}:adc_transfer"
            if adc_mismatch_sharing == "row_tile":
                transfer_tag = f"{random_tag_prefix}:tile_{start}_{end}:adc_transfer"
            transfer_state = ADCTransferState.sample(
                random_stream=random_stream,
                lane_shape=(qw.shape[0], weight_bits),
                adc_bits=adc_bits,
                device=qx.device,
                dtype=torch.float32,
                tag=transfer_tag,
                gain_mismatch_std=adc_gain_mismatch_std,
                offset_mismatch_std_lsb=adc_offset_mismatch_std_lsb,
                inl_std_lsb=adc_inl_std_lsb,
            )
        tile_accumulator = torch.zeros_like(output, dtype=torch.int64)
        count_step = 1.0
        for input_bit in range(input_bits):
            x_plane = x_planes[..., start:end, input_bit].to(torch.float32)
            for weight_bit in range(weight_bits):
                w_plane = w_planes[:, start:end, weight_bit].to(torch.float32)
                counts = F.linear(x_plane, w_plane)
                if adc_bits is not None:
                    adc_result = bpbs_adc_quantize_counts(
                        counts,
                        bits=adc_bits,
                        full_scale_rows=configured_rows,
                        read_noise_std_lsb=read_noise_std_lsb,
                        generator=generator,
                        transfer_state=None
                        if transfer_state is None
                        else transfer_state.index_lanes((slice(None), weight_bit)),
                        transfer_lane_axes=(-1,),
                        ste=False,
                    )
                    if adc_observer is not None:
                        adc_observer.update(counts, adc_result)
                    digital_counts = adc_result.codes.to(torch.int64)
                    count_step = adc_result.count_step
                else:
                    digital_counts = counts.to(torch.int64)
                coefficient = (
                    x_coefficients[input_bit] * w_coefficients[weight_bit]
                ).to(torch.int64)
                tile_accumulator += digital_counts * coefficient
        output += tile_accumulator.to(torch.float32) * count_step
    return output


def bpbs_integer_matmul_vectorized(
    qx: torch.Tensor,
    qw: torch.Tensor,
    *,
    input_bits: int,
    weight_bits: int,
    adc_bits: int | None,
    tile_rows: int | None = None,
    full_scale_rows: int | None = None,
    read_noise_std_lsb: float = 0.0,
    generator: torch.Generator | None = None,
    max_plane_elements: int = 33_554_432,
    adc_observer: ADCObserver | None = None,
    adc_gain_mismatch_std: float = 0.0,
    adc_offset_mismatch_std_lsb: float = 0.0,
    adc_inl_std_lsb: float = 0.0,
    adc_mismatch_sharing: Literal["layer", "row_tile"] = "layer",
    random_stream: LayerRandomStream | None = None,
    random_tag_prefix: str = "bpbs",
) -> torch.Tensor:
    """Tensorized BPBS operator for CPU or CUDA execution.

    It forms all binary-plane population counts for one row tile with a single
    einsum, applies the unsigned ADC elementwise, and performs the BPBS digital
    weighting reduction without materializing separate layer outputs. When the
    ideal unsigned codebook represents every integer count exactly, an integer
    matrix multiply is equivalent and avoids materializing the bit planes.
    Telemetry or any ADC transfer/read nonideality retains the explicit path.
    """

    _validate_integer_operands(qx, qw)
    rows = qx.shape[-1]
    tile_rows = rows if tile_rows is None else tile_rows
    if tile_rows <= 0:
        raise ValueError("tile_rows must be positive")
    if max_plane_elements <= 0:
        raise ValueError("max_plane_elements must be positive")
    prefix = qx.shape[:-1]
    flat_x = qx.reshape(-1, rows)
    exact_adc = _bpbs_count_codebook_is_exact(
        rows=rows,
        tile_rows=tile_rows,
        full_scale_rows=full_scale_rows,
        adc_bits=adc_bits,
    )
    has_adc_nonidealities = bool(
        read_noise_std_lsb
        or adc_gain_mismatch_std
        or adc_offset_mismatch_std_lsb
        or adc_inl_std_lsb
    )
    if exact_adc and not has_adc_nonidealities and adc_observer is None:
        accumulator_bound = rows * (1 << (input_bits - 1)) * (1 << (weight_bits - 1))
        accumulator_dtype = (
            torch.int32
            if accumulator_bound <= torch.iinfo(torch.int32).max
            else torch.int64
        )
        if (
            flat_x.is_cuda
            and accumulator_dtype == torch.int32
            and input_bits <= 8
            and weight_bits <= 8
            and hasattr(torch, "_int_mm")
        ):
            padded_inputs = F.pad(
                flat_x.to(torch.int8),
                (
                    0,
                    (-rows) % 8,
                    0,
                    max(0, 17 - flat_x.shape[0]),
                ),
            )
            padded_weights = F.pad(
                qw.to(torch.int8),
                (0, (-rows) % 8, 0, (-qw.shape[0]) % 8),
            )
            integer_output = torch._int_mm(
                padded_inputs,
                padded_weights.transpose(0, 1).contiguous(),
            )[: flat_x.shape[0], : qw.shape[0]]
        elif flat_x.is_cuda:
            integer_output = torch.matmul(
                flat_x.to(torch.float64),
                qw.transpose(0, 1).to(torch.float64),
            )
        else:
            integer_output = torch.matmul(
                flat_x.to(accumulator_dtype),
                qw.transpose(0, 1).to(accumulator_dtype),
            )
        return integer_output.to(torch.float32).reshape(*prefix, qw.shape[0])
    _, x_coefficients = twos_complement_bitplanes(flat_x[:1, :1], input_bits)
    w_planes, w_coefficients = twos_complement_bitplanes(qw, weight_bits)
    output = torch.zeros(
        flat_x.shape[0], qw.shape[0], device=qx.device, dtype=torch.float32
    )
    elements_per_input = input_bits * qw.shape[0] * weight_bits
    input_chunk = max(1, max_plane_elements // max(elements_per_input, 1))
    coefficients = x_coefficients.to(torch.float32).reshape(
        1, input_bits, 1, 1
    ) * w_coefficients.to(torch.float32).reshape(1, 1, 1, weight_bits)

    for start in range(0, rows, tile_rows):
        end = min(start + tile_rows, rows)
        configured_rows = _tile_full_scale(full_scale_rows, end - start)
        transfer_state = None
        if adc_bits is not None and (
            adc_gain_mismatch_std or adc_offset_mismatch_std_lsb or adc_inl_std_lsb
        ):
            if random_stream is None:
                raise ValueError("static ADC mismatch requires a LayerRandomStream")
            if adc_mismatch_sharing not in {"layer", "row_tile"}:
                raise ValueError("adc_mismatch_sharing must be 'layer' or 'row_tile'")
            transfer_tag = f"{random_tag_prefix}:adc_transfer"
            if adc_mismatch_sharing == "row_tile":
                transfer_tag = f"{random_tag_prefix}:tile_{start}_{end}:adc_transfer"
            transfer_state = ADCTransferState.sample(
                random_stream=random_stream,
                lane_shape=(qw.shape[0], weight_bits),
                adc_bits=adc_bits,
                device=qx.device,
                dtype=torch.float32,
                tag=transfer_tag,
                gain_mismatch_std=adc_gain_mismatch_std,
                offset_mismatch_std_lsb=adc_offset_mismatch_std_lsb,
                inl_std_lsb=adc_inl_std_lsb,
            )
        w_tile = w_planes[:, start:end, :].permute(0, 2, 1).to(torch.float32)
        count_step = 1.0
        for input_start in range(0, flat_x.shape[0], input_chunk):
            input_end = min(input_start + input_chunk, flat_x.shape[0])
            x_planes, _ = twos_complement_bitplanes(
                flat_x[input_start:input_end, start:end],
                input_bits,
            )
            x_tile = x_planes.permute(0, 2, 1).to(torch.float32)
            counts = torch.einsum("pik,ojk->pioj", x_tile, w_tile)
            if adc_bits is not None:
                adc_result = bpbs_adc_quantize_counts(
                    counts,
                    bits=adc_bits,
                    full_scale_rows=configured_rows,
                    read_noise_std_lsb=read_noise_std_lsb,
                    generator=generator,
                    transfer_state=transfer_state,
                    transfer_lane_axes=(-2, -1),
                    ste=False,
                )
                if adc_observer is not None:
                    adc_observer.update(counts, adc_result)
                digital_counts = adc_result.codes.to(torch.int64)
                count_step = adc_result.count_step
            else:
                digital_counts = counts.to(torch.int64)
            weighted_codes = (digital_counts * coefficients.to(torch.int64)).sum(
                dim=(1, 3)
            )
            output[input_start:input_end] += (
                weighted_codes.to(torch.float32) * count_step
            )
    return output.reshape(*prefix, qw.shape[0])


def _validate_jia_config(cfg: CIMConfig) -> None:
    if cfg.aimc_datapath != "jia_bpbs":
        raise ValueError("bpbs_tile_linear requires aimc_datapath='jia_bpbs'")
    if cfg.alpha or cfg.noise_std or cfg.ir_drop or cfg.compensate:
        raise ValueError(
            "Jia BPBS does not apply generic cubic/noise/IR-drop input injection; "
            "use the JSSC ADC-code nonideality parameters"
        )
    if cfg.adc_mismatch_sharing not in {"layer", "row_tile"}:
        raise ValueError("adc_mismatch_sharing must be 'layer' or 'row_tile'")
    if cfg.adc_gain_shift:
        raise ValueError("Jia BPBS uses row partition rather than analog gain shift")
    if cfg.adc_bits is None and (
        cfg.adc_gain_mismatch_std
        or cfg.adc_offset_mismatch_std_lsb
        or cfg.adc_inl_std_lsb
        or cfg.adc_read_noise_std_lsb
    ):
        raise ValueError("ADC code nonidealities require adc_bits")


def _merge_hardware_with_ste(
    hardware_output: torch.Tensor, surrogate: torch.Tensor
) -> torch.Tensor:
    hardware = hardware_output.to(dtype=surrogate.dtype)
    merged = surrogate.float() + (hardware.float() - surrogate.float()).detach()
    return merged.to(dtype=surrogate.dtype)


def _fault_codes(
    q: torch.Tensor,
    bits: int,
    cfg: CIMConfig,
    random_stream: LayerRandomStream,
    *,
    tag: str,
    transient: bool,
) -> torch.Tensor:
    result = q
    if cfg.bit_flip_prob:
        generator = (
            random_stream.dynamic_generator(device=q.device, tag=f"{tag}:bit_flip")
            if transient
            else random_stream.static_generator(device=q.device, tag=f"{tag}:bit_flip")
        )
        result = perturb_twos_complement_codes(
            result,
            bits,
            bit_flip_prob=cfg.bit_flip_prob,
            generator=generator,
        )
    if cfg.stuck_at_prob:
        result = perturb_twos_complement_codes(
            result,
            bits,
            stuck_at_prob=cfg.stuck_at_prob,
            stuck_at_value=cfg.stuck_at_value,
            generator=random_stream.static_generator(
                device=q.device, tag=f"{tag}:stuck_at"
            ),
        )
    return result


def _integer_matmul(
    qx: torch.Tensor,
    qw: torch.Tensor,
    cfg: CIMConfig,
    generator: torch.Generator | None,
    adc_observer: ADCObserver | None,
    random_stream: LayerRandomStream,
    random_tag_prefix: str,
) -> torch.Tensor:
    implementation = cfg.bpbs_implementation
    function = (
        bpbs_integer_matmul_reference
        if implementation == "reference"
        else bpbs_integer_matmul_vectorized
    )
    if implementation not in {"reference", "vectorized"}:
        raise ValueError(f"unsupported BPBS implementation: {implementation}")
    return function(
        qx,
        qw,
        input_bits=cfg.input_bits,
        weight_bits=cfg.weight_bits,
        adc_bits=cfg.adc_bits,
        tile_rows=cfg.tile_rows,
        full_scale_rows=cfg.bpbs_full_scale_rows,
        read_noise_std_lsb=cfg.adc_read_noise_std_lsb,
        generator=generator,
        max_plane_elements=cfg.bpbs_max_plane_elements,
        adc_observer=adc_observer,
        adc_gain_mismatch_std=cfg.adc_gain_mismatch_std,
        adc_offset_mismatch_std_lsb=cfg.adc_offset_mismatch_std_lsb,
        adc_inl_std_lsb=cfg.adc_inl_std_lsb,
        adc_mismatch_sharing=cfg.adc_mismatch_sharing,
        random_stream=random_stream,
        random_tag_prefix=random_tag_prefix,
    )


def bpbs_tile_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cfg: CIMConfig,
    *,
    random_stream: LayerRandomStream | None = None,
    adc_observer: ADCObserver | None = None,
) -> torch.Tensor:
    """Jia-style AND/BPBS linear layer with a straight-through gradient."""

    _validate_jia_config(cfg)
    random_stream = random_stream or LayerRandomStream(
        cfg.seed, "__direct_bpbs_linear__"
    )
    if cfg.linear_input_granularity not in {"tensor", "row"}:
        raise ValueError("linear_input_granularity must be 'tensor' or 'row'")
    qx, input_scale = quantize_symmetric(
        x,
        bits=cfg.input_bits,
        per_row=cfg.linear_input_granularity == "row",
    )
    qw, weight_scale = quantize_symmetric(
        weight, bits=cfg.weight_bits, per_channel_axis=0
    )
    qx = _fault_codes(
        qx,
        cfg.input_bits,
        cfg,
        random_stream,
        tag="input_codes",
        transient=True,
    )
    qw = _fault_codes(
        qw,
        cfg.weight_bits,
        cfg,
        random_stream,
        tag="weight_codes",
        transient=False,
    )
    read_noise_generator = (
        random_stream.dynamic_generator(device=x.device, tag="adc_read_noise")
        if cfg.adc_read_noise_std_lsb
        else None
    )
    integer_output = _integer_matmul(
        qx,
        qw,
        cfg,
        read_noise_generator,
        adc_observer,
        random_stream,
        "linear",
    )

    weight_scale_shape = (1,) * (integer_output.ndim - 1) + (weight.shape[0],)
    output_scale = input_scale.to(torch.float32) * weight_scale.reshape(
        weight_scale_shape
    ).to(
        torch.float32,
    )
    hardware_output = integer_output * output_scale
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        surrogate = F.linear(x, weight)
        output = _merge_hardware_with_ste(hardware_output, surrogate)
    else:
        output = hardware_output.to(dtype=x.dtype)
    if bias is not None:
        output = output + bias
    return output


def bpbs_tile_conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cfg: CIMConfig,
    *,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 0,
    dilation: int | tuple[int, int] = 1,
    groups: int = 1,
    random_stream: LayerRandomStream | None = None,
    adc_observer: ADCObserver | None = None,
) -> torch.Tensor:
    """Jia-style BPBS Conv2d using exact im2col integer operands."""

    _validate_jia_config(cfg)
    if groups <= 0 or x.shape[1] % groups or weight.shape[0] % groups:
        raise ValueError("input and output channels must be divisible by groups")
    random_stream = random_stream or LayerRandomStream(
        cfg.seed, "__direct_bpbs_conv2d__"
    )
    qx, input_scale = quantize_symmetric(x, bits=cfg.input_bits)
    qw, weight_scale = quantize_symmetric(
        weight, bits=cfg.weight_bits, per_channel_axis=0
    )
    qx = _fault_codes(
        qx,
        cfg.input_bits,
        cfg,
        random_stream,
        tag="input_codes",
        transient=True,
    )
    qw = _fault_codes(
        qw,
        cfg.weight_bits,
        cfg,
        random_stream,
        tag="weight_codes",
        transient=False,
    )
    read_noise_generator = (
        random_stream.dynamic_generator(device=x.device, tag="adc_read_noise")
        if cfg.adc_read_noise_std_lsb
        else None
    )

    kernel_size = (weight.shape[2], weight.shape[3])
    patches = F.unfold(
        qx.to(torch.float32),
        kernel_size=kernel_size,
        dilation=dilation,
        padding=padding,
        stride=stride,
    ).to(torch.int32)
    channels_per_group = x.shape[1] // groups
    rows_per_group = channels_per_group * kernel_size[0] * kernel_size[1]
    outputs_per_group = weight.shape[0] // groups
    group_outputs = []
    for group in range(groups):
        row_start = group * rows_per_group
        row_end = row_start + rows_per_group
        output_start = group * outputs_per_group
        output_end = output_start + outputs_per_group
        group_input = patches[:, row_start:row_end, :].transpose(1, 2)
        group_weight = qw[output_start:output_end].reshape(
            outputs_per_group, rows_per_group
        )
        group_outputs.append(
            _integer_matmul(
                group_input,
                group_weight,
                cfg,
                read_noise_generator,
                adc_observer,
                random_stream,
                f"conv_group_{group}",
            )
        )

    integer_output = torch.cat(group_outputs, dim=-1).transpose(1, 2)
    base_output = F.conv2d(x, weight, None, stride, padding, dilation, groups)
    integer_output = integer_output.reshape_as(base_output)
    output_scale = input_scale.to(torch.float32) * weight_scale.reshape(1, -1, 1, 1).to(
        torch.float32
    )
    hardware_output = integer_output * output_scale
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        output = _merge_hardware_with_ste(hardware_output, base_output)
    else:
        output = hardware_output.to(dtype=x.dtype)
    if bias is not None:
        output = output + bias.reshape(1, -1, 1, 1)
    return output
