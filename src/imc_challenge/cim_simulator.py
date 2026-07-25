from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

from .adc_observer import ADCObserver
from .adc_transfer import ADCTransferState
from .fast_ops import fused_fixed_adc_quantize, perturb_twos_complement_codes
from .nonlinearity import (
    Granularity,
    cubic_nonlinearity,
    inverse_cubic_nonlinearity,
    tensor_absmax,
)
from .quantization import (
    adc_fake_quantize,
    adc_quantize,
    dequantize_symmetric,
    quantize_symmetric,
)
from .random_state import LayerRandomStream


@dataclass(frozen=True)
class CIMConfig:
    """CIM simulation configuration shared by AIMC and DIMC paths."""

    aimc_datapath: Literal["generic_tile", "jia_bpbs"] = "generic_tile"
    generic_implementation: Literal["reference", "vectorized", "auto"] = "auto"
    generic_max_partial_elements: int = 33_554_432
    tile_rows: int = 128
    input_bits: int = 8
    weight_bits: int = 8
    linear_input_granularity: Literal["tensor", "row", "static"] = "tensor"
    adc_bits: int | None = None
    adc_mode: Literal["dynamic", "fixed"] = "dynamic"
    adc_rounding: Literal["nearest", "floor"] = "nearest"
    adc_clip: float | None = None
    adc_step: float | None = None
    adc_hardware_k: float | None = None
    adc_range_model: Literal["absolute", "mapped"] = "absolute"
    adc_input_range: float | torch.Tensor | None = None
    adc_weight_range: float | torch.Tensor | None = None
    adc_input_code_ratio: float = 1.0
    adc_gain_shift: int = 0
    alpha: float = 0.0
    granularity: Granularity = "tensor"
    channel_axis: int = 1
    noise_std: float = 0.0
    ir_drop: float = 0.0
    bit_flip_prob: float = 0.0
    stuck_at_prob: float = 0.0
    stuck_at_value: int = 0
    bpbs_implementation: Literal["reference", "vectorized"] = "vectorized"
    bpbs_full_scale_rows: int | None = None
    bpbs_max_plane_elements: int = 33_554_432
    adc_gain_mismatch_std: float = 0.0
    adc_offset_mismatch_std_lsb: float = 0.0
    adc_inl_std_lsb: float = 0.0
    adc_mismatch_sharing: Literal["layer", "row_tile"] = "layer"
    adc_read_noise_std_lsb: float = 0.0
    compensate: bool = False
    seed: int | None = None


def _apply_ir_drop(x: torch.Tensor, strength: float) -> torch.Tensor:
    if not strength or x.shape[-1] <= 1:
        return x
    pos = torch.linspace(0.0, 1.0, steps=x.shape[-1], device=x.device, dtype=x.dtype)
    attenuation = (1.0 - strength * pos).clamp_min(0.0)
    return x * attenuation


def _has_adc_code_nonidealities(cfg: CIMConfig) -> bool:
    return bool(
        cfg.adc_gain_mismatch_std
        or cfg.adc_offset_mismatch_std_lsb
        or cfg.adc_inl_std_lsb
        or cfg.adc_read_noise_std_lsb
    )


def _adc_clip_for_weight_mapping(
    cfg: CIMConfig,
    weight: torch.Tensor,
    *,
    tile_axis: int | None = None,
) -> float | torch.Tensor | None:
    if cfg.adc_range_model == "absolute":
        if cfg.adc_hardware_k is not None:
            raise ValueError("ADC hardware k requires a mapped ADC range")
        return cfg.adc_clip
    if cfg.adc_range_model != "mapped":
        raise ValueError(f"unsupported ADC range model: {cfg.adc_range_model}")
    if cfg.adc_mode != "fixed" or cfg.adc_step is not None:
        raise ValueError("mapped ADC ranges require fixed mode without adc_step")
    if cfg.adc_input_range is None:
        raise ValueError("mapped ADC ranges require adc_input_range")
    if (cfg.adc_clip is None) == (cfg.adc_hardware_k is None):
        raise ValueError(
            "mapped ADC ranges require exactly one of adc_clip or hardware k"
        )

    input_range = torch.as_tensor(
        cfg.adc_input_range, device=weight.device, dtype=weight.dtype
    )
    if cfg.adc_hardware_k is None:
        weight_range = weight.detach().abs().amax(dim=-1)
        if tile_axis is not None:
            weight_range = weight_range.transpose(0, tile_axis)
        normalized_bound = torch.as_tensor(
            cfg.adc_clip, device=weight.device, dtype=weight.dtype
        )
    else:
        if cfg.adc_hardware_k <= 0.0:
            raise ValueError("ADC hardware k must be positive")
        if cfg.adc_bits is None:
            raise ValueError("ADC hardware k requires adc_bits")
        if cfg.adc_weight_range is None:
            raise ValueError("ADC hardware k requires a nominal weight range")
        weight_range = torch.as_tensor(
            cfg.adc_weight_range,
            device=weight.device,
            dtype=weight.dtype,
        )
        qmax = (1 << (cfg.adc_bits - 1)) - 1
        adc_endpoint_factor = 2.0 * qmax / (1 << cfg.adc_bits)
        normalized_bound = (
            adc_endpoint_factor
            * cfg.tile_rows
            * cfg.adc_input_code_ratio
            / cfg.adc_hardware_k
        )
    return (normalized_bound * input_range * weight_range).clamp_min(1e-12)


def adc_clip_for_weight_mapping(
    cfg: CIMConfig,
    weight: torch.Tensor,
    *,
    tile_axis: int | None = None,
) -> float | torch.Tensor | None:
    """Expose the physical mapped-range rule to placement-control baselines."""

    return _adc_clip_for_weight_mapping(cfg, weight, tile_axis=tile_axis)


def analog_tile_linear_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cfg: CIMConfig,
    *,
    random_stream: LayerRandomStream | None = None,
    random_tag_prefix: str = "linear",
    adc_observer: ADCObserver | None = None,
) -> torch.Tensor:
    """Tile-wise AIMC linear simulation.

    Each input-column tile is distorted, optionally noised and ADC-quantized,
    then accumulated digitally across tiles.  With ideal settings this reduces
    to ``torch.nn.functional.linear``.
    """
    if cfg.tile_rows <= 0:
        raise ValueError("tile_rows must be positive")
    if cfg.adc_bits is None and _has_adc_code_nonidealities(cfg):
        raise ValueError("ADC code nonidealities require adc_bits")
    if cfg.adc_mismatch_sharing not in {"layer", "row_tile"}:
        raise ValueError("adc_mismatch_sharing must be 'layer' or 'row_tile'")
    outputs = []
    random_stream = random_stream or LayerRandomStream(
        cfg.seed, "__direct_analog_tile_linear__"
    )
    for start in range(0, x.shape[-1], cfg.tile_rows):
        end = min(start + cfg.tile_rows, x.shape[-1])
        x_tile = x[..., start:end]
        w_tile = weight[..., start:end]
        tile_tag = f"{random_tag_prefix}:tile_{start}_{end}"
        x_tile = _apply_code_faults(
            x_tile,
            cfg.input_bits,
            cfg,
            random_stream,
            tag=f"{tile_tag}:input_codes",
            transient=True,
        )
        w_tile = _apply_code_faults(
            w_tile,
            cfg.weight_bits,
            cfg,
            random_stream,
            tag=f"{tile_tag}:weight_codes",
            transient=False,
            per_channel_axis=0,
        )
        if cfg.compensate:
            x_tile = inverse_cubic_nonlinearity(
                x_tile,
                alpha=cfg.alpha,
                granularity=cfg.granularity,
                channel_axis=cfg.channel_axis,
            )
        x_tile = cubic_nonlinearity(
            x_tile,
            alpha=cfg.alpha,
            granularity=cfg.granularity,
            channel_axis=cfg.channel_axis,
        )
        x_tile = _apply_ir_drop(x_tile, cfg.ir_drop)
        partial = F.linear(x_tile, w_tile, None)
        if cfg.noise_std:
            scale = tensor_absmax(partial).to(
                device=partial.device, dtype=partial.dtype
            )
            noise = random_stream.randn_dynamic(
                tuple(partial.shape),
                device=partial.device,
                dtype=partial.dtype,
                tag=f"{tile_tag}:read_noise",
            )
            partial = partial + cfg.noise_std * scale * noise
        if cfg.adc_bits is not None:
            transfer_tag = f"{random_tag_prefix}:adc_transfer"
            if cfg.adc_mismatch_sharing == "row_tile":
                transfer_tag = f"{tile_tag}:adc_transfer"
            transfer_state = ADCTransferState.sample(
                random_stream=random_stream,
                lane_shape=(partial.shape[-1],),
                adc_bits=cfg.adc_bits,
                device=partial.device,
                dtype=partial.dtype,
                tag=transfer_tag,
                gain_mismatch_std=cfg.adc_gain_mismatch_std,
                offset_mismatch_std_lsb=cfg.adc_offset_mismatch_std_lsb,
                inl_std_lsb=cfg.adc_inl_std_lsb,
            )

            def code_transform(
                ideal_codes: torch.Tensor, qmin: int, qmax: int
            ) -> torch.Tensor:
                return transfer_state.apply(
                    ideal_codes,
                    qmin=qmin,
                    qmax=qmax,
                    lane_axes=(-1,),
                    random_stream=random_stream,
                    dynamic_tag=f"{tile_tag}:adc_read_noise",
                    read_noise_std_lsb=cfg.adc_read_noise_std_lsb,
                )

            adc_result = adc_quantize(
                partial,
                bits=cfg.adc_bits,
                mode=cfg.adc_mode,
                clip=_adc_clip_for_weight_mapping(cfg, w_tile),
                step=cfg.adc_step,
                gain_shift=cfg.adc_gain_shift,
                rounding=cfg.adc_rounding,
                code_transform=code_transform
                if _has_adc_code_nonidealities(cfg)
                else None,
            )
            if adc_observer is not None:
                adc_observer.update(partial, adc_result)
            partial = adc_result.value
        outputs.append(partial)
    y = torch.stack(outputs, dim=0).sum(dim=0)
    if bias is not None:
        y = y + bias
    return y


def _generic_vectorized_supported(
    x: torch.Tensor, weight: torch.Tensor, cfg: CIMConfig
) -> bool:
    if x.ndim < 2 or weight.ndim != 2 or x.shape[-1] != weight.shape[-1]:
        return False
    if cfg.compensate or cfg.bit_flip_prob or cfg.stuck_at_prob:
        return False
    if cfg.adc_bits is not None and cfg.adc_mode != "fixed":
        return False
    if cfg.adc_mismatch_sharing != "layer":
        return False
    if cfg.granularity == "tensor":
        return True
    axis = cfg.channel_axis if cfg.channel_axis >= 0 else x.ndim + cfg.channel_axis
    return cfg.granularity == "channel" and axis == x.ndim - 1


def _vectorized_cubic_tiles(x_tiles: torch.Tensor, cfg: CIMConfig) -> torch.Tensor:
    tile_axis = x_tiles.ndim - 2
    if cfg.granularity == "tensor":
        reduce_dims = tuple(dim for dim in range(x_tiles.ndim) if dim != tile_axis)
    else:
        reduce_dims = tuple(range(tile_axis))
    scale = x_tiles.detach().abs().amax(dim=reduce_dims, keepdim=True).clamp_min(1e-12)
    normalized = x_tiles / scale
    return (cfg.alpha * normalized.pow(3) + (1.0 - cfg.alpha) * normalized) * scale


def _vectorized_ir_drop(
    x_tiles: torch.Tensor, rows: int, tile_rows: int, strength: float
) -> torch.Tensor:
    if not strength:
        return x_tiles
    tile_count = x_tiles.shape[-2]
    positions = torch.arange(
        tile_rows, device=x_tiles.device, dtype=x_tiles.dtype
    ).reshape(1, tile_rows)
    active = (
        rows
        - torch.arange(tile_count, device=x_tiles.device).reshape(tile_count, 1)
        * tile_rows
    ).clamp(min=1, max=tile_rows)
    denominator = (active - 1).clamp_min(1).to(x_tiles.dtype)
    attenuation = (1.0 - strength * positions / denominator).clamp_min(0.0)
    shape = (1,) * (x_tiles.ndim - 2) + attenuation.shape
    return x_tiles * attenuation.reshape(shape)


def analog_tile_linear_vectorized(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cfg: CIMConfig,
    *,
    random_stream: LayerRandomStream | None = None,
    random_tag_prefix: str = "linear",
    adc_observer: ADCObserver | None = None,
) -> torch.Tensor:
    """Vectorized fixed-range generic tile partial-sum simulation."""

    if cfg.tile_rows <= 0:
        raise ValueError("tile_rows must be positive")
    if cfg.generic_max_partial_elements <= 0:
        raise ValueError("generic_max_partial_elements must be positive")
    if not _generic_vectorized_supported(x, weight, cfg):
        raise ValueError("configuration is unsupported by vectorized generic tiles")
    if cfg.adc_bits is None and _has_adc_code_nonidealities(cfg):
        raise ValueError("ADC code nonidealities require adc_bits")
    random_stream = random_stream or LayerRandomStream(
        cfg.seed, "__direct_analog_tile_linear__"
    )
    rows = x.shape[-1]
    tile_count = (rows + cfg.tile_rows - 1) // cfg.tile_rows
    padded_rows = tile_count * cfg.tile_rows
    pad_rows = padded_rows - rows
    x_padded = F.pad(x, (0, pad_rows)) if pad_rows else x
    weight_padded = F.pad(weight, (0, pad_rows)) if pad_rows else weight
    x_tiles = x_padded.reshape(*x.shape[:-1], tile_count, cfg.tile_rows)
    weight_tiles = weight_padded.reshape(weight.shape[0], tile_count, cfg.tile_rows)
    x_tiles = _vectorized_cubic_tiles(x_tiles, cfg)
    x_tiles = _vectorized_ir_drop(x_tiles, rows, cfg.tile_rows, cfg.ir_drop)
    leading_elements = x_tiles.numel() // (tile_count * cfg.tile_rows)
    partial_elements_per_output = leading_elements * tile_count
    output_chunk_lanes = max(
        1, cfg.generic_max_partial_elements // partial_elements_per_output
    )
    output_chunk_lanes = min(weight.shape[0], output_chunk_lanes)
    if cfg.noise_std or cfg.adc_read_noise_std_lsb:
        # Chunking would change tensor-wide read-noise scales or random draw order.
        output_chunk_lanes = weight.shape[0]

    transfer_state = None
    if cfg.adc_bits is not None:
        transfer_state = ADCTransferState.sample(
            random_stream=random_stream,
            lane_shape=(weight.shape[0],),
            adc_bits=cfg.adc_bits,
            device=x.device,
            dtype=x.dtype,
            tag=f"{random_tag_prefix}:adc_transfer",
            gain_mismatch_std=cfg.adc_gain_mismatch_std,
            offset_mismatch_std_lsb=cfg.adc_offset_mismatch_std_lsb,
            inl_std_lsb=cfg.adc_inl_std_lsb,
        )

    output_chunks = []
    for output_start in range(0, weight.shape[0], output_chunk_lanes):
        output_end = min(output_start + output_chunk_lanes, weight.shape[0])
        weight_chunk = weight_tiles[output_start:output_end]
        partial = torch.einsum("...tm,otm->...to", x_tiles, weight_chunk)

        if cfg.noise_std:
            noisy_partials = []
            for tile in range(tile_count):
                start = tile * cfg.tile_rows
                end = min(start + cfg.tile_rows, rows)
                tile_partial = partial[..., tile, :]
                scale = tensor_absmax(tile_partial).to(
                    device=tile_partial.device, dtype=tile_partial.dtype
                )
                noise = random_stream.randn_dynamic(
                    tuple(tile_partial.shape),
                    device=tile_partial.device,
                    dtype=tile_partial.dtype,
                    tag=f"{random_tag_prefix}:tile_{start}_{end}:read_noise",
                )
                noisy_partials.append(tile_partial + cfg.noise_std * scale * noise)
            partial = torch.stack(noisy_partials, dim=-2)

        if cfg.adc_bits is not None:
            if transfer_state is None:
                raise RuntimeError("ADC transfer state was not initialized")
            chunk_transfer_state = transfer_state.index_lanes(
                slice(output_start, output_end)
            )

            def code_transform(
                ideal_codes: torch.Tensor, qmin: int, qmax: int
            ) -> torch.Tensor:
                transformed = chunk_transfer_state.apply(
                    ideal_codes,
                    qmin=qmin,
                    qmax=qmax,
                    lane_axes=(-1,),
                )
                if not cfg.adc_read_noise_std_lsb:
                    return transformed
                noises = []
                for tile in range(tile_count):
                    start = tile * cfg.tile_rows
                    end = min(start + cfg.tile_rows, rows)
                    tile_codes = ideal_codes[..., tile, :]
                    noises.append(
                        random_stream.randn_dynamic(
                            tuple(tile_codes.shape),
                            device=tile_codes.device,
                            dtype=tile_codes.dtype,
                            tag=(
                                f"{random_tag_prefix}:tile_{start}_{end}:adc_read_noise"
                            ),
                        )
                    )
                return transformed + cfg.adc_read_noise_std_lsb * torch.stack(
                    noises, dim=-2
                )

            adc_clip = _adc_clip_for_weight_mapping(
                cfg,
                weight_chunk,
                tile_axis=1,
            )
            if not _has_adc_code_nonidealities(cfg):
                adc_step = cfg.adc_step
                if adc_step is None:
                    if adc_clip is None:
                        raise RuntimeError("fixed ADC requires a clip or step")
                    qmax = (1 << (cfg.adc_bits - 1)) - 1
                    adc_step = torch.as_tensor(
                        adc_clip, device=partial.device, dtype=partial.dtype
                    ).clamp_min(1e-12) / max(qmax, 1)
                adc_result = fused_fixed_adc_quantize(
                    partial,
                    bits=cfg.adc_bits,
                    step=adc_step,
                    gain_shift=cfg.adc_gain_shift,
                    rounding=cfg.adc_rounding,
                )
            else:
                adc_result = adc_quantize(
                    partial,
                    bits=cfg.adc_bits,
                    mode=cfg.adc_mode,
                    clip=adc_clip,
                    step=cfg.adc_step,
                    gain_shift=cfg.adc_gain_shift,
                    rounding=cfg.adc_rounding,
                    code_transform=code_transform,
                )
            if adc_observer is not None:
                adc_observer.update(partial, adc_result)
            partial = adc_result.value

        output_chunks.append(partial.sum(dim=-2))

    output = torch.cat(output_chunks, dim=-1)
    if bias is not None:
        output = output + bias
    return output


def analog_tile_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cfg: CIMConfig,
    *,
    random_stream: LayerRandomStream | None = None,
    random_tag_prefix: str = "linear",
    adc_observer: ADCObserver | None = None,
) -> torch.Tensor:
    if cfg.generic_implementation not in {"reference", "vectorized", "auto"}:
        raise ValueError(
            f"unsupported generic implementation: {cfg.generic_implementation}"
        )
    use_vectorized = cfg.generic_implementation != "reference" and (
        _generic_vectorized_supported(x, weight, cfg)
    )
    function = (
        analog_tile_linear_vectorized
        if use_vectorized
        else analog_tile_linear_reference
    )
    return function(
        x,
        weight,
        bias,
        cfg,
        random_stream=random_stream,
        random_tag_prefix=random_tag_prefix,
        adc_observer=adc_observer,
    )


def _pair(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, int):
        return value, value
    if len(value) != 2:
        raise ValueError(f"expected an int or a pair, got {value}")
    return int(value[0]), int(value[1])


def analog_tile_conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cfg: CIMConfig,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 0,
    dilation: int | tuple[int, int] = 1,
    groups: int = 1,
    random_stream: LayerRandomStream | None = None,
    adc_observer: ADCObserver | None = None,
) -> torch.Tensor:
    """Reference Conv2d mapping with one ADC conversion per tile partial sum."""

    if x.ndim != 4 or weight.ndim != 4:
        raise ValueError("analog_tile_conv2d expects NCHW input and OIHW weight")
    if groups <= 0 or x.shape[1] % groups or weight.shape[0] % groups:
        raise ValueError("input and output channels must be divisible by groups")
    channels_per_group = x.shape[1] // groups
    if weight.shape[1] != channels_per_group:
        raise ValueError("weight input channels do not match grouped input")
    random_stream = random_stream or LayerRandomStream(
        cfg.seed, "__direct_analog_tile_conv2d__"
    )

    kernel_size = (weight.shape[2], weight.shape[3])
    patches = F.unfold(
        x,
        kernel_size=kernel_size,
        dilation=dilation,
        padding=padding,
        stride=stride,
    )
    rows_per_group = channels_per_group * kernel_size[0] * kernel_size[1]
    outputs_per_group = weight.shape[0] // groups
    group_outputs = []
    for group in range(groups):
        row_start = group * rows_per_group
        row_end = row_start + rows_per_group
        output_start = group * outputs_per_group
        output_end = output_start + outputs_per_group
        group_input = patches[:, row_start:row_end, :].transpose(1, 2)
        group_weight = weight[output_start:output_end].reshape(
            outputs_per_group, rows_per_group
        )
        group_outputs.append(
            analog_tile_linear(
                group_input,
                group_weight,
                None,
                cfg,
                random_stream=random_stream,
                random_tag_prefix=f"conv_group_{group}",
                adc_observer=adc_observer,
            )
        )

    output = torch.cat(group_outputs, dim=-1).transpose(1, 2)
    stride_pair = _pair(stride)
    padding_pair = _pair(padding)
    dilation_pair = _pair(dilation)
    output_height = (
        x.shape[2] + 2 * padding_pair[0] - dilation_pair[0] * (kernel_size[0] - 1) - 1
    ) // stride_pair[0] + 1
    output_width = (
        x.shape[3] + 2 * padding_pair[1] - dilation_pair[1] * (kernel_size[1] - 1) - 1
    ) // stride_pair[1] + 1
    output = output.reshape(x.shape[0], weight.shape[0], output_height, output_width)
    if bias is not None:
        output = output + bias.reshape(1, -1, 1, 1)
    return output


def _perturb_codes(
    q: torch.Tensor,
    bits: int,
    cfg: CIMConfig,
    random_stream: LayerRandomStream,
    *,
    tag: str,
    transient: bool,
) -> torch.Tensor:
    if not cfg.bit_flip_prob and not cfg.stuck_at_prob:
        return q
    if cfg.bit_flip_prob:
        generator = (
            random_stream.dynamic_generator(device=q.device, tag=f"{tag}:bit_flip")
            if transient
            else random_stream.static_generator(device=q.device, tag=f"{tag}:bit_flip")
        )
        q = perturb_twos_complement_codes(
            q,
            bits,
            bit_flip_prob=cfg.bit_flip_prob,
            generator=generator,
        )
    if cfg.stuck_at_prob:
        q = perturb_twos_complement_codes(
            q,
            bits,
            stuck_at_prob=cfg.stuck_at_prob,
            stuck_at_value=cfg.stuck_at_value,
            generator=random_stream.static_generator(
                device=q.device, tag=f"{tag}:stuck_at"
            ),
        )
    return q


def _apply_code_faults(
    x: torch.Tensor,
    bits: int,
    cfg: CIMConfig,
    random_stream: LayerRandomStream,
    *,
    tag: str,
    transient: bool,
    per_channel_axis: int | None = None,
) -> torch.Tensor:
    if not cfg.bit_flip_prob and not cfg.stuck_at_prob:
        return x
    q, scale = quantize_symmetric(x, bits=bits, per_channel_axis=per_channel_axis)
    q = _perturb_codes(
        q,
        bits,
        cfg,
        random_stream,
        tag=tag,
        transient=transient,
    )
    y = dequantize_symmetric(q, scale.to(device=x.device, dtype=x.dtype))
    return x + (y - x).detach()


def digital_bitserial_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cfg: CIMConfig,
    *,
    random_stream: LayerRandomStream | None = None,
) -> torch.Tensor:
    """DIMC linear simulation with two's-complement bit perturbation."""
    if cfg.linear_input_granularity not in {"tensor", "row"}:
        raise ValueError("linear_input_granularity must be 'tensor' or 'row'")
    qx, sx = quantize_symmetric(
        x,
        bits=cfg.input_bits,
        per_row=cfg.linear_input_granularity == "row",
    )
    qw, sw = quantize_symmetric(weight, bits=cfg.weight_bits, per_channel_axis=0)
    random_stream = random_stream or LayerRandomStream(
        cfg.seed, "__direct_digital_bitserial_linear__"
    )
    qx = _perturb_codes(
        qx,
        cfg.input_bits,
        cfg,
        random_stream,
        tag="input_codes",
        transient=True,
    )
    qw = _perturb_codes(
        qw,
        cfg.weight_bits,
        cfg,
        random_stream,
        tag="weight_codes",
        transient=False,
    )
    x_deq = qx.to(dtype=x.dtype) * sx.to(device=x.device, dtype=x.dtype)
    w_deq = qw.to(dtype=weight.dtype) * sw.to(device=weight.device, dtype=weight.dtype)
    x_ste = x + (x_deq - x).detach()
    weight_ste = weight + (w_deq - weight).detach()
    y = F.linear(x_ste, weight_ste, bias)
    if cfg.adc_bits is not None:
        y = adc_fake_quantize(
            y,
            bits=cfg.adc_bits,
            mode=cfg.adc_mode,
            clip=cfg.adc_clip,
            step=cfg.adc_step,
        )
    return y


def digital_bitserial_conv2d(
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
) -> torch.Tensor:
    """DIMC Conv2d with code-level faults and straight-through gradients."""

    qx, sx = quantize_symmetric(x, bits=cfg.input_bits)
    qw, sw = quantize_symmetric(weight, bits=cfg.weight_bits, per_channel_axis=0)
    random_stream = random_stream or LayerRandomStream(
        cfg.seed, "__direct_digital_bitserial_conv2d__"
    )
    qx = _perturb_codes(
        qx,
        cfg.input_bits,
        cfg,
        random_stream,
        tag="input_codes",
        transient=True,
    )
    qw = _perturb_codes(
        qw,
        cfg.weight_bits,
        cfg,
        random_stream,
        tag="weight_codes",
        transient=False,
    )
    x_deq = qx.to(dtype=x.dtype) * sx.to(device=x.device, dtype=x.dtype)
    w_deq = qw.to(dtype=weight.dtype) * sw.to(device=weight.device, dtype=weight.dtype)
    x_ste = x + (x_deq - x).detach()
    weight_ste = weight + (w_deq - weight).detach()
    y = F.conv2d(x_ste, weight_ste, bias, stride, padding, dilation, groups)
    if cfg.adc_bits is not None:
        y = adc_fake_quantize(
            y,
            bits=cfg.adc_bits,
            mode=cfg.adc_mode,
            clip=cfg.adc_clip,
            step=cfg.adc_step,
        )
    return y
