from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import math
import re
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from .adc_observer import ADCObserver
from .bpbs import bpbs_tile_conv2d, bpbs_tile_linear
from .cim_simulator import (
    CIMConfig,
    analog_tile_conv2d,
    analog_tile_linear,
    digital_bitserial_conv2d,
    digital_bitserial_linear,
)
from .fast_ops import (
    fused_fake_quant,
    fused_fake_quant_cubic,
    perturb_twos_complement_codes,
)
from .nonlinearity import cubic_nonlinearity
from .quantization import (
    adc_fake_quantize,
    dequantize_symmetric,
    fake_quantize,
    fake_quantize_static_range,
    quantize_symmetric,
    raoq_activation_shift,
)
from .random_state import LayerRandomStream


@dataclass(frozen=True)
class QATConfig:
    input_bits: int = 8
    weight_bits: int = 8
    linear_input_granularity: Literal["tensor", "row", "static"] = "tensor"
    raoq_a_shift: bool = False
    raoq_a_shift_patterns: tuple[str, ...] = ()
    adc_bits: int | None = None
    adc_mode: Literal["dynamic", "fixed"] = "dynamic"
    adc_clip: float | None = None
    adc_step: float | None = None
    adc_range_model: Literal["absolute", "mapped"] = "absolute"
    backend: Literal["float", "fake", "aimc", "dimc"] = "fake"
    aimc_datapath: Literal["generic_tile", "jia_bpbs"] = "generic_tile"
    generic_implementation: Literal["reference", "vectorized", "auto"] = "auto"
    generic_max_partial_elements: int = 33_554_432
    tile_rows: int = 128
    alpha: float = 0.0
    cubic_granularity: Literal["tensor", "channel"] = "tensor"
    channel_axis: int = 1
    noise_std: float = 0.0
    ir_drop: float = 0.0
    weight_programming_noise_std: float = 0.0
    weight_programming_noise_granularity: Literal["channel", "row_tile"] = "channel"
    weight_clip_sigma: float = 0.0
    smoothquant_alpha: float | None = None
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
    seed: int | None = None
    fast_ops: bool = True
    compensate: bool = False


class QATWrapper(nn.Module):
    """QAT wrapper for matrix operators with explicit hardware semantics."""

    def __init__(self, module: nn.Module, config: QATConfig, layer_name: str):
        super().__init__()
        self.module = module
        self.config = config
        self.layer_name = layer_name
        self._random_stream_key = (config.seed, layer_name)
        self._hardware_random_stream = LayerRandomStream(config.seed, layer_name)
        self._hardware_random_streams = {
            self._random_stream_key: self._hardware_random_stream
        }
        self._adc_observer: ADCObserver | None = None
        buffer_device = module.weight.device
        self.register_buffer(
            "_adc_gain_shift",
            torch.tensor(0, dtype=torch.int32, device=buffer_device),
            persistent=True,
        )
        self._adc_gain_shift_value = 0
        self.register_buffer(
            "_input_range",
            torch.tensor(float("nan"), dtype=torch.float32, device=buffer_device),
            persistent=True,
        )
        self.register_buffer(
            "_raoq_a_shift_min",
            torch.tensor(float("nan"), dtype=torch.float32, device=buffer_device),
            persistent=True,
        )
        self.register_buffer(
            "_raoq_a_shift_max",
            torch.tensor(float("nan"), dtype=torch.float32, device=buffer_device),
            persistent=True,
        )
        self._input_range_calibrating = False
        self._input_range_preserved_during_calibration = False
        self._input_range_std_alpha = 0.0
        self._input_range_quantile = 1.0
        self._input_range_max_samples = 262_144
        smoothquant_features = (
            module.in_features if isinstance(module, nn.Linear) else 0
        )
        self.register_buffer(
            "_smoothquant_scale",
            torch.ones(smoothquant_features, dtype=torch.float32, device=buffer_device),
            persistent=True,
        )
        self.register_buffer(
            "_smoothquant_activation_absmax",
            torch.zeros(
                smoothquant_features, dtype=torch.float32, device=buffer_device
            ),
            persistent=False,
        )
        self.register_buffer(
            "_smoothquant_ready",
            torch.tensor(False, device=buffer_device),
            persistent=True,
        )
        self._smoothquant_calibrating = False

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError as exc:
            module = self._modules.get("module")
            if module is not None and hasattr(module, name):
                return getattr(module, name)
            raise exc

    def _cim_config(self) -> CIMConfig:
        cfg = self.config
        return CIMConfig(
            aimc_datapath=cfg.aimc_datapath,
            generic_implementation=cfg.generic_implementation,
            generic_max_partial_elements=cfg.generic_max_partial_elements,
            tile_rows=cfg.tile_rows,
            input_bits=cfg.input_bits,
            weight_bits=cfg.weight_bits,
            linear_input_granularity=cfg.linear_input_granularity,
            adc_bits=cfg.adc_bits,
            adc_mode=cfg.adc_mode,
            adc_clip=cfg.adc_clip,
            adc_step=cfg.adc_step,
            adc_range_model=cfg.adc_range_model,
            adc_input_range=self._mapped_adc_input_range(),
            adc_gain_shift=self.get_adc_gain_shift(),
            alpha=cfg.alpha,
            granularity=cfg.cubic_granularity,
            channel_axis=cfg.channel_axis,
            noise_std=cfg.noise_std,
            ir_drop=cfg.ir_drop,
            bit_flip_prob=cfg.bit_flip_prob,
            stuck_at_prob=cfg.stuck_at_prob,
            stuck_at_value=cfg.stuck_at_value,
            bpbs_implementation=cfg.bpbs_implementation,
            bpbs_full_scale_rows=cfg.bpbs_full_scale_rows,
            bpbs_max_plane_elements=cfg.bpbs_max_plane_elements,
            adc_gain_mismatch_std=cfg.adc_gain_mismatch_std,
            adc_offset_mismatch_std_lsb=cfg.adc_offset_mismatch_std_lsb,
            adc_inl_std_lsb=cfg.adc_inl_std_lsb,
            adc_mismatch_sharing=cfg.adc_mismatch_sharing,
            adc_read_noise_std_lsb=cfg.adc_read_noise_std_lsb,
            seed=cfg.seed,
            compensate=cfg.compensate,
        )

    def start_input_range_calibration(
        self,
        std_alpha: float,
        quantile: float = 1.0,
        max_samples: int = 262_144,
        preserve_input_range: bool = False,
    ) -> None:
        if self.config.linear_input_granularity != "static":
            return
        if std_alpha <= 0.0:
            raise ValueError("input-range std_alpha must be positive")
        if not 0.0 < quantile <= 1.0:
            raise ValueError("input-range quantile must be in (0, 1]")
        if max_samples <= 0:
            raise ValueError("input-range max_samples must be positive")
        if preserve_input_range and not torch.isfinite(self._input_range):
            raise RuntimeError(
                f"input range must be calibrated before it can be preserved for {self.layer_name}"
            )
        if not preserve_input_range:
            self._input_range.fill_(float("nan"))
        self._raoq_a_shift_min.fill_(float("nan"))
        self._raoq_a_shift_max.fill_(float("nan"))
        self._input_range_calibrating = True
        self._input_range_preserved_during_calibration = preserve_input_range
        self._input_range_std_alpha = float(std_alpha)
        self._input_range_quantile = float(quantile)
        self._input_range_max_samples = int(max_samples)

    def finish_input_range_calibration(self) -> None:
        if self.config.linear_input_granularity != "static":
            return
        self._input_range_calibrating = False
        if not torch.isfinite(self._input_range):
            raise RuntimeError(f"input range was not calibrated for {self.layer_name}")
        if self._uses_raoq_a_shift():
            minimum, maximum = self.get_raoq_a_shift_range()
            if maximum <= minimum:
                raise RuntimeError(
                    f"RAOQ A-shift range is degenerate for {self.layer_name}"
                )
        self._input_range_preserved_during_calibration = False

    def get_input_range(self) -> float:
        if not torch.isfinite(self._input_range):
            raise RuntimeError(f"input range is not calibrated for {self.layer_name}")
        return float(self._input_range.item())

    def get_raoq_a_shift_range(self) -> tuple[float, float]:
        if not torch.isfinite(self._raoq_a_shift_min) or not torch.isfinite(
            self._raoq_a_shift_max
        ):
            raise RuntimeError(
                f"RAOQ A-shift range is not calibrated for {self.layer_name}"
            )
        return (
            float(self._raoq_a_shift_min.item()),
            float(self._raoq_a_shift_max.item()),
        )

    def _uses_raoq_a_shift(self) -> bool:
        cfg = self.config
        return cfg.raoq_a_shift and (
            not cfg.raoq_a_shift_patterns
            or _matches_name_pattern(self.layer_name, cfg.raoq_a_shift_patterns)
        )

    def _mapped_adc_input_range(self) -> torch.Tensor | None:
        cfg = self.config
        if cfg.linear_input_granularity != "static":
            return None
        if not self._uses_raoq_a_shift():
            return self._input_range
        minimum, maximum = self.get_raoq_a_shift_range()
        qmax = (1 << cfg.input_bits) - 1
        center = 1 << (cfg.input_bits - 1)
        return self._raoq_a_shift_min.new_tensor((maximum - minimum) * center / qmax)

    def _update_input_range(self, x: torch.Tensor) -> None:
        working = x.detach().float()
        std = working.std() if working.numel() > 1 else working.new_zeros(())
        values = working.reshape(-1)
        collect_raoq_range = self._uses_raoq_a_shift()
        if self._input_range_quantile == 1.0:
            absolute = values.abs()
            percentile = absolute.amax()
            if collect_raoq_range:
                lower = values.amin()
                upper = values.amax()
        else:
            if values.numel() > self._input_range_max_samples:
                positions = torch.arange(
                    self._input_range_max_samples,
                    device=values.device,
                    dtype=torch.int64,
                )
                indices = torch.div(
                    (2 * positions + 1) * values.numel(),
                    2 * self._input_range_max_samples,
                    rounding_mode="floor",
                )
                values = values[indices]
            absolute = values.abs()
            percentile = torch.quantile(absolute, self._input_range_quantile)
            if collect_raoq_range:
                bounds = torch.quantile(
                    values,
                    values.new_tensor(
                        [1.0 - self._input_range_quantile, self._input_range_quantile]
                    ),
                )
                lower, upper = bounds.unbind()
        if not self._input_range_preserved_during_calibration:
            candidate = torch.maximum(
                self._input_range_std_alpha * std,
                percentile.clamp_min(1e-12),
            )
            if torch.isfinite(self._input_range):
                candidate = torch.maximum(candidate, self._input_range)
            self._input_range.copy_(candidate.to(self._input_range))
        if collect_raoq_range:
            if torch.isfinite(self._raoq_a_shift_min):
                lower = torch.minimum(lower, self._raoq_a_shift_min)
                upper = torch.maximum(upper, self._raoq_a_shift_max)
            self._raoq_a_shift_min.copy_(lower.to(self._raoq_a_shift_min))
            self._raoq_a_shift_max.copy_(upper.to(self._raoq_a_shift_max))

    def start_smoothquant_calibration(self) -> None:
        alpha = self.config.smoothquant_alpha
        if alpha is None:
            return
        if not isinstance(self.module, nn.Linear):
            raise ValueError("SmoothQuant calibration currently supports Linear only")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("smoothquant_alpha must be in [0, 1]")
        self._smoothquant_activation_absmax.zero_()
        self._smoothquant_scale.fill_(1.0)
        self._smoothquant_ready.fill_(False)
        self._smoothquant_calibrating = True

    def _update_smoothquant_statistics(self, x: torch.Tensor) -> None:
        reduce_dims = tuple(range(x.ndim - 1))
        observed = x.detach().float().abs().amax(dim=reduce_dims)
        self._smoothquant_activation_absmax.copy_(
            torch.maximum(self._smoothquant_activation_absmax, observed)
        )

    def finish_smoothquant_calibration(self) -> None:
        alpha = self.config.smoothquant_alpha
        if alpha is None:
            return
        self._smoothquant_calibrating = False
        activation = self._smoothquant_activation_absmax.clamp_min(1e-8)
        weight = self.module.weight.detach().float().abs().amax(dim=0).clamp_min(1e-8)
        scale = activation.pow(alpha) / weight.pow(1.0 - alpha)
        self._smoothquant_scale.copy_(scale.clamp_min(1e-5))
        self._smoothquant_ready.fill_(True)

    def smoothquant_operands(
        self, x: torch.Tensor, weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.config.smoothquant_alpha is None:
            return x, weight
        if self._smoothquant_calibrating:
            self._update_smoothquant_statistics(x)
        elif not bool(self._smoothquant_ready.item()):
            raise RuntimeError(f"SmoothQuant is not calibrated for {self.layer_name}")
        scale_x = self._smoothquant_scale.to(device=x.device, dtype=x.dtype)
        scale_w = self._smoothquant_scale.to(device=weight.device, dtype=weight.dtype)
        return x / scale_x, weight * scale_w.unsqueeze(0)

    def _has_code_faults(self) -> bool:
        return bool(self.config.bit_flip_prob or self.config.stuck_at_prob)

    def set_adc_gain_shift(self, gain_shift: int) -> None:
        if not isinstance(gain_shift, int):
            raise TypeError("gain_shift must be an integer")
        if self.config.aimc_datapath == "jia_bpbs" and gain_shift:
            raise ValueError(
                "Jia BPBS uses row partition rather than a per-layer analog gain"
            )
        self._adc_gain_shift.fill_(gain_shift)
        self._adc_gain_shift_value = gain_shift

    def get_adc_gain_shift(self) -> int:
        return self._adc_gain_shift_value

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        legacy_optional_keys = (
            f"{prefix}_raoq_a_shift_min",
            f"{prefix}_raoq_a_shift_max",
        )
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        for key in legacy_optional_keys:
            if key not in state_dict and key in missing_keys:
                missing_keys.remove(key)
        self._adc_gain_shift_value = int(self._adc_gain_shift.item())

    def _random_stream(self) -> LayerRandomStream:
        key = (self.config.seed, self.layer_name)
        stream = self._hardware_random_streams.get(key)
        if stream is None:
            stream = LayerRandomStream(*key)
            self._hardware_random_streams[key] = stream
        self._random_stream_key = key
        self._hardware_random_stream = stream
        return self._hardware_random_stream

    def reset_hardware_random_state(self) -> None:
        self._random_stream_key = (self.config.seed, self.layer_name)
        self._hardware_random_stream = LayerRandomStream(
            self.config.seed, self.layer_name
        )
        self._hardware_random_streams = {
            self._random_stream_key: self._hardware_random_stream
        }

    def enable_adc_observer(self, max_samples: int = 65_536) -> None:
        if self.config.adc_bits is None:
            raise ValueError("cannot observe ADC metrics when adc_bits is None")
        self._adc_observer = ADCObserver(
            self.layer_name,
            adc_bits=self.config.adc_bits,
            max_samples=max_samples,
        )

    def disable_adc_observer(self) -> None:
        self._adc_observer = None

    def reset_adc_observer(self) -> None:
        if self._adc_observer is not None:
            self._adc_observer.reset()

    def adc_summary(self) -> dict[str, int | float | str | None] | None:
        if self._adc_observer is None:
            return None
        return self._adc_observer.summary()

    def _active_adc_observer(self) -> ADCObserver | None:
        observer = self._adc_observer
        if observer is None:
            return None
        if self.config.adc_bits is None:
            return None
        if observer.adc_bits != self.config.adc_bits:
            self.enable_adc_observer(max_samples=observer.max_samples)
        return self._adc_observer

    def _apply_aimc_code_faults(
        self,
        x: torch.Tensor,
        bits: int,
        *,
        tag: str,
        transient: bool,
        per_channel_axis: int | None = None,
    ) -> torch.Tensor:
        cfg = self.config
        if cfg.backend != "aimc" or not self._has_code_faults():
            return x
        q, scale = quantize_symmetric(x, bits=bits, per_channel_axis=per_channel_axis)
        random_stream = self._random_stream()
        if cfg.bit_flip_prob:
            generator = (
                random_stream.dynamic_generator(device=x.device, tag=f"{tag}:bit_flip")
                if transient
                else random_stream.static_generator(
                    device=x.device, tag=f"{tag}:bit_flip"
                )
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
                    device=x.device, tag=f"{tag}:stuck_at"
                ),
            )
        y = dequantize_symmetric(q, scale.to(device=x.device, dtype=x.dtype))
        return x + (y - x).detach()

    def _apply_weight_programming_noise(self, weight: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        std = cfg.weight_programming_noise_std
        if cfg.backend != "aimc" or not std:
            return weight
        if std < 0.0:
            raise ValueError("weight programming noise must be nonnegative")
        if cfg.aimc_datapath == "jia_bpbs":
            raise ValueError(
                "Jia BPBS does not use NVM weight programming noise semantics"
            )
        if cfg.weight_programming_noise_granularity == "channel":
            scale = weight.detach().abs().flatten(1).amax(dim=1, keepdim=True)
            scale = scale.reshape((-1,) + (1,) * (weight.ndim - 1))
        elif cfg.weight_programming_noise_granularity == "row_tile":
            flat = weight.detach().reshape(weight.shape[0], -1)
            scale_parts = []
            for start in range(0, flat.shape[1], cfg.tile_rows):
                end = min(start + cfg.tile_rows, flat.shape[1])
                tile = flat[:, start:end]
                tile_scale = tile.abs().amax(dim=1, keepdim=True)
                scale_parts.append(tile_scale.expand(-1, end - start))
            scale = torch.cat(scale_parts, dim=1).reshape_as(weight)
        else:
            raise ValueError(
                "weight_programming_noise_granularity must be 'channel' or 'row_tile'"
            )
        noise = self._random_stream().randn_static(
            tuple(weight.shape),
            device=weight.device,
            dtype=weight.dtype,
            tag="weight_programming_noise",
        )
        return weight + (std * scale * noise).detach()

    def _clipped_weight(self, weight: torch.Tensor, *, ste: bool) -> torch.Tensor:
        sigma = self.config.weight_clip_sigma
        if not sigma:
            return weight
        if sigma < 0.0:
            raise ValueError("weight_clip_sigma must be nonnegative")
        flat = weight.float().reshape(weight.shape[0], -1)
        threshold = (sigma * flat.std(dim=1, keepdim=True)).clamp_min(1e-12)
        clipped = flat.clamp(-threshold, threshold).reshape_as(weight).to(weight.dtype)
        return weight + (clipped - weight).detach() if ste else clipped

    def materialize_weight_clipping(self) -> None:
        if not self.config.weight_clip_sigma:
            return
        with torch.no_grad():
            self.module.weight.copy_(
                self._clipped_weight(self.module.weight, ste=False)
            )

    def forward_linear(
        self, x: torch.Tensor, weight: torch.Tensor | None = None
    ) -> torch.Tensor:
        if not isinstance(self.module, nn.Linear):
            raise TypeError("forward_linear requires a wrapped Linear module")
        cfg = self.config
        active_weight = self.module.weight if weight is None else weight
        if active_weight.shape != self.module.weight.shape:
            raise ValueError("weight override must match the wrapped Linear weight")
        if cfg.backend == "float":
            return F.linear(x, active_weight, self.module.bias)
        x, active_weight = self.smoothquant_operands(x, active_weight)
        active_weight = self._clipped_weight(active_weight, ste=True)
        use_raoq_a_shift = self._uses_raoq_a_shift()
        if use_raoq_a_shift and (
            cfg.backend == "dimc" or cfg.aimc_datapath != "generic_tile"
        ):
            raise ValueError("RAOQ A-shift is implemented only for generic AIMC tiles")
        if (
            use_raoq_a_shift
            and cfg.adc_range_model == "mapped"
            and cfg.linear_input_granularity != "static"
        ):
            raise ValueError("mapped RAOQ A-shift requires a static input range")
        if cfg.backend == "dimc":
            return digital_bitserial_linear(
                x,
                active_weight,
                self.module.bias,
                self._cim_config(),
                random_stream=self._random_stream(),
            )
        correction = None
        if use_raoq_a_shift:
            if cfg.linear_input_granularity == "static":
                if self._input_range_calibrating:
                    self._update_input_range(x)
                minimum, maximum = self.get_raoq_a_shift_range()
                xq, correction = raoq_activation_shift(
                    x,
                    cfg.input_bits,
                    minimum=minimum,
                    maximum=maximum,
                )
            else:
                xq, correction = raoq_activation_shift(
                    x,
                    cfg.input_bits,
                    per_row=cfg.linear_input_granularity == "row",
                )
        elif cfg.linear_input_granularity == "row":
            xq = fake_quantize(x, cfg.input_bits, per_row=True)
        elif cfg.linear_input_granularity == "static":
            if self._input_range_calibrating:
                self._update_input_range(x)
            if not torch.isfinite(self._input_range):
                raise RuntimeError(
                    f"input range is not calibrated for {self.layer_name}"
                )
            xq = fake_quantize_static_range(x, cfg.input_bits, self._input_range)
        elif cfg.linear_input_granularity == "tensor":
            xq = (
                fused_fake_quant(x, cfg.input_bits)
                if cfg.fast_ops
                else fake_quantize(x, cfg.input_bits)
            )
        else:
            raise ValueError(
                "linear_input_granularity must be 'tensor', 'row' or 'static'"
            )
        wq = fake_quantize(active_weight, cfg.weight_bits, per_channel_axis=0)
        wq = self._apply_weight_programming_noise(wq)
        if cfg.backend == "aimc":
            if cfg.aimc_datapath == "jia_bpbs":
                return bpbs_tile_linear(
                    xq,
                    wq,
                    self.module.bias,
                    self._cim_config(),
                    random_stream=self._random_stream(),
                    adc_observer=self._active_adc_observer(),
                )
            if cfg.aimc_datapath != "generic_tile":
                raise ValueError(f"unsupported AIMC datapath: {cfg.aimc_datapath}")
            use_linear_ste = bool(
                correction is None
                and not cfg.alpha
                and not cfg.ir_drop
                and not cfg.compensate
                and torch.is_grad_enabled()
                and (xq.requires_grad or wq.requires_grad)
            )
            if use_linear_ste:
                with torch.no_grad():
                    hardware_output = analog_tile_linear(
                        xq,
                        wq,
                        self.module.bias,
                        self._cim_config(),
                        random_stream=self._random_stream(),
                        adc_observer=self._active_adc_observer(),
                    )
                surrogate = F.linear(xq, wq, self.module.bias)
                merged = (
                    surrogate.float()
                    + (hardware_output.float() - surrogate.float()).detach()
                )
                return merged.to(dtype=surrogate.dtype)
            output = analog_tile_linear(
                xq,
                wq,
                None if correction is not None else self.module.bias,
                self._cim_config(),
                random_stream=self._random_stream(),
                adc_observer=self._active_adc_observer(),
            )
            if correction is None:
                return output
            corrected = output.to(torch.float32) + correction.to(torch.float32) * wq.to(
                torch.float32
            ).sum(dim=-1)
            if self.module.bias is not None:
                corrected = corrected + self.module.bias.to(torch.float32)
            return corrected.to(output.dtype)
        y = F.linear(
            xq,
            wq,
            None if correction is not None else self.module.bias,
        )
        if correction is not None:
            corrected = y.to(torch.float32) + correction.to(torch.float32) * wq.to(
                torch.float32
            ).sum(dim=-1)
            if self.module.bias is not None:
                corrected = corrected + self.module.bias.to(torch.float32)
            y = corrected.to(y.dtype)
        return adc_fake_quantize(
            y, cfg.adc_bits, mode=cfg.adc_mode, clip=cfg.adc_clip, step=cfg.adc_step
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        if isinstance(self.module, nn.Linear):
            return self.forward_linear(x)
        if isinstance(self.module, nn.Conv2d):
            if cfg.backend == "float":
                return F.conv2d(
                    x,
                    self.module.weight,
                    self.module.bias,
                    self.module.stride,
                    self.module.padding,
                    self.module.dilation,
                    self.module.groups,
                )
            use_raoq_a_shift = self._uses_raoq_a_shift()
            if use_raoq_a_shift and (
                cfg.backend == "dimc" or cfg.aimc_datapath != "generic_tile"
            ):
                raise ValueError(
                    "RAOQ A-shift is implemented only for generic AIMC tiles"
                )
            if (
                use_raoq_a_shift
                and cfg.adc_range_model == "mapped"
                and cfg.linear_input_granularity != "static"
            ):
                raise ValueError("mapped RAOQ A-shift requires a static input range")
            if cfg.backend == "dimc":
                return digital_bitserial_conv2d(
                    x,
                    self.module.weight,
                    self.module.bias,
                    self._cim_config(),
                    stride=self.module.stride,
                    padding=self.module.padding,
                    dilation=self.module.dilation,
                    groups=self.module.groups,
                    random_stream=self._random_stream(),
                )
            if cfg.linear_input_granularity == "static":
                if self._input_range_calibrating:
                    self._update_input_range(x)
                if use_raoq_a_shift:
                    minimum, maximum = self.get_raoq_a_shift_range()
                    xq, correction = raoq_activation_shift(
                        x,
                        cfg.input_bits,
                        minimum=minimum,
                        maximum=maximum,
                    )
                else:
                    if not torch.isfinite(self._input_range):
                        raise RuntimeError(
                            f"input range is not calibrated for {self.layer_name}"
                        )
                    xq = fake_quantize_static_range(
                        x, cfg.input_bits, self._input_range
                    )
                    correction = None
            else:
                if use_raoq_a_shift:
                    xq, correction = raoq_activation_shift(x, cfg.input_bits)
                else:
                    xq = (
                        fused_fake_quant(x, cfg.input_bits)
                        if cfg.fast_ops
                        else fake_quantize(x, cfg.input_bits)
                    )
                    correction = None
            clipped_weight = self._clipped_weight(self.module.weight, ste=True)
            wq = fake_quantize(clipped_weight, cfg.weight_bits, per_channel_axis=0)
            wq = self._apply_weight_programming_noise(wq)
            if cfg.backend == "aimc":
                if cfg.aimc_datapath == "jia_bpbs":
                    return bpbs_tile_conv2d(
                        xq,
                        wq,
                        self.module.bias,
                        self._cim_config(),
                        stride=self.module.stride,
                        padding=self.module.padding,
                        dilation=self.module.dilation,
                        groups=self.module.groups,
                        random_stream=self._random_stream(),
                        adc_observer=self._active_adc_observer(),
                    )
                if cfg.aimc_datapath != "generic_tile":
                    raise ValueError(f"unsupported AIMC datapath: {cfg.aimc_datapath}")
                output = analog_tile_conv2d(
                    xq,
                    wq,
                    None if correction is not None else self.module.bias,
                    self._cim_config(),
                    stride=self.module.stride,
                    padding=self.module.padding,
                    dilation=self.module.dilation,
                    groups=self.module.groups,
                    random_stream=self._random_stream(),
                    adc_observer=self._active_adc_observer(),
                )
            else:
                output = F.conv2d(
                    xq,
                    wq,
                    None if correction is not None else self.module.bias,
                    self.module.stride,
                    self.module.padding,
                    self.module.dilation,
                    self.module.groups,
                )
            if correction is not None:
                if correction.numel() != 1:
                    raise ValueError("Conv2d A-shift requires one affine input range")
                correction_input = torch.ones_like(xq, dtype=torch.float32)
                correction_input = correction_input * correction.float()
                correction_output = F.conv2d(
                    correction_input,
                    wq.float(),
                    None,
                    self.module.stride,
                    self.module.padding,
                    self.module.dilation,
                    self.module.groups,
                )
                corrected = output.float() + correction_output
                if self.module.bias is not None:
                    corrected = corrected + self.module.bias.float().reshape(
                        1, -1, 1, 1
                    )
                return corrected.to(output.dtype)
            if cfg.backend == "aimc":
                return output
            return adc_fake_quantize(
                output,
                cfg.adc_bits,
                mode=cfg.adc_mode,
                clip=cfg.adc_clip,
                step=cfg.adc_step,
            )
        if isinstance(self.module, nn.ConvTranspose2d):
            if cfg.backend == "float":
                return F.conv_transpose2d(
                    x,
                    self.module.weight,
                    self.module.bias,
                    self.module.stride,
                    self.module.padding,
                    self.module.output_padding,
                    self.module.groups,
                    self.module.dilation,
                )
            if cfg.backend == "aimc" and cfg.adc_bits is not None:
                raise NotImplementedError(
                    "tile-faithful ConvTranspose2d ADC mapping is not implemented"
                )
            fused_cubic = (
                cfg.backend == "aimc"
                and cfg.fast_ops
                and not cfg.compensate
                and not self._has_code_faults()
            )
            if cfg.backend == "aimc" and (cfg.compensate or self._has_code_faults()):
                xq = (
                    fused_fake_quant(x, cfg.input_bits)
                    if cfg.fast_ops
                    else fake_quantize(x, cfg.input_bits)
                )
            elif fused_cubic:
                xq = fused_fake_quant_cubic(
                    x,
                    cfg.input_bits,
                    cfg.alpha,
                    cubic_granularity="channel",
                    channel_axis=1,
                )
            else:
                xq = fake_quantize(x, cfg.input_bits)
            xq = self._apply_aimc_code_faults(
                xq,
                cfg.input_bits,
                tag="input_codes",
                transient=True,
            )
            if cfg.backend == "aimc" and not cfg.compensate and not fused_cubic:
                xq = cubic_nonlinearity(
                    xq, alpha=cfg.alpha, granularity="channel", channel_axis=1
                )
            wq = fake_quantize(self.module.weight, cfg.weight_bits, per_channel_axis=1)
            wq = self._apply_aimc_code_faults(
                wq,
                cfg.weight_bits,
                tag="weight_codes",
                transient=False,
                per_channel_axis=1,
            )
            y = F.conv_transpose2d(
                xq,
                wq,
                self.module.bias,
                self.module.stride,
                self.module.padding,
                self.module.output_padding,
                self.module.groups,
                self.module.dilation,
            )
            return adc_fake_quantize(
                y, cfg.adc_bits, mode=cfg.adc_mode, clip=cfg.adc_clip, step=cfg.adc_step
            )
        return self.module(x)


class QATLoRALinear(nn.Module):
    """Low-rank weight adaptation inside the quantized hardware path."""

    def __init__(self, qat_layer: QATWrapper, rank: int, alpha: float):
        super().__init__()
        if not isinstance(qat_layer.module, nn.Linear):
            raise TypeError("QATLoRALinear requires a QAT-wrapped Linear module")
        if rank <= 0 or alpha <= 0.0:
            raise ValueError("LoRA rank and alpha must be positive")
        self.qat_layer = qat_layer
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        weight = qat_layer.module.weight
        adapter_dtype = (
            torch.float32
            if weight.dtype in {torch.float16, torch.bfloat16}
            else weight.dtype
        )
        self.lora_a = nn.Parameter(
            torch.empty(
                self.rank,
                weight.shape[1],
                device=weight.device,
                dtype=adapter_dtype,
            )
        )
        self.lora_b = nn.Parameter(
            torch.zeros(
                weight.shape[0],
                self.rank,
                device=weight.device,
                dtype=adapter_dtype,
            )
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.adapter_enabled = True

    def delta_weight(self) -> torch.Tensor:
        weight = self.qat_layer.module.weight
        return ((self.lora_b @ self.lora_a) * self.scaling).to(weight.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.adapter_enabled:
            return self.qat_layer(x)
        merged_weight = self.qat_layer.module.weight + self.delta_weight()
        return self.qat_layer.forward_linear(x, merged_weight)

    def merge(self) -> QATWrapper:
        with torch.no_grad():
            self.qat_layer.module.weight.add_(self.delta_weight())
        self.qat_layer.materialize_weight_clipping()
        return self.qat_layer


DEFAULT_QAT_TARGET_TYPES = (nn.Linear, nn.Conv2d)
LEGACY_QAT_TARGET_TYPES = (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)


def _matches_name_pattern(name: str, patterns: Iterable[str]) -> bool:
    return any(pattern and re.search(pattern, name) for pattern in patterns)


def wrap_qat_model(
    model: nn.Module,
    config: QATConfig,
    target_types: Iterable[type[nn.Module]] = DEFAULT_QAT_TARGET_TYPES,
    prefix: str = "",
    exclude_name_patterns: Iterable[str] = (),
    include_name_patterns: Iterable[str] = (),
) -> nn.Module:
    target_tuple = tuple(target_types)
    include_patterns = tuple(include_name_patterns)
    exclude_patterns = tuple(exclude_name_patterns)
    for name, child in list(model.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        if isinstance(child, QATWrapper):
            child.config = config
            continue
        is_included = not include_patterns or _matches_name_pattern(
            full_name, include_patterns
        )
        is_excluded = _matches_name_pattern(full_name, exclude_patterns)
        if isinstance(child, target_tuple) and is_included and not is_excluded:
            setattr(model, name, QATWrapper(child, config, layer_name=full_name))
        else:
            wrap_qat_model(
                child,
                config,
                target_tuple,
                full_name,
                exclude_name_patterns=exclude_patterns,
                include_name_patterns=include_patterns,
            )
    return model


def wrap_qat_lora_adapters(
    model: nn.Module,
    *,
    rank: int,
    alpha: float,
    prefix: str = "",
    include_name_patterns: Iterable[str] = (),
    exclude_name_patterns: Iterable[str] = (),
) -> int:
    """Replace selected QAT-wrapped Linear layers with merged-weight LoRA."""

    include_patterns = tuple(include_name_patterns)
    exclude_patterns = tuple(exclude_name_patterns)
    wrapped = 0
    for name, child in list(model.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        if isinstance(child, QATLoRALinear):
            continue
        is_included = not include_patterns or _matches_name_pattern(
            full_name, include_patterns
        )
        is_excluded = _matches_name_pattern(full_name, exclude_patterns)
        if (
            isinstance(child, QATWrapper)
            and isinstance(child.module, nn.Linear)
            and is_included
            and not is_excluded
        ):
            setattr(model, name, QATLoRALinear(child, rank=rank, alpha=alpha))
            wrapped += 1
        else:
            wrapped += wrap_qat_lora_adapters(
                child,
                rank=rank,
                alpha=alpha,
                prefix=full_name,
                include_name_patterns=include_patterns,
                exclude_name_patterns=exclude_patterns,
            )
    return wrapped


def merge_qat_lora_adapters(model: nn.Module) -> int:
    """Merge all low-rank updates and restore plain QAT wrappers in-place."""

    merged = 0
    for name, child in list(model.named_children()):
        if isinstance(child, QATLoRALinear):
            setattr(model, name, child.merge())
            merged += 1
        else:
            merged += merge_qat_lora_adapters(child)
    return merged


def set_qat_lora_enabled(model: nn.Module, enabled: bool) -> int:
    updated = 0
    for module in model.modules():
        if isinstance(module, QATLoRALinear):
            module.adapter_enabled = bool(enabled)
            updated += 1
    return updated


def unwrap_qat_model(model: nn.Module) -> nn.Module:
    """Restore wrapped operators for a full-precision adapted control."""

    for name, child in list(model.named_children()):
        if isinstance(child, QATLoRALinear):
            raise RuntimeError("merge QAT LoRA adapters before unwrapping the model")
        if isinstance(child, QATWrapper):
            setattr(model, name, child.module)
        else:
            unwrap_qat_model(child)
    return model


def set_qat_config(model: nn.Module, config: QATConfig) -> None:
    for module in model.modules():
        if isinstance(module, QATWrapper):
            module.config = config


def start_input_range_calibration(
    model: nn.Module,
    std_alpha: float,
    quantile: float = 1.0,
    max_samples: int = 262_144,
    *,
    preserve_input_range: bool = False,
    raoq_only: bool = False,
) -> int:
    calibrated = 0
    for module in model.modules():
        if not isinstance(module, QATWrapper):
            continue
        if module.config.linear_input_granularity != "static":
            continue
        if raoq_only and not module._uses_raoq_a_shift():
            continue
        module.start_input_range_calibration(
            std_alpha,
            quantile,
            max_samples,
            preserve_input_range=preserve_input_range,
        )
        calibrated += 1
    return calibrated


def finish_input_range_calibration(model: nn.Module, *, raoq_only: bool = False) -> int:
    calibrated = 0
    for module in model.modules():
        if not isinstance(module, QATWrapper):
            continue
        if module.config.linear_input_granularity != "static":
            continue
        if raoq_only and not module._uses_raoq_a_shift():
            continue
        module.finish_input_range_calibration()
        calibrated += 1
    return calibrated


def start_smoothquant_calibration(model: nn.Module) -> int:
    calibrated = 0
    for module in model.modules():
        if not isinstance(module, QATWrapper):
            continue
        if module.config.smoothquant_alpha is None:
            continue
        module.start_smoothquant_calibration()
        calibrated += 1
    return calibrated


def finish_smoothquant_calibration(model: nn.Module) -> int:
    calibrated = 0
    for module in model.modules():
        if not isinstance(module, QATWrapper):
            continue
        if module.config.smoothquant_alpha is None:
            continue
        module.finish_smoothquant_calibration()
        calibrated += 1
    return calibrated


def smoothquant_summaries(model: nn.Module) -> list[dict[str, float | str]]:
    rows = []
    for module in model.modules():
        if not isinstance(module, QATWrapper):
            continue
        if module.config.smoothquant_alpha is None:
            continue
        scale = module._smoothquant_scale.detach().float()
        rows.append(
            {
                "layer_name": module.layer_name,
                "scale_min": float(scale.min().item()),
                "scale_mean": float(scale.mean().item()),
                "scale_max": float(scale.max().item()),
            }
        )
    return rows


def input_range_summaries(model: nn.Module) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for module in model.modules():
        if not isinstance(module, QATWrapper):
            continue
        if module.config.linear_input_granularity != "static":
            continue
        row: dict[str, float | str] = {
            "layer_name": module.layer_name,
            "input_range": module.get_input_range(),
        }
        if module._uses_raoq_a_shift():
            minimum, maximum = module.get_raoq_a_shift_range()
            row.update(
                {
                    "raoq_a_shift_min": minimum,
                    "raoq_a_shift_max": maximum,
                }
            )
        rows.append(row)
    return rows


def enable_adc_observers(model: nn.Module, max_samples: int = 65_536) -> None:
    for module in model.modules():
        if isinstance(module, QATWrapper) and module.config.adc_bits is not None:
            module.enable_adc_observer(max_samples=max_samples)


def disable_adc_observers(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, QATWrapper):
            module.disable_adc_observer()


def reset_adc_observers(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, QATWrapper):
            module.reset_adc_observer()


def reset_hardware_random_states(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, QATWrapper):
            module.reset_hardware_random_state()


def adc_observer_summaries(
    model: nn.Module,
) -> list[dict[str, int | float | str | None]]:
    observers = []
    for module in model.modules():
        if not isinstance(module, QATWrapper):
            continue
        if module._adc_observer is not None:
            observers.append(module._adc_observer)
    summaries = [observer.summary() for observer in observers]
    if observers:
        aggregate = ADCObserver(
            "__aggregate__",
            adc_bits=observers[0].adc_bits,
            max_samples=max(observer.max_samples for observer in observers),
        )
        for observer in observers:
            aggregate.merge(observer)
        summaries.append(aggregate.summary())
    return summaries
