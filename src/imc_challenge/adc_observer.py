from __future__ import annotations

import math
from typing import Any

import torch


class ADCObserver:
    """Bounded streaming statistics for physical ADC conversion nodes."""

    def __init__(self, layer_name: str, adc_bits: int, max_samples: int = 65_536):
        if adc_bits <= 0:
            raise ValueError("adc_bits must be positive")
        if max_samples <= 0:
            raise ValueError("max_samples must be positive")
        self.layer_name = layer_name
        self.adc_bits = adc_bits
        self.max_samples = max_samples
        self._reservoir_generator = torch.Generator(device="cpu").manual_seed(0)
        self.reset()

    def reset(self) -> None:
        self.num_values = 0
        self.num_saturated = 0
        self.num_positive_saturated = 0
        self.num_negative_saturated = 0
        self.signal_squared_sum = 0.0
        self.error_squared_sum = 0.0
        self.error_sum = 0.0
        self.absolute_error_sum = 0.0
        self.normalized_error_sum = 0.0
        self.effective_step_sum = 0.0
        self.effective_step_values = 0
        self.qmin: int | None = None
        self.qmax: int | None = None
        self._code_histogram: torch.Tensor | None = None
        self._abs_reservoir = torch.empty(0, dtype=torch.float32)
        self._reservoir_seen = 0
        self._reservoir_generator.manual_seed(0)

    @property
    def retained_samples(self) -> int:
        return int(self._abs_reservoir.numel())

    @property
    def code_histogram(self) -> torch.Tensor:
        if self._code_histogram is None:
            return torch.empty(0, dtype=torch.int64)
        return self._code_histogram.clone()

    def _validate_codebook(self, qmin: int, qmax: int) -> None:
        expected_levels = 1 << self.adc_bits
        if qmax - qmin + 1 != expected_levels:
            raise ValueError(
                f"ADC codebook has {qmax - qmin + 1} levels, expected "
                f"{expected_levels} for {self.adc_bits} bits"
            )
        if self.qmin is None:
            self.qmin = qmin
            self.qmax = qmax
            self._code_histogram = torch.zeros(expected_levels, dtype=torch.int64)
        elif self.qmin != qmin or self.qmax != qmax:
            raise ValueError("ADC codebook changed while observer was active")

    def _merge_reservoir(
        self, representative_values: torch.Tensor, represented_count: int
    ) -> None:
        flat = representative_values.detach().abs().reshape(-1)
        if represented_count == 0 or flat.numel() == 0:
            return
        old_seen = self._reservoir_seen
        self._reservoir_seen += represented_count
        if (
            old_seen + represented_count <= self.max_samples
            and flat.numel() == represented_count
        ):
            self._abs_reservoir = torch.cat(
                (self._abs_reservoir, flat.to(device="cpu", dtype=torch.float32))
            )
            return

        target_new_float = (
            self.max_samples * represented_count / (old_seen + represented_count)
        )
        target_new = int(math.floor(target_new_float))
        if torch.rand((), generator=self._reservoir_generator).item() < (
            target_new_float - target_new
        ):
            target_new += 1
        target_new = min(target_new, self.max_samples)
        target_old = self.max_samples - target_new

        if self._abs_reservoir.numel() > target_old:
            old_indices = torch.randperm(
                self._abs_reservoir.numel(), generator=self._reservoir_generator
            )[:target_old]
            old_values = self._abs_reservoir[old_indices]
        else:
            old_values = self._abs_reservoir
            target_new = self.max_samples - old_values.numel()

        if target_new:
            new_indices = torch.randint(
                flat.numel(), (target_new,), generator=self._reservoir_generator
            ).to(flat.device)
            new_values = flat[new_indices].to(device="cpu", dtype=torch.float32)
            self._abs_reservoir = torch.cat((old_values, new_values))
        else:
            self._abs_reservoir = old_values

    def _update_reservoir(self, values: torch.Tensor) -> None:
        self._merge_reservoir(values, values.numel())

    def merge(self, other: "ADCObserver") -> None:
        if self.adc_bits != other.adc_bits:
            raise ValueError("cannot merge observers with different ADC precision")
        if other.qmin is None or other.qmax is None:
            return
        self._validate_codebook(other.qmin, other.qmax)
        assert self._code_histogram is not None
        assert other._code_histogram is not None
        self._code_histogram += other._code_histogram
        self.num_values += other.num_values
        self.num_saturated += other.num_saturated
        self.num_positive_saturated += other.num_positive_saturated
        self.num_negative_saturated += other.num_negative_saturated
        self.signal_squared_sum += other.signal_squared_sum
        self.error_squared_sum += other.error_squared_sum
        self.error_sum += other.error_sum
        self.absolute_error_sum += other.absolute_error_sum
        self.normalized_error_sum += other.normalized_error_sum
        self.effective_step_sum += other.effective_step_sum
        self.effective_step_values += other.effective_step_values
        self._merge_reservoir(other._abs_reservoir, other._reservoir_seen)

    def update(self, pre_adc: torch.Tensor, result: Any) -> None:
        value = result.value.detach()
        if value.shape != pre_adc.shape:
            raise ValueError("pre-ADC and quantized tensors must have the same shape")
        qmin = int(result.qmin)
        qmax = int(result.qmax)
        self._validate_codebook(qmin, qmax)

        codes = result.codes.detach().reshape(-1).to(torch.int64)
        histogram = torch.bincount(codes - qmin, minlength=qmax - qmin + 1).cpu()
        assert self._code_histogram is not None
        self._code_histogram += histogram

        pre = pre_adc.detach().to(torch.float64)
        quantized = value.to(torch.float64)
        saturated = result.saturated.detach().to(torch.bool)
        high = getattr(result, "high_saturated", None)
        low = getattr(result, "low_saturated", None)
        if high is None or low is None:
            high = saturated & (pre_adc.detach() >= 0)
            low = saturated & ~high

        count = pre.numel()
        self.num_values += count
        self.num_saturated += int(saturated.sum().item())
        self.num_positive_saturated += int(high.sum().item())
        self.num_negative_saturated += int(low.sum().item())
        self.signal_squared_sum += float(pre.square().sum().item())
        error = quantized - pre
        self.error_squared_sum += float(error.square().sum().item())
        self.error_sum += float(error.sum().item())
        self.absolute_error_sum += float(error.abs().sum().item())

        step = getattr(result, "effective_step", None)
        if step is None:
            step = getattr(result, "count_step")
        step_tensor = torch.as_tensor(
            step,
            device=pre.device,
            dtype=torch.float64,
        ).clamp_min(1e-12)
        self.normalized_error_sum += float((error / step_tensor).sum().item())
        self.effective_step_sum += float(step_tensor.mean().item()) * count
        self.effective_step_values += count
        self._update_reservoir(pre_adc)

    def _percentile(self, quantile: float) -> float:
        if not self.retained_samples:
            return float("nan")
        return float(torch.quantile(self._abs_reservoir, quantile).item())

    def summary(self) -> dict[str, int | float | str | None]:
        count = self.num_values
        signal = self.signal_squared_sum
        error = self.error_squared_sum
        if error == 0.0:
            sqnr_db = float("inf")
        elif signal == 0.0:
            sqnr_db = float("-inf")
        else:
            sqnr_db = 10.0 * math.log10(signal / error)
        if signal == 0.0:
            nmse = 0.0 if error == 0.0 else float("inf")
        else:
            nmse = error / signal
        used_codes = (
            int(torch.count_nonzero(self._code_histogram).item())
            if self._code_histogram is not None
            else 0
        )
        levels = 1 << self.adc_bits
        return {
            "layer_name": self.layer_name,
            "adc_bits": self.adc_bits,
            "qmin": self.qmin,
            "qmax": self.qmax,
            "effective_step": self.effective_step_sum / self.effective_step_values
            if self.effective_step_values
            else float("nan"),
            "num_values": count,
            "num_saturated": self.num_saturated,
            "saturation_ratio": self.num_saturated / count if count else 0.0,
            "positive_saturation_ratio": self.num_positive_saturated / count
            if count
            else 0.0,
            "negative_saturation_ratio": self.num_negative_saturated / count
            if count
            else 0.0,
            "code_utilization": used_codes / levels,
            "sqnr_db": sqnr_db,
            "nmse": nmse,
            "mean_error": self.error_sum / count if count else 0.0,
            "mean_abs_error": self.absolute_error_sum / count if count else 0.0,
            "mean_error_lsb": self.normalized_error_sum / count if count else 0.0,
            "p99_abs": self._percentile(0.99),
            "p999_abs": self._percentile(0.999),
            "p9999_abs": self._percentile(0.9999),
            "retained_samples": self.retained_samples,
        }
