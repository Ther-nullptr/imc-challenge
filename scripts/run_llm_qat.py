#!/usr/bin/env python
# ruff: noqa: E402
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
import gc
from itertools import islice
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import run_llm_ppl

from imc_challenge.instrumentation import coverage_profile
from imc_challenge.model_utils import resolve_device, resolve_path
from imc_challenge.qat import (
    DEFAULT_QAT_TARGET_TYPES,
    QATConfig,
    QATLoRALinear,
    QATWrapper,
    adc_observer_summaries,
    enable_adc_observers,
    finish_input_range_calibration,
    finish_smoothquant_calibration,
    input_range_summaries,
    merge_qat_lora_adapters,
    reset_hardware_random_states,
    set_qat_config,
    set_qat_lora_enabled,
    smoothquant_summaries,
    start_input_range_calibration,
    start_smoothquant_calibration,
    unwrap_qat_model,
    wrap_qat_lora_adapters,
    wrap_qat_model,
)
from imc_challenge.range_calibration import calibrate_model_gain_shifts
from imc_challenge.robust_loss import empirical_cvar, hardware_excess
from imc_challenge.trace import RunTrace


class TokenBlockDataset(Dataset):
    """Non-overlapping next-token targets with one-token context overlap."""

    def __init__(
        self,
        token_ids: list[int],
        *,
        sequence_length: int,
        pad_token_id: int,
    ):
        if sequence_length < 2:
            raise ValueError("sequence_length must be at least two")
        if len(token_ids) < 2:
            raise ValueError("at least two tokens are required")
        self.token_ids = token_ids
        self.sequence_length = sequence_length
        self.pad_token_id = pad_token_id
        stride = sequence_length - 1
        self.starts = list(range(0, len(token_ids) - 1, stride))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = self.starts[index]
        values = self.token_ids[start : start + self.sequence_length]
        valid = len(values)
        values = values + [self.pad_token_id] * (self.sequence_length - valid)
        mask = [1] * valid + [0] * (self.sequence_length - valid)
        return {
            "input_ids": torch.tensor(values, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Full-coverage low-bit ADC QAT for causal language models."
    )
    parser.add_argument("--model-path", default="~/models/TinyLlama_v1.1")
    parser.add_argument("--train-text-file", default="data/llm/wikitext2_train.txt")
    parser.add_argument(
        "--validation-text-file", default="data/llm/wikitext2_validation.txt"
    )
    parser.add_argument("--test-text-file", default="data/llm/wikitext2_test.txt")
    parser.add_argument("--formal-full-data", action="store_true")
    parser.add_argument("--max-train-tokens", type=int, default=4096)
    parser.add_argument("--max-eval-tokens", type=int, default=2048)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--include-layer-patterns", default="")
    parser.add_argument("--exclude-layer-patterns", default="")
    parser.add_argument(
        "--aimc-datapath",
        choices=["generic_tile", "jia_bpbs"],
        default="generic_tile",
    )
    parser.add_argument(
        "--generic-implementation",
        choices=["reference", "vectorized", "auto"],
        default="auto",
    )
    parser.add_argument("--generic-max-partial-elements", type=int, default=33_554_432)
    parser.add_argument("--activation-bits", type=int, default=8)
    parser.add_argument("--weight-bits", type=int, default=8)
    parser.add_argument(
        "--linear-input-granularity",
        choices=["tensor", "row", "static"],
        default="row",
        help="Choose dynamic tensor/row scaling or a calibrated static layer range.",
    )
    parser.add_argument("--input-range-calibration-batches", type=int, default=4)
    parser.add_argument("--input-range-std-alpha", type=float, default=18.0)
    parser.add_argument("--input-range-calibration-quantile", type=float, default=1.0)
    parser.add_argument(
        "--raoq-a-shift",
        action="store_true",
        help="Use the RAOQ unsigned activation shift with post-ADC correction.",
    )
    parser.add_argument(
        "--raoq-a-shift-layer-patterns",
        default="",
        help="Comma-separated regexes selecting Linear inputs for RAOQ A-shift.",
    )
    parser.add_argument("--adc-bits", type=int, default=6)
    parser.add_argument("--adc-mode", choices=["dynamic", "fixed"], default="fixed")
    parser.add_argument("--adc-clip", type=float, default=4.0)
    parser.add_argument("--adc-step", type=float, default=None)
    parser.add_argument(
        "--adc-range-model",
        choices=["absolute", "mapped"],
        default="absolute",
        help="Use an absolute range or a DAC/weight-mapping normalized range.",
    )
    parser.add_argument("--tile-rows", type=int, default=128)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument(
        "--cubic-granularity", choices=["tensor", "channel"], default="channel"
    )
    parser.add_argument("--channel-axis", type=int, default=-1)
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--ir-drop", type=float, default=0.0)
    parser.add_argument("--weight-programming-noise-std", type=float, default=0.0)
    parser.add_argument(
        "--weight-programming-noise-granularity",
        choices=["channel", "row_tile"],
        default="channel",
    )
    parser.add_argument("--weight-clip-sigma", type=float, default=0.0)
    parser.add_argument("--smoothquant-alpha", type=float, default=None)
    parser.add_argument("--smoothquant-calibration-batches", type=int, default=4)
    parser.add_argument(
        "--bpbs-implementation",
        choices=["reference", "vectorized"],
        default="vectorized",
    )
    parser.add_argument("--bpbs-full-scale-rows", type=int, default=None)
    parser.add_argument("--bpbs-max-plane-elements", type=int, default=33_554_432)
    parser.add_argument("--adc-gain-mismatch-std", type=float, default=0.0)
    parser.add_argument("--adc-offset-mismatch-std-lsb", type=float, default=0.0)
    parser.add_argument("--adc-inl-std-lsb", type=float, default=0.0)
    parser.add_argument(
        "--adc-mismatch-sharing", choices=["layer", "row_tile"], default="layer"
    )
    parser.add_argument("--adc-read-noise-std-lsb", type=float, default=0.0)
    parser.add_argument("--hardware-states-per-batch", type=int, default=1)
    parser.add_argument("--static-hardware-seeds", default="")
    parser.add_argument("--cvar-weight", type=float, default=0.1)
    parser.add_argument("--cvar-tau", type=float, default=0.9)
    parser.add_argument("--task-loss-weight", type=float, default=1.0)
    parser.add_argument("--clean-quant-weight", type=float, default=0.0)
    parser.add_argument("--teacher-kl-weight", type=float, default=0.0)
    parser.add_argument("--base-preservation-kl-weight", type=float, default=0.0)
    parser.add_argument(
        "--teacher-mode",
        choices=["adapted_clean", "base_full_precision"],
        default="base_full_precision",
    )
    parser.add_argument("--teacher-temperature", type=float, default=1.0)
    parser.add_argument("--calibrate-adc-gain-shifts", action="store_true")
    parser.add_argument("--adc-gain-shift-candidates", default="-2,-1,0,1,2")
    parser.add_argument("--range-calibration-batches", type=int, default=1)
    parser.add_argument("--range-saturation-weight", type=float, default=1.0)
    parser.add_argument("--range-reconstruction-weight", type=float, default=0.0)
    parser.add_argument("--range-cost-weight", type=float, default=0.0)
    parser.add_argument("--range-observer-max-samples", type=int, default=4096)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--trim-fraction", type=float, default=0.01)
    parser.add_argument("--outlier-iqr-multiplier", type=float, default=3.0)
    parser.add_argument("--record-adc-metrics", action="store_true")
    parser.add_argument("--adc-observer-max-samples", type=int, default=65_536)
    parser.add_argument(
        "--model-dtype",
        choices=["bfloat16", "float16", "float32"],
        default="bfloat16",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", default="results/runs")
    parser.add_argument("--save-merged-checkpoint", action="store_true")
    return parser


def parse_patterns(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def parse_int_list(value: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in value.split(",") if part.strip())


def qat_lora_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    state = {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if name.endswith("lora_a") or name.endswith("lora_b")
    }
    state.update(
        {
            name: buffer.detach().cpu().clone()
            for name, buffer in model.named_buffers()
            if (
                name.endswith("_input_range")
                or name.endswith("_raoq_a_shift_min")
                or name.endswith("_raoq_a_shift_max")
            )
            and torch.isfinite(buffer).all()
        }
    )
    ready_prefixes = {
        name.removesuffix("._smoothquant_ready")
        for name, buffer in model.named_buffers()
        if name.endswith("_smoothquant_ready") and bool(buffer.item())
    }
    state.update(
        {
            name: buffer.detach().cpu().clone()
            for name, buffer in model.named_buffers()
            if any(
                name == f"{prefix}._smoothquant_scale"
                or name == f"{prefix}._smoothquant_ready"
                for prefix in ready_prefixes
            )
        }
    )
    return state


def load_qat_lora_state_dict(
    model: torch.nn.Module, state: dict[str, torch.Tensor]
) -> None:
    parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if name.endswith("lora_a") or name.endswith("lora_b")
    }
    state_parameter_keys = {
        name for name in state if name.endswith("lora_a") or name.endswith("lora_b")
    }
    buffers = dict(model.named_buffers())
    state_buffer_keys = {
        name
        for name in state
        if name.endswith("_input_range")
        or name.endswith("_raoq_a_shift_min")
        or name.endswith("_raoq_a_shift_max")
        or name.endswith("_smoothquant_scale")
        or name.endswith("_smoothquant_ready")
    }
    static_buffer_keys = {
        f"{name}._input_range" if name else "_input_range"
        for name, module in model.named_modules()
        if isinstance(module, QATWrapper)
        and module.config.linear_input_granularity == "static"
    }
    smoothquant_buffer_keys = {
        f"{name}.{suffix}" if name else suffix
        for name, module in model.named_modules()
        if isinstance(module, QATWrapper)
        and module.config.smoothquant_alpha is not None
        for suffix in ("_smoothquant_scale", "_smoothquant_ready")
    }
    raoq_buffer_keys = {
        f"{name}.{suffix}" if name else suffix
        for name, module in model.named_modules()
        if isinstance(module, QATWrapper)
        and module.config.linear_input_granularity == "static"
        and module._uses_raoq_a_shift()
        for suffix in ("_raoq_a_shift_min", "_raoq_a_shift_max")
    }
    unexpected = sorted(state.keys() - parameters.keys() - buffers.keys())
    missing_parameters = sorted(parameters.keys() - state_parameter_keys)
    missing_ranges = sorted(static_buffer_keys - state_buffer_keys)
    missing_raoq = sorted(raoq_buffer_keys - state_buffer_keys)
    missing_smoothquant = sorted(smoothquant_buffer_keys - state_buffer_keys)
    if (
        unexpected
        or missing_parameters
        or missing_ranges
        or missing_raoq
        or missing_smoothquant
    ):
        raise ValueError(
            "adapter state mismatch: "
            f"missing_parameters={missing_parameters}, "
            f"missing_input_ranges={missing_ranges}, unexpected={unexpected}"
            f", missing_raoq={missing_raoq}, missing_smoothquant={missing_smoothquant}"
        )
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(
                state[name].to(device=parameter.device, dtype=parameter.dtype)
            )
        for name in state_buffer_keys:
            buffer = buffers[name]
            buffer.copy_(state[name].to(device=buffer.device, dtype=buffer.dtype))


def validate_data_protocol(args: argparse.Namespace) -> str:
    if args.formal_full_data and (
        args.max_train_tokens > 0 or args.max_eval_tokens > 0
    ):
        raise ValueError(
            "--formal-full-data requires --max-train-tokens 0 and --max-eval-tokens 0"
        )
    return "formal_full" if args.formal_full_data else "pilot_or_diagnostic"


def build_qat_config(args: argparse.Namespace) -> QATConfig:
    config = QATConfig(
        input_bits=args.activation_bits,
        weight_bits=args.weight_bits,
        linear_input_granularity=args.linear_input_granularity,
        raoq_a_shift=args.raoq_a_shift,
        raoq_a_shift_patterns=parse_patterns(args.raoq_a_shift_layer_patterns),
        adc_bits=args.adc_bits,
        adc_mode=args.adc_mode,
        adc_clip=args.adc_clip,
        adc_step=args.adc_step,
        adc_range_model=args.adc_range_model,
        backend="aimc",
        aimc_datapath=args.aimc_datapath,
        generic_implementation=args.generic_implementation,
        generic_max_partial_elements=args.generic_max_partial_elements,
        tile_rows=args.tile_rows,
        alpha=args.alpha,
        cubic_granularity=args.cubic_granularity,
        channel_axis=args.channel_axis,
        noise_std=args.noise_std,
        ir_drop=args.ir_drop,
        weight_programming_noise_std=args.weight_programming_noise_std,
        weight_programming_noise_granularity=(
            args.weight_programming_noise_granularity
        ),
        weight_clip_sigma=args.weight_clip_sigma,
        smoothquant_alpha=args.smoothquant_alpha,
        bpbs_implementation=args.bpbs_implementation,
        bpbs_full_scale_rows=args.bpbs_full_scale_rows,
        bpbs_max_plane_elements=args.bpbs_max_plane_elements,
        adc_gain_mismatch_std=args.adc_gain_mismatch_std,
        adc_offset_mismatch_std_lsb=args.adc_offset_mismatch_std_lsb,
        adc_inl_std_lsb=args.adc_inl_std_lsb,
        adc_mismatch_sharing=args.adc_mismatch_sharing,
        adc_read_noise_std_lsb=args.adc_read_noise_std_lsb,
        seed=args.seed,
    )
    if config.aimc_datapath == "generic_tile":
        if config.generic_max_partial_elements <= 0:
            raise ValueError("generic-max-partial-elements must be positive")
        if config.weight_programming_noise_std < 0.0 or config.weight_clip_sigma < 0.0:
            raise ValueError("weight noise and clipping magnitudes must be nonnegative")
        if config.smoothquant_alpha is not None and not (
            0.0 <= config.smoothquant_alpha <= 1.0
        ):
            raise ValueError("smoothquant-alpha must be in [0, 1]")
        if config.adc_mode != "fixed":
            raise ValueError("deployable LLM QAT requires a fixed ADC codebook")
        if config.adc_clip is None and config.adc_step is None:
            raise ValueError("fixed ADC QAT requires adc_clip or adc_step")
        if config.adc_range_model == "mapped":
            if config.linear_input_granularity != "static":
                raise ValueError("mapped ADC ranges require a static input range")
            if config.adc_step is not None or config.adc_clip is None:
                raise ValueError(
                    "mapped ADC ranges use adc_clip as the normalized bound and "
                    "do not accept adc_step"
                )
    else:
        if config.adc_range_model != "absolute":
            raise ValueError("Jia BPBS does not use generic mapped ADC ranges")
        if config.weight_programming_noise_std:
            raise ValueError("Jia BPBS does not use NVM weight programming noise")
        if config.smoothquant_alpha is not None:
            raise ValueError("Jia BPBS case study does not use SmoothQuant mapping")
        if config.alpha or config.noise_std or config.ir_drop or config.raoq_a_shift:
            raise ValueError(
                "Jia BPBS rejects generic cubic, read-noise, IR-drop and A-shift "
                "semantics"
            )
        config = replace(config, adc_mode="fixed", adc_clip=None, adc_step=None)
    return config


def adc_semantics(config: QATConfig) -> str:
    if config.aimc_datapath == "jia_bpbs":
        return "bpbs_unsigned_count"
    if config.adc_range_model == "mapped":
        return "generic_mapped_partial_sum"
    return "generic_signed_partial_sum"


def clean_qat_config(hardware: QATConfig) -> QATConfig:
    return replace(
        hardware,
        backend="fake",
        adc_bits=None,
        alpha=0.0,
        noise_std=0.0,
        ir_drop=0.0,
        weight_programming_noise_std=0.0,
        adc_gain_mismatch_std=0.0,
        adc_offset_mismatch_std_lsb=0.0,
        adc_inl_std_lsb=0.0,
        adc_read_noise_std_lsb=0.0,
    )


def full_precision_qat_config(hardware: QATConfig) -> QATConfig:
    return replace(
        hardware,
        backend="float",
        adc_bits=None,
        alpha=0.0,
        noise_std=0.0,
        ir_drop=0.0,
        weight_programming_noise_std=0.0,
        adc_gain_mismatch_std=0.0,
        adc_offset_mismatch_std_lsb=0.0,
        adc_inl_std_lsb=0.0,
        adc_read_noise_std_lsb=0.0,
    )


def range_calibration_hardware_config(hardware: QATConfig) -> QATConfig:
    return replace(
        hardware,
        noise_std=0.0,
        adc_gain_mismatch_std=0.0,
        adc_offset_mismatch_std_lsb=0.0,
        adc_inl_std_lsb=0.0,
        adc_read_noise_std_lsb=0.0,
    )


def build_hardware_state_configs(
    primary: QATConfig,
    *,
    states_per_batch: int,
    hardware_seeds: tuple[int, ...],
    global_step: int,
) -> tuple[QATConfig, ...]:
    if states_per_batch <= 0:
        raise ValueError("states_per_batch must be positive")
    seeds = hardware_seeds or ((primary.seed if primary.seed is not None else 0),)
    states = tuple(
        replace(
            primary,
            seed=seeds[(global_step * states_per_batch + index) % len(seeds)],
        )
        for index in range(states_per_batch)
    )
    if any(state.adc_bits != primary.adc_bits for state in states):
        raise AssertionError("hardware-state sampling changed ADC precision")
    return states


def causal_token_losses(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if logits.ndim != 3 or input_ids.ndim != 2:
        raise ValueError("causal logits and input_ids must have rank three and two")
    if logits.shape[:2] != input_ids.shape:
        raise ValueError("logits and input_ids sequence shapes must match")
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    losses = F.cross_entropy(
        shift_logits.view(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        reduction="none",
    )
    if attention_mask is None:
        return losses
    valid = attention_mask[:, 1:].reshape(-1).bool()
    return losses[valid]


def causal_teacher_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    if student_logits.shape != teacher_logits.shape or student_logits.ndim != 3:
        raise ValueError("student and teacher logits must have equal rank-three shapes")
    if temperature <= 0.0:
        raise ValueError("teacher temperature must be positive")
    student_log_probs = F.log_softmax(
        student_logits[:, :-1].float() / temperature, dim=-1
    )
    teacher_log_probs = F.log_softmax(
        teacher_logits[:, :-1].detach().float() / temperature, dim=-1
    )
    token_kl = (teacher_log_probs.exp() * (teacher_log_probs - student_log_probs)).sum(
        dim=-1
    )
    if attention_mask is not None:
        token_kl = token_kl[attention_mask[:, 1:].bool()]
    if not token_kl.numel():
        raise ValueError("teacher KL has no valid prediction tokens")
    return token_kl.mean() * temperature**2


def compute_multi_state_token_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    primary_config: QATConfig,
    hardware_configs: tuple[QATConfig, ...],
    cvar_weight: float,
    cvar_tau: float,
    task_loss_weight: float = 1.0,
    clean_quant_weight: float = 0.0,
    teacher_kl_weight: float = 0.0,
    teacher_mode: str = "adapted_clean",
    teacher_temperature: float = 1.0,
    base_preservation_kl_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    if not hardware_configs:
        raise ValueError("at least one hardware state is required")
    loss_weights = (
        task_loss_weight,
        clean_quant_weight,
        cvar_weight,
        teacher_kl_weight,
        base_preservation_kl_weight,
    )
    if any(weight < 0.0 for weight in loss_weights):
        raise ValueError(
            "task, clean-quant, CVaR and teacher KL weights must be nonnegative"
        )
    if not any(loss_weights):
        raise ValueError("at least one training loss weight must be positive")
    if teacher_mode not in {"adapted_clean", "base_full_precision"}:
        raise ValueError(f"unsupported teacher mode: {teacher_mode}")
    if teacher_temperature <= 0.0:
        raise ValueError("teacher temperature must be positive")
    if any(config.adc_bits != primary_config.adc_bits for config in hardware_configs):
        raise ValueError("all hardware states must keep one ADC precision")

    cpu_rng_state = torch.get_rng_state()
    cuda_devices = {tensor.device for tensor in batch.values() if tensor.is_cuda}
    cuda_rng_states = {
        device: torch.cuda.get_rng_state(device) for device in cuda_devices
    }

    def restore_rng() -> None:
        torch.set_rng_state(cpu_rng_state)
        for device, state in cuda_rng_states.items():
            torch.cuda.set_rng_state(state, device)

    clean_logits = None
    clean_losses = None
    clean_quant_loss = None
    clean_quant_teacher_kl = None
    hardware_teacher_logits = None
    base_teacher_logits = None
    adapted_full_precision_logits = None
    try:
        if (
            clean_quant_weight
            or cvar_weight
            or (teacher_kl_weight and teacher_mode == "adapted_clean")
        ):
            set_qat_lora_enabled(model, True)
            set_qat_config(model, clean_qat_config(primary_config))
            restore_rng()
            if clean_quant_weight:
                clean_logits = model(**batch).logits
                clean_token_losses = causal_token_losses(
                    clean_logits, batch["input_ids"], batch.get("attention_mask")
                )
                clean_quant_loss = clean_token_losses.mean()
                if cvar_weight:
                    clean_losses = clean_token_losses
            else:
                with torch.no_grad():
                    clean_logits = model(**batch).logits
                if cvar_weight:
                    clean_losses = causal_token_losses(
                        clean_logits,
                        batch["input_ids"],
                        batch.get("attention_mask"),
                    )
            if teacher_kl_weight and teacher_mode == "adapted_clean":
                hardware_teacher_logits = clean_logits

        needs_base_teacher = base_preservation_kl_weight or (
            teacher_kl_weight and teacher_mode == "base_full_precision"
        )
        if needs_base_teacher:
            set_qat_lora_enabled(model, False)
            set_qat_config(model, full_precision_qat_config(primary_config))
            restore_rng()
            with torch.no_grad():
                base_teacher_logits = model(**batch).logits
            if teacher_kl_weight and teacher_mode == "base_full_precision":
                hardware_teacher_logits = base_teacher_logits

        if (
            clean_quant_weight
            and teacher_kl_weight
            and teacher_mode == "base_full_precision"
        ):
            if clean_logits is None or base_teacher_logits is None:
                raise RuntimeError("clean-quant KL requires clean and base logits")
            clean_quant_teacher_kl = causal_teacher_kl(
                clean_logits,
                base_teacher_logits,
                batch.get("attention_mask"),
                temperature=teacher_temperature,
            )

        if base_preservation_kl_weight:
            set_qat_lora_enabled(model, True)
            set_qat_config(model, full_precision_qat_config(primary_config))
            restore_rng()
            adapted_full_precision_logits = model(**batch).logits

        hardware_losses = []
        excess_losses = []
        teacher_kls = []
        for config in hardware_configs:
            set_qat_lora_enabled(model, True)
            set_qat_config(model, config)
            restore_rng()
            logits = model(**batch).logits
            token_losses = causal_token_losses(
                logits, batch["input_ids"], batch.get("attention_mask")
            )
            if not token_losses.numel():
                raise ValueError("training batch has no valid prediction tokens")
            hardware_losses.append(token_losses)
            if clean_losses is not None:
                excess_losses.append(hardware_excess(token_losses, clean_losses))
            if hardware_teacher_logits is not None and teacher_kl_weight:
                teacher_kls.append(
                    causal_teacher_kl(
                        logits,
                        hardware_teacher_logits,
                        batch.get("attention_mask"),
                        temperature=teacher_temperature,
                    )
                )

        all_hardware = torch.cat(hardware_losses)
        task_loss = all_hardware.mean()
        tail_loss = torch.zeros((), device=task_loss.device, dtype=task_loss.dtype)
        excess_mean = 0.0
        if excess_losses:
            all_excess = torch.cat(excess_losses)
            tail_loss = empirical_cvar(all_excess, tau=cvar_tau)
            excess_mean = float(all_excess.detach().mean().item())
        teacher_kl = torch.zeros((), device=task_loss.device, dtype=task_loss.dtype)
        if teacher_kls:
            teacher_kl = torch.stack(teacher_kls).mean()
        base_preservation_kl = torch.zeros(
            (), device=task_loss.device, dtype=task_loss.dtype
        )
        if adapted_full_precision_logits is not None:
            if base_teacher_logits is None:
                raise RuntimeError("base-preservation KL requires the original teacher")
            base_preservation_kl = causal_teacher_kl(
                adapted_full_precision_logits,
                base_teacher_logits,
                batch.get("attention_mask"),
                temperature=teacher_temperature,
            )
        clean_quant_objective = torch.zeros_like(task_loss)
        if clean_quant_loss is not None:
            clean_quant_objective = task_loss_weight * clean_quant_loss
        if clean_quant_teacher_kl is not None:
            clean_quant_objective = (
                clean_quant_objective + teacher_kl_weight * clean_quant_teacher_kl
            )
        loss = (
            task_loss_weight * task_loss
            + clean_quant_weight * clean_quant_objective
            + cvar_weight * tail_loss
            + teacher_kl_weight * teacher_kl
            + base_preservation_kl_weight * base_preservation_kl
        )
        return loss, {
            "hardware_token_count": int(all_hardware.numel()),
            "task_loss": float(task_loss.detach().item()),
            "task_loss_weight": float(task_loss_weight),
            "clean_quant_loss": (
                0.0
                if clean_quant_loss is None
                else float(clean_quant_loss.detach().item())
            ),
            "clean_quant_weight": float(clean_quant_weight),
            "clean_quant_teacher_kl": (
                0.0
                if clean_quant_teacher_kl is None
                else float(clean_quant_teacher_kl.detach().item())
            ),
            "hardware_excess_mean": excess_mean,
            "hardware_excess_cvar": float(tail_loss.detach().item()),
            "teacher_kl": float(teacher_kl.detach().item()),
            "base_preservation_kl": float(base_preservation_kl.detach().item()),
        }
    finally:
        set_qat_lora_enabled(model, True)
        set_qat_config(model, primary_config)


def tokenize_file(tokenizer, path: Path, max_tokens: int) -> list[int]:
    text = path.read_text(encoding="utf-8")
    token_ids = tokenizer(text, add_special_tokens=True, verbose=False)["input_ids"]
    if max_tokens > 0:
        token_ids = token_ids[:max_tokens]
    if len(token_ids) < 2:
        raise ValueError(f"{path} produced fewer than two tokens")
    return token_ids


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def autocast_context(device: torch.device, dtype: torch.dtype):
    if device.type == "cuda" and dtype in {torch.float16, torch.bfloat16}:
        return torch.autocast(device_type="cuda", dtype=dtype, cache_enabled=False)
    return nullcontext()


def ppl_control_deltas(
    *,
    hardware: dict[str, float | int | str],
    adapted_clean_quant: dict[str, float | int | str],
    adapted_full_precision: dict[str, float | int | str],
    base_full_precision: dict[str, float | int | str],
) -> dict[str, float]:
    hardware_nll = float(hardware["nll"])
    adapted_quant_nll = float(adapted_clean_quant["nll"])
    adapted_fp_nll = float(adapted_full_precision["nll"])
    base_fp_nll = float(base_full_precision["nll"])
    hardware_ppl = float(hardware["ppl"])
    adapted_quant_ppl = float(adapted_clean_quant["ppl"])
    adapted_fp_ppl = float(adapted_full_precision["ppl"])
    base_fp_ppl = float(base_full_precision["ppl"])
    return {
        "adc_nll_delta": hardware_nll - adapted_quant_nll,
        "weight_activation_quant_nll_delta": adapted_quant_nll - adapted_fp_nll,
        "adaptation_nll_delta": adapted_fp_nll - base_fp_nll,
        "adapted_full_precision_nll_delta": hardware_nll - adapted_fp_nll,
        "baseline_nll_delta": hardware_nll - base_fp_nll,
        "nll_delta": hardware_nll - base_fp_nll,
        "adc_ppl_ratio": hardware_ppl / adapted_quant_ppl,
        "adapted_full_precision_ppl_ratio": hardware_ppl / adapted_fp_ppl,
        "ppl_ratio": hardware_ppl / base_fp_ppl,
    }


def main() -> None:
    args = build_argparser().parse_args()
    data_protocol = validate_data_protocol(args)
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive")
    if args.gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    model_path = resolve_path(args.model_path)
    paths = {
        "train": resolve_path(args.train_text_file),
        "validation": resolve_path(args.validation_text_file),
        "test": resolve_path(args.test_text_file),
    }
    for split, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{split} text file not found: {path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    if pad_token_id is None:
        raise ValueError("tokenizer needs a pad or EOS token")
    train_ids = tokenize_file(tokenizer, paths["train"], args.max_train_tokens)
    validation_ids = tokenize_file(tokenizer, paths["validation"], args.max_eval_tokens)
    test_ids = tokenize_file(tokenizer, paths["test"], args.max_eval_tokens)
    train_dataset = TokenBlockDataset(
        train_ids,
        sequence_length=args.sequence_length,
        pad_token_id=pad_token_id,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        generator=generator,
    )

    primary_config = build_qat_config(args)
    model_dtype = resolve_dtype(args.model_dtype, device)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=model_dtype,
    ).to(device)
    model.config.use_cache = False
    include_patterns = parse_patterns(args.include_layer_patterns)
    exclude_patterns = parse_patterns(args.exclude_layer_patterns)
    wrap_qat_model(
        model,
        primary_config,
        include_name_patterns=include_patterns,
        exclude_name_patterns=exclude_patterns,
    )
    smoothquant_rows = []
    if primary_config.smoothquant_alpha is not None:
        if args.smoothquant_calibration_batches <= 0:
            raise ValueError("smoothquant-calibration-batches must be positive")
        smoothquant_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        start_smoothquant_calibration(model)
        smoothquant_calibration_config = clean_qat_config(
            replace(primary_config, linear_input_granularity="row")
        )
        set_qat_config(model, smoothquant_calibration_config)
        model.eval()
        with torch.no_grad():
            for calibration_batch in islice(
                smoothquant_loader, args.smoothquant_calibration_batches
            ):
                calibration_batch = {
                    key: value.to(device, non_blocking=True)
                    for key, value in calibration_batch.items()
                }
                with autocast_context(device, model_dtype):
                    model(**calibration_batch)
        finish_smoothquant_calibration(model)
        smoothquant_rows = smoothquant_summaries(model)
        set_qat_config(model, primary_config)
        reset_hardware_random_states(model)
    input_range_rows = []
    if primary_config.linear_input_granularity == "static":
        if args.input_range_calibration_batches <= 0:
            raise ValueError("input-range-calibration-batches must be positive")
        if args.input_range_std_alpha <= 0.0:
            raise ValueError("input-range-std-alpha must be positive")
        if not 0.0 < args.input_range_calibration_quantile <= 1.0:
            raise ValueError("input-range-calibration-quantile must be in (0, 1]")
        input_range_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        start_input_range_calibration(
            model,
            args.input_range_std_alpha,
            args.input_range_calibration_quantile,
        )
        set_qat_config(model, clean_qat_config(primary_config))
        model.eval()
        with torch.no_grad():
            for calibration_batch in islice(
                input_range_loader, args.input_range_calibration_batches
            ):
                calibration_batch = {
                    key: value.to(device, non_blocking=True)
                    for key, value in calibration_batch.items()
                }
                with autocast_context(device, model_dtype):
                    model(**calibration_batch)
        finish_input_range_calibration(model)
        input_range_rows = input_range_summaries(model)
        set_qat_config(model, primary_config)
        reset_hardware_random_states(model)
    range_calibration_rows = []
    if args.calibrate_adc_gain_shifts:
        if args.range_calibration_batches <= 0:
            raise ValueError("range-calibration-batches must be positive")
        if (
            args.range_saturation_weight < 0.0
            or args.range_reconstruction_weight < 0.0
            or args.range_cost_weight < 0.0
        ):
            raise ValueError("range calibration penalty weights must be nonnegative")
        calibration_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

        def calibration_loss(active_model, calibration_batch):
            calibration_batch = {
                key: value.to(device, non_blocking=True)
                for key, value in calibration_batch.items()
            }
            with autocast_context(device, model_dtype):
                logits = active_model(**calibration_batch).logits
                return causal_token_losses(
                    logits,
                    calibration_batch["input_ids"],
                    calibration_batch.get("attention_mask"),
                ).mean()

        range_calibration_rows = calibrate_model_gain_shifts(
            model,
            islice(calibration_loader, args.range_calibration_batches),
            loss_closure=calibration_loss,
            clean_config=clean_qat_config(primary_config),
            hardware_config=range_calibration_hardware_config(primary_config),
            gain_shifts=parse_int_list(args.adc_gain_shift_candidates),
            saturation_weight=args.range_saturation_weight,
            reconstruction_weight=args.range_reconstruction_weight,
            cost_weight=args.range_cost_weight,
            observer_max_samples=args.range_observer_max_samples,
        )
        set_qat_config(model, primary_config)
        reset_hardware_random_states(model)
    for parameter in model.parameters():
        parameter.requires_grad = False
    adapter_count = wrap_qat_lora_adapters(
        model,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        include_name_patterns=include_patterns,
        exclude_name_patterns=exclude_patterns,
    )
    if not adapter_count:
        raise ValueError("no QAT-wrapped Linear layer was selected for adaptation")
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    trainable_parameters = sum(parameter.numel() for parameter in trainable)
    optimizer = torch.optim.AdamW(
        trainable,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    hardware_seeds = parse_int_list(args.static_hardware_seeds)

    trace = RunTrace.create(
        args.results_dir,
        "llm-qat-aimc",
        vars(args)
        | {
            "data_protocol": data_protocol,
            "device_resolved": str(device),
            "model_path_resolved": str(model_path),
            "ppl_protocol": run_llm_ppl.PPL_PROTOCOL,
            "adc_semantics": adc_semantics(primary_config),
            "effective_hardware_config": asdict(primary_config),
            "adapter_semantics": "merged_weight_inside_qat_path",
            "adapter_count": adapter_count,
            "trainable_parameters": trainable_parameters,
        },
    )
    for split, path in paths.items():
        trace.write_dataset_manifest(
            f"llm-{split}", path.parent, [{"path": str(path), "label": 0}]
        )
    if input_range_rows:
        trace.write_csv("input_ranges.csv", input_range_rows)
    if smoothquant_rows:
        trace.write_csv("smoothquant_scales.csv", smoothquant_rows)
    if range_calibration_rows:
        trace.write_csv("range_calibration.csv", range_calibration_rows)
        trace.write_json(
            "adc_gain_shifts.json",
            {
                str(row["layer_name"]): int(row["gain_shift"])
                for row in range_calibration_rows
                if row["selected"]
            },
        )

    validation_tensor = torch.tensor(
        validation_ids, dtype=torch.long, device=device
    ).unsqueeze(0)
    training_rows = []
    validation_rows = []
    selected_adapter_state = None
    selected_validation_nll = float("inf")
    selected_epoch = -1
    global_step = 0
    optimizer_step = 0
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        model.train()
        for batch_index, batch in enumerate(train_loader):
            batch = {
                key: value.to(device, non_blocking=True) for key, value in batch.items()
            }
            states = build_hardware_state_configs(
                primary_config,
                states_per_batch=args.hardware_states_per_batch,
                hardware_seeds=hardware_seeds,
                global_step=global_step,
            )
            with autocast_context(device, model_dtype):
                loss, diagnostics = compute_multi_state_token_loss(
                    model,
                    batch,
                    primary_config=primary_config,
                    hardware_configs=states,
                    task_loss_weight=args.task_loss_weight,
                    clean_quant_weight=args.clean_quant_weight,
                    cvar_weight=args.cvar_weight,
                    cvar_tau=args.cvar_tau,
                    teacher_kl_weight=args.teacher_kl_weight,
                    teacher_mode=args.teacher_mode,
                    teacher_temperature=args.teacher_temperature,
                    base_preservation_kl_weight=args.base_preservation_kl_weight,
                )
                scaled_loss = loss / args.gradient_accumulation_steps
            scaled_loss.backward()
            should_step = (
                batch_index + 1
            ) % args.gradient_accumulation_steps == 0 or batch_index + 1 == len(
                train_loader
            )
            if should_step:
                if args.max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_step += 1
            training_rows.append(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "optimizer_step": optimizer_step,
                    "loss": float(loss.detach().item()),
                    **diagnostics,
                }
            )
            global_step += 1
        set_qat_config(model, primary_config)
        reset_hardware_random_states(model)
        validation_metrics, validation_chunks = run_llm_ppl.perplexity(
            model,
            validation_tensor,
            args.chunk_size,
            trim_fraction=args.trim_fraction,
            outlier_iqr_multiplier=args.outlier_iqr_multiplier,
        )
        run_llm_ppl.write_chunk_metrics(
            trace.run_dir,
            validation_chunks,
            filename=f"validation_epoch_{epoch}_chunk_metrics.csv",
        )
        validation_rows.append({"epoch": epoch, **validation_metrics})
        validation_nll = float(validation_metrics["nll"])
        if math.isfinite(validation_nll) and validation_nll < selected_validation_nll:
            selected_adapter_state = qat_lora_state_dict(model)
            selected_validation_nll = validation_nll
            selected_epoch = epoch
    trace.write_csv("training_metrics.csv", training_rows)
    trace.write_csv("validation_metrics.csv", validation_rows)

    selection_status = "best_finite_validation_nll"
    if selected_adapter_state is None:
        selected_adapter_state = qat_lora_state_dict(model)
        selected_epoch = args.epochs - 1
        selection_status = "fallback_last_epoch_nonfinite_validation"
    load_qat_lora_state_dict(model, selected_adapter_state)
    adapter_state = qat_lora_state_dict(model)
    torch.save(adapter_state, trace.run_dir / "adapter_state.pt")
    merged_count = merge_qat_lora_adapters(model)
    if merged_count != adapter_count or any(
        isinstance(module, QATLoRALinear) for module in model.modules()
    ):
        raise RuntimeError("not all QAT LoRA adapters were merged")
    set_qat_config(model, primary_config)
    reset_hardware_random_states(model)
    trace.write_json(
        "adapter_summary.json",
        {
            "adapter_count": adapter_count,
            "merged_count": merged_count,
            "trainable_parameters": trainable_parameters,
            "digital_adapter_modules_after_merge": 0,
            "selected_epoch": selected_epoch,
            "selection_status": selection_status,
            "selected_validation_nll": selected_validation_nll,
        },
    )

    test_tensor = torch.tensor(test_ids, dtype=torch.long, device=device).unsqueeze(0)
    profile_length = min(test_tensor.shape[1], 8)
    coverage_details = coverage_profile(
        model,
        example_args=(test_tensor[:, :profile_length],),
        wrapper_types=(QATWrapper,),
        target_types=DEFAULT_QAT_TARGET_TYPES,
    )
    reset_hardware_random_states(model)
    coverage = {
        key: value for key, value in coverage_details.items() if key != "layers"
    }
    trace.write_csv("coverage_layers.csv", coverage_details["layers"])
    trace.write_json("coverage_summary.json", coverage)
    if args.record_adc_metrics:
        enable_adc_observers(model, max_samples=args.adc_observer_max_samples)
    hardware_metrics, hardware_chunks = run_llm_ppl.perplexity(
        model,
        test_tensor,
        args.chunk_size,
        trim_fraction=args.trim_fraction,
        outlier_iqr_multiplier=args.outlier_iqr_multiplier,
    )
    run_llm_ppl.write_chunk_metrics(
        trace.run_dir, hardware_chunks, filename="hardware_chunk_metrics.csv"
    )
    if args.record_adc_metrics:
        trace.write_csv("adc_layer_metrics.csv", adc_observer_summaries(model))
    if args.save_merged_checkpoint:
        torch.save(model.state_dict(), trace.run_dir / "merged_model_state.pt")

    set_qat_config(model, clean_qat_config(primary_config))
    reset_hardware_random_states(model)
    adapted_clean_quant_metrics, adapted_clean_quant_chunks = run_llm_ppl.perplexity(
        model,
        test_tensor,
        args.chunk_size,
        trim_fraction=args.trim_fraction,
        outlier_iqr_multiplier=args.outlier_iqr_multiplier,
    )
    run_llm_ppl.write_chunk_metrics(
        trace.run_dir,
        adapted_clean_quant_chunks,
        filename="adapted_clean_quant_chunk_metrics.csv",
    )

    unwrap_qat_model(model)
    adapted_full_precision_metrics, adapted_full_precision_chunks = (
        run_llm_ppl.perplexity(
            model,
            test_tensor,
            args.chunk_size,
            trim_fraction=args.trim_fraction,
            outlier_iqr_multiplier=args.outlier_iqr_multiplier,
        )
    )
    run_llm_ppl.write_chunk_metrics(
        trace.run_dir,
        adapted_full_precision_chunks,
        filename="adapted_full_precision_chunk_metrics.csv",
    )

    del optimizer, trainable, model, validation_tensor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    clean_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=model_dtype,
    ).to(device)
    clean_metrics, clean_chunks = run_llm_ppl.perplexity(
        clean_model,
        test_tensor,
        args.chunk_size,
        trim_fraction=args.trim_fraction,
        outlier_iqr_multiplier=args.outlier_iqr_multiplier,
    )
    run_llm_ppl.write_chunk_metrics(
        trace.run_dir, clean_chunks, filename="clean_chunk_metrics.csv"
    )
    run_llm_ppl.write_chunk_metrics(
        trace.run_dir,
        clean_chunks,
        filename="base_full_precision_chunk_metrics.csv",
    )
    control_deltas = ppl_control_deltas(
        hardware=hardware_metrics,
        adapted_clean_quant=adapted_clean_quant_metrics,
        adapted_full_precision=adapted_full_precision_metrics,
        base_full_precision=clean_metrics,
    )
    trace.append_metric(
        {
            "epoch": args.epochs - 1,
            "train_tokens": len(train_ids) - 1,
            "validation_tokens": len(validation_ids) - 1,
            "test_tokens_loaded": len(test_ids) - 1,
            "adapter_count": adapter_count,
            "adapters_merged": True,
            "ppl_protocol": run_llm_ppl.PPL_PROTOCOL,
            "selected_epoch": selected_epoch,
            "selection_status": selection_status,
            "selected_validation_nll": selected_validation_nll,
            **coverage,
            **{f"hardware_{key}": value for key, value in hardware_metrics.items()},
            **{
                f"adapted_clean_quant_{key}": value
                for key, value in adapted_clean_quant_metrics.items()
            },
            **{
                f"adapted_full_precision_{key}": value
                for key, value in adapted_full_precision_metrics.items()
            },
            **{
                f"base_full_precision_{key}": value
                for key, value in clean_metrics.items()
            },
            **{f"clean_{key}": value for key, value in clean_metrics.items()},
            **control_deltas,
        }
    )
    trace.finalize()
    print(
        {
            "run_dir": str(trace.run_dir),
            "hardware_ppl": hardware_metrics["ppl"],
            "adapted_clean_quant_ppl": adapted_clean_quant_metrics["ppl"],
            "adapted_full_precision_ppl": adapted_full_precision_metrics["ppl"],
            "base_full_precision_ppl": clean_metrics["ppl"],
            **control_deltas,
            "wrapped_mac_ratio": coverage["wrapped_mac_ratio"],
        }
    )


if __name__ == "__main__":
    main()
