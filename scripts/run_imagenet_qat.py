#!/usr/bin/env python
# ruff: noqa: E402
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from itertools import islice
import math
import sys
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from imc_challenge.datasets import ImageNetTxtDataset, sample_records, select_subset
from imc_challenge.evaluation import evaluate_classifier
from imc_challenge.instrumentation import coverage_profile
from imc_challenge.model_utils import resolve_device, resolve_path
from imc_challenge.qat import (
    DEFAULT_QAT_TARGET_TYPES,
    QATConfig,
    QATWrapper,
    activation_quantizer_contract,
    adc_observer_summaries,
    disable_adc_observers,
    enable_adc_observers,
    finish_input_range_calibration,
    input_range_summaries,
    mark_boundary_layers_digital,
    reset_hardware_random_states,
    set_qat_config,
    start_input_range_calibration,
    validate_lsq_weight_scale_checkpoint,
    wrap_qat_model,
)
from imc_challenge.range_calibration import calibrate_model_gain_shifts
from imc_challenge.robust_loss import empirical_cvar, hardware_excess
from imc_challenge.trace import RunTrace, sha256_file


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ImageNet PTQ/QAT with CIM simulation backends."
    )
    parser.add_argument("--model-path", default="~/models/deit-tiny-patch16-224")
    parser.add_argument("--initial-model-state", type=Path, default=None)
    parser.add_argument("--method-id", default="unspecified")
    parser.add_argument("--train-root", default="/data/ImageNet/train")
    parser.add_argument("--train-label-file", default="/data/ImageNet/train.txt")
    parser.add_argument("--val-root", default="/data/ImageNet/ILSVRC2012_img_val")
    parser.add_argument("--val-label-file", default="/data/ImageNet/val.txt")
    parser.add_argument(
        "--init", choices=["pretrained", "random"], default="pretrained"
    )
    parser.add_argument(
        "--mode", choices=["ptq_eval", "qat_finetune"], default="ptq_eval"
    )
    parser.add_argument(
        "--backend", choices=["float", "fake", "aimc", "dimc"], default="aimc"
    )
    parser.add_argument(
        "--aimc-datapath",
        choices=["generic_tile", "jia_bpbs"],
        default="generic_tile",
        help="Generic multi-bit tile abstraction or Jia-style AND/BPBS bit-plane dataflow.",
    )
    parser.add_argument(
        "--generic-implementation",
        choices=["reference", "vectorized", "auto"],
        default="auto",
    )
    parser.add_argument("--generic-max-partial-elements", type=int, default=33_554_432)
    parser.add_argument("--input-bits", type=int, default=8)
    parser.add_argument("--weight-bits", type=int, default=8)
    parser.add_argument(
        "--weight-quantization-granularity",
        choices=["tensor", "channel"],
        default="channel",
    )
    parser.add_argument(
        "--weight-quantizer",
        choices=["absmax_ste", "lsq_plus"],
        default="absmax_ste",
        help="Dynamic absmax STE or LSQ+ learnable symmetric weight step size.",
    )
    parser.add_argument(
        "--scale-parameterization",
        choices=["direct", "log"],
        default="direct",
        help="Direct LSQ parameters or an equivalent positive log-scale coordinate.",
    )
    parser.add_argument(
        "--digital-boundary-layers",
        action="store_true",
        help="Keep the first and last quantized operators on the digital path.",
    )
    parser.add_argument(
        "--linear-input-granularity",
        choices=["tensor", "row", "static"],
        default="tensor",
    )
    parser.add_argument(
        "--raoq-affine-activation",
        action="store_true",
        help="Use the affine activation quantizer shared by both RAOQ stages.",
    )
    parser.add_argument(
        "--raoq-learnable-affine",
        action="store_true",
        help="Train the RAOQ/LSQ+ activation scale and offset.",
    )
    parser.add_argument(
        "--raoq-affine-init",
        choices=["minmax", "mse_grid"],
        default="minmax",
        help="Initialize LSQ+ affine parameters by bounds or deterministic MSE search.",
    )
    parser.add_argument(
        "--raoq-a-shift",
        action="store_true",
        help="Enable the RAOQ unsigned activation shift baseline.",
    )
    parser.add_argument(
        "--raoq-a-shift-layer-patterns",
        default="",
        help="Comma-separated regexes selecting Linear or Conv2d inputs for A-shift.",
    )
    parser.add_argument("--input-range-calibration-batches", type=int, default=4)
    parser.add_argument("--input-range-std-alpha", type=float, default=18.0)
    parser.add_argument("--input-range-calibration-quantile", type=float, default=1.0)
    parser.add_argument("--input-range-observer-max-samples", type=int, default=262_144)
    parser.add_argument(
        "--static-input-range-source",
        choices=["calibrate", "checkpoint"],
        default="calibrate",
        help="Calibrate static activation ranges or preserve ranges loaded from the initial checkpoint.",
    )
    parser.add_argument(
        "--raoq-protocol-stage",
        choices=["none", "clean", "adc", "adc_eval"],
        default="none",
        help="Validate a protocol-locked RAOQ clean, ADC-QAT, or ADC-eval stage.",
    )
    parser.add_argument(
        "--raoq-protocol-variant",
        choices=["published", "coverage_matched"],
        default="published",
        help=(
            "Published RAOQ-P boundary mapping or the all-eligible RAOQ-G "
            "mapping used for direct method comparisons."
        ),
    )
    parser.add_argument(
        "--calibrate-raoq-a-shift-ranges",
        action="store_true",
        help="Preserve checkpoint input ranges and calibrate only missing RAOQ affine bounds.",
    )
    parser.add_argument("--adc-bits", type=int, default=None)
    parser.add_argument("--adc-mode", choices=["dynamic", "fixed"], default="dynamic")
    parser.add_argument(
        "--adc-rounding",
        choices=["nearest", "floor"],
        default="nearest",
        help="ADC code rounding; RAOQ uses floor while generic hardware defaults to nearest.",
    )
    parser.add_argument("--adc-clip", type=float, default=None)
    parser.add_argument("--adc-step", type=float, default=None)
    parser.add_argument(
        "--adc-hardware-k",
        type=float,
        default=None,
        help=(
            "RAOQ hardware clipping parameter used with mapped ranges and the "
            "physical tile-rows value to derive each tile's ADC step."
        ),
    )
    parser.add_argument(
        "--adc-range-model", choices=["absolute", "mapped"], default="absolute"
    )
    parser.add_argument(
        "--adc-placement",
        choices=["physical_partial_sum", "layer_output"],
        default="physical_partial_sum",
        help="Place ADC conversion at every physical tile or after the completed operator.",
    )
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--ir-drop", type=float, default=0.0)
    parser.add_argument("--weight-programming-noise-std", type=float, default=0.0)
    parser.add_argument(
        "--weight-programming-noise-granularity",
        choices=["channel", "row_tile"],
        default="channel",
    )
    parser.add_argument("--compensate", action="store_true")
    parser.add_argument("--bit-flip-prob", type=float, default=0.0)
    parser.add_argument("--stuck-at-prob", type=float, default=0.0)
    parser.add_argument("--tile-rows", type=int, default=128)
    parser.add_argument(
        "--bpbs-implementation",
        choices=["reference", "vectorized"],
        default="vectorized",
        help="Slow bit-true loop or tensorized CPU/CUDA BPBS operator.",
    )
    parser.add_argument(
        "--bpbs-full-scale-rows",
        type=int,
        default=None,
        help="Configured binary column count at ADC full scale; defaults to active rows per tile.",
    )
    parser.add_argument("--bpbs-max-plane-elements", type=int, default=33_554_432)
    parser.add_argument("--adc-gain-mismatch-std", type=float, default=0.0)
    parser.add_argument("--adc-offset-mismatch-std-lsb", type=float, default=0.0)
    parser.add_argument("--adc-inl-std-lsb", type=float, default=0.0)
    parser.add_argument(
        "--adc-mismatch-sharing",
        choices=["layer", "row_tile"],
        default="layer",
    )
    parser.add_argument("--adc-read-noise-std-lsb", type=float, default=0.0)
    parser.add_argument(
        "--record-adc-metrics",
        action="store_true",
        help="Record per-layer statistics at physical ADC conversion nodes during evaluation.",
    )
    parser.add_argument("--adc-observer-max-samples", type=int, default=65_536)
    parser.add_argument(
        "--cubic-granularity",
        choices=["tensor", "channel"],
        default="tensor",
        help="AIMC cubic calibration scale for Linear tile MVM. Use channel with --channel-axis -1 for hidden-state calibration.",
    )
    parser.add_argument("--channel-axis", type=int, default=1)
    parser.add_argument("--no-fast-ops", action="store_true")
    parser.add_argument(
        "--protect-layer-patterns",
        default="",
        help="Comma-separated regex patterns for layers kept on a high-SNR/digital path.",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument(
        "--validation-frequency",
        type=int,
        default=1,
        help="Validate every N epochs; zero validates only the final epoch.",
    )
    parser.add_argument(
        "--training-amp-dtype",
        choices=["none", "bfloat16"],
        default="none",
        help="Autocast training forwards only; calibration and evaluation remain FP32.",
    )
    parser.add_argument(
        "--training-module-mode",
        choices=["train", "eval"],
        default="train",
        help=(
            "Module mode used during parameter updates. The eval option freezes "
            "BatchNorm statistics and disables dropout while retaining gradients."
        ),
    )
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--formal-full-data", action="store_true")
    parser.add_argument("--manifest-limit", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--calibration-batch-size",
        type=int,
        default=None,
        help="Batch size for all calibration passes; defaults to --batch-size.",
    )
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-scale-lr-factor", type=float, default=1.0)
    parser.add_argument("--activation-qparam-lr-factor", type=float, default=1.0)
    parser.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument(
        "--lr-scheduler", choices=["constant", "cosine"], default="constant"
    )
    parser.add_argument("--classifier-only", action="store_true")
    parser.add_argument("--progressive-alpha", action="store_true")
    parser.add_argument("--ce-weight", type=float, default=1.0)
    parser.add_argument("--distill-weight", type=float, default=0.0)
    parser.add_argument("--distill-temperature", type=float, default=2.0)
    parser.add_argument("--clean-quant-weight", type=float, default=0.0)
    parser.add_argument("--fp-preservation-weight", type=float, default=0.0)
    parser.add_argument("--matched-logit-weight", type=float, default=0.0)
    parser.add_argument("--matched-margin-weight", type=float, default=0.0)
    parser.add_argument("--adaptive-path-dual", action="store_true")
    parser.add_argument("--path-dual-lr", type=float, default=0.05)
    parser.add_argument("--path-dual-initial-weight", type=float, default=0.25)
    parser.add_argument("--path-dual-max-weight", type=float, default=4.0)
    parser.add_argument(
        "--path-constraint-metric",
        choices=("loss_excess", "kl", "hybrid", "decision_flip"),
        default="loss_excess",
    )
    parser.add_argument("--path-margin-floor", type=float, default=1.0)
    parser.add_argument(
        "--path-fp-target",
        "--path-fp-kl-target",
        dest="path_fp_target",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--path-clean-target",
        "--path-clean-kl-target",
        dest="path_clean_target",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--path-graph-target",
        "--path-graph-kl-target",
        dest="path_graph_target",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--adc-bitaug-bits",
        default="",
        help="Comma-separated auxiliary ADC bit precisions sampled during QAT, e.g. 5,7,8.",
    )
    parser.add_argument("--adc-bitaug-weight", type=float, default=0.0)
    parser.add_argument(
        "--adc-bitaug-sampling", choices=["cycle", "uniform"], default="cycle"
    )
    parser.add_argument(
        "--adc-bitaug-schedule", choices=["constant", "cosine"], default="constant"
    )
    parser.add_argument(
        "--adc-clipaug-factors",
        default="",
        help="Comma-separated fixed-ADC clip multipliers sampled during QAT, e.g. 0.9,1.1.",
    )
    parser.add_argument("--adc-clipaug-weight", type=float, default=0.0)
    parser.add_argument("--w-reshape-weight", type=float, default=0.0)
    parser.add_argument(
        "--w-reshape-reduction", choices=["mean", "sum"], default="mean"
    )
    parser.add_argument("--hardware-states-per-batch", type=int, default=1)
    parser.add_argument("--cvar-weight", type=float, default=0.0)
    parser.add_argument("--cvar-tau", type=float, default=0.9)
    parser.add_argument("--hardware-state-range-jitter", type=float, default=0.0)
    parser.add_argument(
        "--static-hardware-seeds",
        default="",
        help="Comma-separated hardware-state seeds; ADC precision remains fixed.",
    )
    parser.add_argument("--calibrate-adc-gain-shifts", action="store_true")
    parser.add_argument(
        "--range-calibration-adc-placement",
        choices=["primary", "physical_partial_sum"],
        default="primary",
        help=(
            "Calibrate gain shifts on the training graph or force the deployed "
            "physical partial-sum graph."
        ),
    )
    parser.add_argument(
        "--adc-gain-shift-candidates",
        default="-2,-1,0,1,2",
        help="Comma-separated power-of-two gain exponents for generic fixed-ADC calibration.",
    )
    parser.add_argument("--range-calibration-batches", type=int, default=4)
    parser.add_argument("--range-projected-weight", type=float, default=1.0)
    parser.add_argument("--range-saturation-weight", type=float, default=1.0)
    parser.add_argument("--range-reconstruction-weight", type=float, default=0.0)
    parser.add_argument("--range-cost-weight", type=float, default=0.0)
    parser.add_argument(
        "--range-score-normalization",
        choices=["none", "candidate_span"],
        default="none",
    )
    parser.add_argument(
        "--range-selection-mode",
        choices=["weighted", "feasible_projected", "global_replay"],
        default="weighted",
    )
    parser.add_argument("--range-local-nmse-budget", type=float, default=None)
    parser.add_argument("--range-saturation-budget", type=float, default=None)
    parser.add_argument("--range-global-min-improvement", type=float, default=0.0)
    parser.add_argument(
        "--range-global-search",
        choices=["single_proposal", "coordinate"],
        default="single_proposal",
        help="Full-graph search over one local proposal or every hardware candidate.",
    )
    parser.add_argument(
        "--range-global-baseline",
        choices=["local_nmse", "checkpoint"],
        default="local_nmse",
        help="Initialize replay from local reconstruction or the loaded deployment state.",
    )
    parser.add_argument("--range-global-guard-batches", type=int, default=0)
    parser.add_argument("--range-global-max-sweeps", type=int, default=1)
    parser.add_argument(
        "--range-global-objective",
        choices=["cross_entropy", "matched_kl"],
        default="cross_entropy",
        help="Full-graph replay objective; matched_kl compares HW with Clean-Q logits.",
    )
    parser.add_argument("--range-global-temperature", type=float, default=1.0)
    parser.add_argument("--range-observer-max-samples", type=int, default=4096)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", default="results/runs")
    parser.add_argument("--save-checkpoint", action="store_true")
    return parser


def make_model(model_path: Path, init: str):
    if init == "pretrained":
        return AutoModelForImageClassification.from_pretrained(
            model_path, local_files_only=True
        )
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    return AutoModelForImageClassification.from_config(config)


def trainable_parameters(model: torch.nn.Module, classifier_only: bool):
    if not classifier_only:
        return model.parameters()
    for param in model.parameters():
        param.requires_grad = False
    for name, param in model.named_parameters():
        if "classifier" in name or "head" in name:
            param.requires_grad = True
    return [param for param in model.parameters() if param.requires_grad]


def qat_optimizer_parameter_groups(
    model: torch.nn.Module,
    *,
    classifier_only: bool,
    base_lr: float,
    weight_scale_lr_factor: float,
    activation_qparam_lr_factor: float,
) -> list[dict[str, object]]:
    if base_lr <= 0.0:
        raise ValueError("base_lr must be positive")
    if weight_scale_lr_factor <= 0.0:
        raise ValueError("weight-scale-lr-factor must be positive")
    if activation_qparam_lr_factor <= 0.0:
        raise ValueError("activation-qparam-lr-factor must be positive")

    selected = list(trainable_parameters(model, classifier_only))
    selected_ids = {id(parameter) for parameter in selected}
    weight_scale_ids: set[int] = set()
    activation_qparam_ids: set[int] = set()
    for module in model.modules():
        if not isinstance(module, QATWrapper):
            continue
        if (
            module.config.weight_quantizer == "lsq_plus"
            and module._lsq_weight_scale.requires_grad
        ):
            weight_scale_ids.add(id(module._lsq_weight_scale))
        if module.config.raoq_affine_learnable:
            activation_qparam_ids.update(
                (
                    id(module._raoq_affine_scale),
                    id(module._raoq_affine_offset),
                )
            )

    weight_scales = [
        parameter for parameter in selected if id(parameter) in weight_scale_ids
    ]
    activation_qparams = [
        parameter for parameter in selected if id(parameter) in activation_qparam_ids
    ]
    quantizer_ids = weight_scale_ids | activation_qparam_ids
    model_parameters = [
        parameter for parameter in selected if id(parameter) not in quantizer_ids
    ]
    groups: list[dict[str, object]] = []
    if model_parameters:
        groups.append({"params": model_parameters, "group_name": "model"})
    if weight_scales:
        groups.append(
            {
                "params": weight_scales,
                "group_name": "weight_scale",
                "lr": base_lr * weight_scale_lr_factor,
                "weight_decay": 0.0,
            }
        )
    if activation_qparams:
        groups.append(
            {
                "params": activation_qparams,
                "group_name": "activation_qparam",
                "lr": base_lr * activation_qparam_lr_factor,
                "weight_decay": 0.0,
            }
        )
    if {id(parameter) for group in groups for parameter in group["params"]} != (
        selected_ids
    ):
        raise AssertionError(
            "optimizer parameter grouping lost or duplicated parameters"
        )
    return groups


def make_optimizer(
    parameters,
    *,
    name: str,
    lr: float,
    momentum: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    if lr <= 0.0:
        raise ValueError("lr must be positive")
    if weight_decay < 0.0:
        raise ValueError("weight-decay must be nonnegative")
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        return torch.optim.SGD(
            parameters,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )
    raise ValueError(f"unsupported optimizer: {name}")


def make_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    name: str,
    total_steps: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if name == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_steps,
            eta_min=0.0,
        )
    raise ValueError(f"unsupported lr scheduler: {name}")


def should_run_validation(*, epoch: int, epochs: int, frequency: int) -> bool:
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if not 0 <= epoch < epochs:
        raise ValueError("epoch must index the training schedule")
    if frequency < 0:
        raise ValueError("validation frequency must be nonnegative")
    return epoch == epochs - 1 or (frequency > 0 and (epoch + 1) % frequency == 0)


def resolve_training_amp_dtype(name: str) -> torch.dtype | None:
    if name == "none":
        return None
    if name == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"unsupported training AMP dtype: {name}")


def training_autocast(
    device: torch.device,
    dtype: torch.dtype | None,
):
    if dtype is None:
        return nullcontext()
    if device.type != "cuda":
        raise ValueError("training AMP currently requires a CUDA device")
    return torch.autocast(device_type="cuda", dtype=dtype)


def resolve_calibration_batch_size(
    training_batch_size: int,
    calibration_batch_size: int | None,
) -> int:
    effective = (
        training_batch_size
        if calibration_batch_size is None
        else calibration_batch_size
    )
    if effective <= 0:
        raise ValueError("calibration batch size must be positive")
    return effective


def distillation_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return F.kl_div(
        F.log_softmax(student_logits / temperature, dim=-1),
        F.softmax(teacher_logits / temperature, dim=-1),
        reduction="batchmean",
    ) * (temperature**2)


def matched_margin_flip_surrogate(
    destination_logits: torch.Tensor,
    source_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    margin_floor: float = 1.0,
) -> torch.Tensor:
    """Upper-bound harmful source-to-destination classification flips."""
    if destination_logits.shape != source_logits.shape:
        raise ValueError("destination and source logits must have the same shape")
    if destination_logits.ndim != 2 or labels.shape != destination_logits.shape[:1]:
        raise ValueError("matched margin expects [batch, classes] logits and labels")
    if margin_floor <= 0.0:
        raise ValueError("margin_floor must be positive")

    label_mask = F.one_hot(labels, num_classes=source_logits.shape[-1]).bool()
    source_true = source_logits.gather(1, labels[:, None]).squeeze(1)
    source_other = source_logits.masked_fill(label_mask, -torch.inf).amax(dim=-1)
    destination_true = destination_logits.gather(1, labels[:, None]).squeeze(1)
    destination_other = destination_logits.masked_fill(label_mask, -torch.inf).amax(
        dim=-1
    )
    source_margin = (source_true - source_other).detach()
    destination_margin = destination_true - destination_other
    source_correct = source_logits.detach().argmax(dim=-1).eq(labels)
    target_margin = source_margin.clamp_min(margin_floor)
    normalized = F.relu(target_margin - destination_margin) / target_margin
    weights = source_correct.to(dtype=normalized.dtype)
    return (normalized * weights).sum() / weights.sum().clamp_min(1.0)


def range_global_replay_loss(
    hardware_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    objective: str,
    clean_logits: torch.Tensor | None = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    if objective == "cross_entropy":
        return F.cross_entropy(hardware_logits, labels)
    if objective == "matched_kl":
        if clean_logits is None:
            raise ValueError("matched-KL global replay requires clean logits")
        return distillation_kl(hardware_logits, clean_logits.detach(), temperature)
    raise ValueError(f"unsupported global replay objective: {objective}")


def compute_qat_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_logits: torch.Tensor | None = None,
    ce_weight: float = 1.0,
    distill_weight: float = 0.0,
    temperature: float = 2.0,
) -> torch.Tensor:
    loss = ce_weight * F.cross_entropy(logits, labels)
    if teacher_logits is None or distill_weight == 0.0:
        return loss
    return loss + distill_weight * distillation_kl(logits, teacher_logits, temperature)


def make_qat_config(args, alpha: float) -> QATConfig:
    config = QATConfig(
        input_bits=args.input_bits,
        weight_bits=args.weight_bits,
        weight_quantization_granularity=args.weight_quantization_granularity,
        weight_quantizer=args.weight_quantizer,
        scale_parameterization=args.scale_parameterization,
        linear_input_granularity=args.linear_input_granularity,
        raoq_affine_activation=args.raoq_affine_activation,
        raoq_affine_learnable=args.raoq_learnable_affine,
        raoq_affine_init=args.raoq_affine_init,
        raoq_a_shift=args.raoq_a_shift,
        raoq_a_shift_patterns=parse_patterns(args.raoq_a_shift_layer_patterns),
        adc_bits=args.adc_bits,
        adc_mode=args.adc_mode,
        adc_rounding=args.adc_rounding,
        adc_clip=args.adc_clip,
        adc_step=args.adc_step,
        adc_hardware_k=args.adc_hardware_k,
        adc_range_model=args.adc_range_model,
        adc_placement=args.adc_placement,
        backend=args.backend,
        aimc_datapath=args.aimc_datapath,
        generic_implementation=args.generic_implementation,
        generic_max_partial_elements=args.generic_max_partial_elements,
        tile_rows=args.tile_rows,
        alpha=alpha,
        cubic_granularity=args.cubic_granularity,
        channel_axis=args.channel_axis,
        noise_std=args.noise_std,
        ir_drop=args.ir_drop,
        weight_programming_noise_std=args.weight_programming_noise_std,
        weight_programming_noise_granularity=(
            args.weight_programming_noise_granularity
        ),
        bit_flip_prob=args.bit_flip_prob,
        stuck_at_prob=args.stuck_at_prob,
        bpbs_implementation=args.bpbs_implementation,
        bpbs_full_scale_rows=args.bpbs_full_scale_rows,
        bpbs_max_plane_elements=args.bpbs_max_plane_elements,
        adc_gain_mismatch_std=args.adc_gain_mismatch_std,
        adc_offset_mismatch_std_lsb=args.adc_offset_mismatch_std_lsb,
        adc_inl_std_lsb=args.adc_inl_std_lsb,
        adc_mismatch_sharing=args.adc_mismatch_sharing,
        adc_read_noise_std_lsb=args.adc_read_noise_std_lsb,
        seed=args.seed,
        fast_ops=not args.no_fast_ops,
        compensate=args.compensate,
    )
    if config.generic_max_partial_elements <= 0:
        raise ValueError("generic-max-partial-elements must be positive")
    if config.raoq_affine_learnable and not (
        config.raoq_affine_activation or config.raoq_a_shift
    ):
        raise ValueError("learnable RAOQ affine parameters require affine activation")
    if config.weight_programming_noise_std < 0.0:
        raise ValueError("weight-programming-noise-std must be nonnegative")
    if config.aimc_datapath == "generic_tile" and config.adc_range_model == "mapped":
        if config.linear_input_granularity != "static":
            raise ValueError("mapped ADC ranges require a static input range")
        if (
            config.adc_mode != "fixed"
            or config.adc_step is not None
            or (config.adc_clip is None) == (config.adc_hardware_k is None)
        ):
            raise ValueError(
                "mapped ADC ranges require fixed mode, no adc_step, and exactly "
                "one of adc_clip or adc_hardware_k"
            )
    if config.adc_hardware_k is not None and config.adc_hardware_k <= 0.0:
        raise ValueError("adc-hardware-k must be positive")
    if config.adc_hardware_k is not None and (
        config.aimc_datapath != "generic_tile" or config.adc_range_model != "mapped"
    ):
        raise ValueError("ADC hardware k requires generic mapped ADC ranges")
    if config.aimc_datapath == "jia_bpbs":
        if config.adc_range_model != "absolute":
            raise ValueError("Jia BPBS does not use generic mapped ADC ranges")
        if config.weight_programming_noise_std:
            raise ValueError("Jia BPBS does not use NVM weight programming noise")
        if config.raoq_a_shift:
            raise ValueError("Jia BPBS does not use generic RAOQ A-shift semantics")
    if config.raoq_a_shift and config.backend != "aimc":
        raise ValueError("RAOQ A-shift baseline requires backend=aimc")
    if config.adc_placement == "layer_output" and (
        config.backend != "aimc" or config.aimc_datapath != "generic_tile"
    ):
        raise ValueError(
            "layer-output ADC placement requires backend=aimc and generic_tile"
        )
    return config


def parse_patterns(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def validate_data_protocol(args: argparse.Namespace) -> str:
    if args.formal_full_data and (
        args.train_limit is not None or args.val_limit is not None
    ):
        raise ValueError("--formal-full-data rejects --train-limit and --val-limit")
    return "formal_full" if args.formal_full_data else "pilot_or_diagnostic"


def validate_raoq_protocol(args: argparse.Namespace) -> None:
    stage = args.raoq_protocol_stage
    if stage == "none":
        return
    if args.linear_input_granularity != "static":
        raise ValueError("RAOQ protocol stages require static activation ranges")
    if not args.raoq_affine_activation:
        raise ValueError(
            "RAOQ protocol stages require the shared affine activation quantizer"
        )
    if not args.raoq_learnable_affine:
        raise ValueError(
            "RAOQ protocol stages require learnable LSQ+ affine parameters"
        )
    if args.raoq_affine_init != "mse_grid":
        raise ValueError("RAOQ protocol stages require LSQ+ MSE initialization")
    if args.weight_quantization_granularity != "tensor":
        raise ValueError("RAOQ CNN protocol stages require per-tensor weights")
    if args.weight_quantizer != "lsq_plus":
        raise ValueError("RAOQ protocol stages require LSQ+ weight quantization")
    if args.raoq_protocol_variant == "published":
        if not args.digital_boundary_layers:
            raise ValueError(
                "published RAOQ CNN stages require digital boundary layers"
            )
    elif args.raoq_protocol_variant == "coverage_matched":
        if args.digital_boundary_layers:
            raise ValueError(
                "coverage-matched RAOQ requires all eligible layers mapped"
            )
    else:
        raise ValueError(
            f"unsupported RAOQ protocol variant: {args.raoq_protocol_variant}"
        )
    if stage == "clean":
        if args.mode != "qat_finetune":
            raise ValueError("RAOQ clean stage requires mode=qat_finetune")
        if args.backend != "fake":
            raise ValueError("RAOQ clean stage requires backend=fake")
        if args.raoq_a_shift:
            raise ValueError("RAOQ clean stage runs without A-shift")
        if args.static_input_range_source != "calibrate":
            raise ValueError("RAOQ clean stage must calibrate its affine quantizer")
        if args.calibrate_raoq_a_shift_ranges:
            raise ValueError("RAOQ clean stage uses ordinary range calibration")
        if args.adc_bits is not None:
            raise ValueError("RAOQ clean stage must not enable ADC quantization")
        return
    if stage not in {"adc", "adc_eval"}:
        raise ValueError(f"unsupported RAOQ protocol stage: {stage}")
    expected_mode = "qat_finetune" if stage == "adc" else "ptq_eval"
    if args.mode != expected_mode:
        raise ValueError(f"RAOQ {stage} stage requires mode={expected_mode}")
    if args.backend != "aimc":
        raise ValueError("RAOQ ADC stage requires backend=aimc")
    if not args.raoq_a_shift:
        raise ValueError("RAOQ ADC stage requires A-shift")
    if args.initial_model_state is None:
        raise ValueError("RAOQ ADC stage requires a clean-stage checkpoint")
    if args.static_input_range_source != "checkpoint":
        raise ValueError("RAOQ ADC stage must load checkpoint activation ranges")
    if args.calibrate_raoq_a_shift_ranges:
        raise ValueError("RAOQ ADC stage must not recalibrate affine ranges")
    if args.adc_bits is None:
        raise ValueError("RAOQ ADC stage requires low-bit ADC quantization")
    if args.adc_mode != "fixed":
        raise ValueError("RAOQ ADC stage requires a fixed ADC range")
    if args.raoq_protocol_variant == "published":
        if args.adc_rounding != "floor":
            raise ValueError("published RAOQ requires floor-STE ADC quantization")
        if args.adc_range_model != "mapped" or args.adc_hardware_k is None:
            raise ValueError("published RAOQ requires mapped hardware-k ADC ranges")
        if args.adc_clip is not None or args.adc_step is not None:
            raise ValueError("published RAOQ derives range only from hardware k")
        if not math.isclose(
            args.adc_hardware_k,
            4.0,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("published RAOQ requires hardware k=4")
        if args.tile_rows != 512:
            raise ValueError("published RAOQ ADC stages require 512 physical rows")
        return
    if args.raoq_protocol_variant != "coverage_matched":
        raise ValueError(
            f"unsupported RAOQ protocol variant: {args.raoq_protocol_variant}"
        )
    if args.adc_rounding != "nearest":
        raise ValueError("coverage-matched RAOQ requires nearest ADC rounding")
    if (
        args.adc_range_model != "mapped"
        or args.adc_clip is None
        or args.adc_hardware_k is not None
        or args.adc_step is not None
    ):
        raise ValueError(
            "coverage-matched RAOQ requires the shared mapped ADC clip contract"
        )


def validate_range_selection(args: argparse.Namespace) -> None:
    if args.range_selection_mode == "weighted":
        return
    if args.range_selection_mode == "global_replay":
        if args.range_global_min_improvement < 0.0:
            raise ValueError(
                "global replay range minimum improvement must be nonnegative"
            )
        if args.range_global_max_sweeps <= 0:
            raise ValueError("global replay max sweeps must be positive")
        if args.range_global_guard_batches < 0:
            raise ValueError("global replay guard batches must be nonnegative")
        return
    if args.range_selection_mode != "feasible_projected":
        raise ValueError(
            f"unsupported range selection mode: {args.range_selection_mode}"
        )
    if (
        args.range_local_nmse_budget is None
        or args.range_local_nmse_budget <= 0.0
        or args.range_saturation_budget is None
        or args.range_saturation_budget <= 0.0
    ):
        raise ValueError(
            "feasible projected range selection requires positive local NMSE and saturation budgets"
        )


def validate_adaptive_path_dual(args: argparse.Namespace) -> None:
    if not args.adaptive_path_dual:
        return
    if args.mode != "qat_finetune":
        raise ValueError("adaptive path dual requires mode=qat_finetune")
    if args.backend != "aimc":
        raise ValueError("adaptive path dual requires backend=aimc")
    if any(
        (
            args.clean_quant_weight,
            args.fp_preservation_weight,
            args.matched_logit_weight,
            args.matched_margin_weight,
        )
    ):
        raise ValueError(
            "adaptive path dual cannot be combined with fixed path penalties"
        )
    if args.path_dual_lr <= 0.0:
        raise ValueError("path dual learning rate must be positive")
    if args.path_dual_max_weight <= 0.0:
        raise ValueError("path dual maximum weight must be positive")
    if not 0.0 <= args.path_dual_initial_weight <= args.path_dual_max_weight:
        raise ValueError("path dual initial weight must lie within its projection")
    if args.path_margin_floor <= 0.0:
        raise ValueError("path margin floor must be positive")
    targets = (
        args.path_fp_target,
        args.path_clean_target,
        args.path_graph_target,
    )
    if any(target < 0.0 for target in targets):
        raise ValueError("path constraint targets must be nonnegative")


def parse_int_list(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def parse_float_list(value: str) -> tuple[float, ...]:
    values = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    if any(item <= 0.0 for item in values):
        raise ValueError("all float-list values must be positive")
    return values


def validate_training_auxiliaries(
    args: argparse.Namespace, bitaug_bits: tuple[int, ...]
) -> None:
    if args.w_reshape_weight < 0.0:
        raise ValueError("w-reshape-weight must be nonnegative")
    if args.adc_bitaug_weight < 0.0:
        raise ValueError("adc-bitaug-weight must be nonnegative")
    if args.adc_clipaug_weight < 0.0:
        raise ValueError("adc-clipaug-weight must be nonnegative")
    if any(bit <= 0 for bit in bitaug_bits):
        raise ValueError("auxiliary ADC bits must be positive")
    if not args.adc_bitaug_weight:
        return
    if not bitaug_bits:
        raise ValueError("positive adc-bitaug-weight requires auxiliary ADC bits")
    if args.backend != "aimc":
        raise ValueError("ADC BitAug requires backend=aimc")
    if args.adc_bits is None:
        raise ValueError("ADC BitAug requires a target --adc-bits value")


def scheduled_auxiliary_weight(
    initial: float,
    schedule: str,
    step: int,
    total_steps: int,
) -> float:
    if initial < 0.0:
        raise ValueError("initial auxiliary weight must be nonnegative")
    if total_steps <= 0 or not 0 <= step < total_steps:
        raise ValueError("step must index a positive training schedule")
    if schedule == "constant" or total_steps == 1:
        return float(initial)
    if schedule != "cosine":
        raise ValueError(f"unsupported auxiliary schedule: {schedule}")
    progress = step / (total_steps - 1)
    return float(initial) * 0.5 * (1.0 + math.cos(math.pi * progress))


def select_bitaug_bit(
    bits: tuple[int, ...],
    step: int,
    sampling: str,
    generator: torch.Generator,
) -> int:
    if not bits:
        raise ValueError("BitAug requires at least one auxiliary precision")
    if sampling == "cycle":
        return bits[step % len(bits)]
    if sampling != "uniform":
        raise ValueError(f"unsupported BitAug sampling mode: {sampling}")
    index = int(torch.randint(len(bits), (), generator=generator).item())
    return bits[index]


def load_initial_model_state(
    model: torch.nn.Module, checkpoint: str | Path
) -> dict[str, str]:
    path = Path(checkpoint).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"initial model state not found: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return {
        "initial_model_state": str(path),
        "initial_model_state_sha256": sha256_file(path),
    }


def checkpoint_input_range_rows(
    model: torch.nn.Module,
    args: argparse.Namespace,
    config: QATConfig,
) -> list[dict[str, str | float]] | None:
    if args.calibrate_raoq_a_shift_ranges:
        if args.static_input_range_source != "checkpoint":
            raise ValueError(
                "RAOQ-only range calibration requires static-input-range-source=checkpoint"
            )
        if not config.raoq_a_shift:
            raise ValueError("RAOQ-only range calibration requires --raoq-a-shift")
    if config.linear_input_granularity != "static":
        if args.static_input_range_source == "checkpoint":
            raise ValueError(
                "checkpoint static input ranges require linear-input-granularity=static"
            )
        return None
    if args.static_input_range_source == "calibrate":
        return None
    if args.initial_model_state is None:
        raise ValueError("checkpoint static input ranges require --initial-model-state")
    try:
        rows = []
        for wrapper in model.modules():
            if not isinstance(wrapper, QATWrapper):
                continue
            if wrapper.config.linear_input_granularity != "static":
                continue
            row: dict[str, str | float] = {
                "layer_name": wrapper.layer_name,
                "input_range": wrapper.get_input_range(),
            }
            if (
                wrapper._uses_raoq_affine_activation()
                and not args.calibrate_raoq_a_shift_ranges
            ):
                minimum, maximum = wrapper.get_raoq_a_shift_range()
                row.update(
                    {
                        "raoq_a_shift_min": minimum,
                        "raoq_a_shift_max": maximum,
                    }
                )
                if wrapper.config.raoq_affine_learnable:
                    scale, offset = wrapper.get_raoq_affine_parameters()
                    row.update(
                        {
                            "raoq_affine_scale": float(scale.detach().item()),
                            "raoq_affine_offset": float(offset.detach().item()),
                        }
                    )
            rows.append(row)
    except RuntimeError as exc:
        raise ValueError(
            "initial-model-state does not contain valid static input ranges"
        ) from exc
    if not rows:
        raise ValueError("initial-model-state contains no static input ranges")
    return rows


def build_runtime_row(
    *,
    phase: str,
    epoch: int,
    num_items: int,
    elapsed_seconds: float,
    peak_allocated_bytes: int = 0,
    peak_reserved_bytes: int = 0,
) -> dict[str, str | int | float]:
    if elapsed_seconds <= 0.0:
        raise ValueError("elapsed_seconds must be positive")
    if num_items < 0:
        raise ValueError("num_items must be nonnegative")
    mib = float(1024**2)
    return {
        "phase": phase,
        "epoch": epoch,
        "num_items": num_items,
        "elapsed_seconds": elapsed_seconds,
        "items_per_second": num_items / elapsed_seconds,
        "peak_allocated_mib": peak_allocated_bytes / mib,
        "peak_reserved_mib": peak_reserved_bytes / mib,
    }


def start_runtime_phase(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    return time.perf_counter()


def finish_runtime_phase(
    *,
    phase: str,
    epoch: int,
    num_items: int,
    started_at: float,
    device: torch.device,
) -> dict[str, str | int | float]:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_seconds = time.perf_counter() - started_at
    peak_allocated = (
        torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    )
    peak_reserved = (
        torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
    )
    return build_runtime_row(
        phase=phase,
        epoch=epoch,
        num_items=num_items,
        elapsed_seconds=elapsed_seconds,
        peak_allocated_bytes=peak_allocated,
        peak_reserved_bytes=peak_reserved,
    )


def clean_qat_config(hardware: QATConfig) -> QATConfig:
    return replace(
        hardware,
        backend="fake",
        adc_bits=None,
        alpha=0.0,
        noise_std=0.0,
        ir_drop=0.0,
        weight_programming_noise_std=0.0,
        bit_flip_prob=0.0,
        stuck_at_prob=0.0,
        adc_gain_mismatch_std=0.0,
        adc_offset_mismatch_std_lsb=0.0,
        adc_inl_std_lsb=0.0,
        adc_read_noise_std_lsb=0.0,
        compensate=False,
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
        bit_flip_prob=0.0,
        stuck_at_prob=0.0,
        adc_gain_mismatch_std=0.0,
        adc_offset_mismatch_std_lsb=0.0,
        adc_inl_std_lsb=0.0,
        adc_read_noise_std_lsb=0.0,
        compensate=False,
    )


def range_calibration_hardware_config(
    hardware: QATConfig,
    *,
    adc_placement: str | None = None,
) -> QATConfig:
    """Keep deterministic hardware response while removing sampled error."""

    placement = hardware.adc_placement if adc_placement is None else adc_placement
    if placement not in {"physical_partial_sum", "layer_output"}:
        raise ValueError(f"unsupported range calibration ADC placement: {placement}")
    return replace(
        hardware,
        adc_placement=placement,
        noise_std=0.0,
        weight_programming_noise_std=0.0,
        bit_flip_prob=0.0,
        stuck_at_prob=0.0,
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
    range_jitter: float,
    global_step: int,
) -> tuple[QATConfig, ...]:
    if states_per_batch <= 0:
        raise ValueError("states_per_batch must be positive")
    if range_jitter < 0.0 or range_jitter >= 1.0:
        raise ValueError("range_jitter must satisfy 0 <= jitter < 1")
    if range_jitter and primary.aimc_datapath == "jia_bpbs":
        raise ValueError(
            "range jitter is not a Jia BPBS hardware knob; vary hardware seeds "
            "or calibrate row partition instead"
        )
    if range_jitter and primary.adc_clip is None and primary.adc_step is None:
        raise ValueError("range jitter requires a fixed ADC clip or step")
    seeds = hardware_seeds or ((primary.seed if primary.seed is not None else 0),)
    configs = []
    for state_index in range(states_per_batch):
        seed_index = global_step * states_per_batch + state_index
        seed = seeds[seed_index % len(seeds)]
        normalized = (
            0.0
            if states_per_batch == 1
            else -1.0 + 2.0 * state_index / (states_per_batch - 1)
        )
        factor = 1.0 + range_jitter * normalized
        configs.append(
            replace(
                primary,
                seed=seed,
                adc_clip=None
                if primary.adc_clip is None
                else primary.adc_clip * factor,
                adc_step=None
                if primary.adc_step is None
                else primary.adc_step * factor,
            )
        )
    if any(config.adc_bits != primary.adc_bits for config in configs):
        raise AssertionError("hardware-state sampling changed ADC precision")
    return tuple(configs)


@dataclass(frozen=True)
class PathConstrainedQATOutput:
    loss: torch.Tensor
    hardware_task_loss: torch.Tensor
    constraint_metric: str
    fp_constraint: torch.Tensor
    clean_constraint: torch.Tensor
    graph_constraint: torch.Tensor


def update_path_dual_weights(
    weights: torch.Tensor,
    constraints: torch.Tensor,
    targets: torch.Tensor,
    *,
    learning_rate: float,
    max_weight: float,
) -> None:
    if weights.shape != (3,) or constraints.shape != (3,) or targets.shape != (3,):
        raise ValueError("path dual tensors must each contain three values")
    if learning_rate <= 0.0:
        raise ValueError("path dual learning rate must be positive")
    if max_weight < 0.0:
        raise ValueError("path dual maximum weight must be nonnegative")
    with torch.no_grad():
        violation = constraints.detach().to(weights) - targets.detach().to(weights)
        weights.add_(learning_rate * violation).clamp_(0.0, max_weight)


def compute_multi_state_qat_loss(
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
    labels: torch.Tensor,
    *,
    primary_config: QATConfig,
    hardware_configs: tuple[QATConfig, ...],
    teacher_logits: torch.Tensor | None = None,
    ce_weight: float = 1.0,
    distill_weight: float = 0.0,
    temperature: float = 2.0,
    clean_quant_weight: float = 0.0,
    fp_preservation_weight: float = 0.0,
    matched_logit_weight: float = 0.0,
    matched_margin_weight: float = 0.0,
    cvar_weight: float = 0.0,
    cvar_tau: float = 0.9,
    path_dual_weights: torch.Tensor | None = None,
    path_constraint_metric: str = "loss_excess",
    path_margin_floor: float = 1.0,
) -> torch.Tensor | PathConstrainedQATOutput:
    if not hardware_configs:
        raise ValueError("at least one hardware state is required")
    if cvar_weight < 0.0:
        raise ValueError("cvar_weight must be nonnegative")
    if clean_quant_weight < 0.0:
        raise ValueError("clean_quant_weight must be nonnegative")
    if fp_preservation_weight < 0.0:
        raise ValueError("fp_preservation_weight must be nonnegative")
    if matched_logit_weight < 0.0:
        raise ValueError("matched_logit_weight must be nonnegative")
    if matched_margin_weight < 0.0:
        raise ValueError("matched_margin_weight must be nonnegative")
    if path_margin_floor <= 0.0:
        raise ValueError("path_margin_floor must be positive")
    if path_constraint_metric not in {
        "loss_excess",
        "kl",
        "hybrid",
        "decision_flip",
    }:
        raise ValueError(
            f"unsupported path constraint metric: {path_constraint_metric}"
        )
    if path_dual_weights is not None:
        if path_dual_weights.shape != (3,):
            raise ValueError("path_dual_weights must contain three values")
        if teacher_logits is None:
            raise ValueError("adaptive path constraints require teacher logits")
        if any(
            (
                clean_quant_weight,
                fp_preservation_weight,
                matched_logit_weight,
                matched_margin_weight,
            )
        ):
            raise ValueError(
                "adaptive path constraints cannot be combined with fixed path penalties"
            )
    if fp_preservation_weight and teacher_logits is None:
        raise ValueError("full-precision preservation requires teacher logits")
    if any(config.adc_bits != primary_config.adc_bits for config in hardware_configs):
        raise ValueError("all hardware states must retain the target ADC precision")

    cpu_rng_state = torch.get_rng_state()
    cuda_devices = {
        tensor.device
        for tensor in inputs.values()
        if torch.is_tensor(tensor) and tensor.is_cuda
    }
    cuda_rng_states = {
        device: torch.cuda.get_rng_state(device) for device in cuda_devices
    }

    def restore_rng_state() -> None:
        torch.set_rng_state(cpu_rng_state)
        for device, state in cuda_rng_states.items():
            torch.cuda.set_rng_state(state, device)

    comparison_training_states = [
        (module, module.training) for module in model.modules()
    ]
    model.eval()
    use_path_dual = path_dual_weights is not None
    use_path_kl = use_path_dual and path_constraint_metric == "kl"
    use_path_distribution_kl = use_path_dual and path_constraint_metric in {
        "kl",
        "hybrid",
    }
    use_path_loss_excess = use_path_dual and path_constraint_metric in {
        "loss_excess",
        "hybrid",
    }
    use_path_decision_flip = use_path_dual and path_constraint_metric == "decision_flip"
    use_graph_loss_excess = use_path_dual and path_constraint_metric == "loss_excess"
    clean_losses = None
    clean_logits = None
    clean_task_loss = None
    clean_path_task_loss = None
    adapted_fp_logits = None
    adapted_path_task_loss = None
    fp_preservation_loss = None
    fp_path_distribution_loss = None
    fp_constraint = None
    clean_constraint = None
    try:
        if fp_preservation_weight or use_path_dual:
            set_qat_config(model, full_precision_qat_config(primary_config))
            restore_rng_state()
            adapted_fp_logits = model(**inputs).logits
            if fp_preservation_weight:
                fp_preservation_loss = distillation_kl(
                    adapted_fp_logits,
                    teacher_logits.detach(),
                    temperature,
                )
            if use_path_kl:
                fp_path_distribution_loss = distillation_kl(
                    adapted_fp_logits,
                    teacher_logits.detach(),
                    temperature,
                )
            if use_path_loss_excess:
                if teacher_logits is None:
                    raise AssertionError("path teacher logits were not provided")
                base_path_task_loss = F.cross_entropy(teacher_logits.detach(), labels)
                adapted_path_task_loss = F.cross_entropy(adapted_fp_logits, labels)
                fp_constraint = adapted_path_task_loss - base_path_task_loss.detach()
            elif use_path_decision_flip:
                if teacher_logits is None:
                    raise AssertionError("path teacher logits were not provided")
                fp_constraint = matched_margin_flip_surrogate(
                    adapted_fp_logits,
                    teacher_logits,
                    labels,
                    margin_floor=path_margin_floor,
                )
        if (
            clean_quant_weight
            or cvar_weight
            or matched_logit_weight
            or matched_margin_weight
            or use_path_dual
        ):
            set_qat_config(model, clean_qat_config(primary_config))
            restore_rng_state()
            if clean_quant_weight or use_path_dual:
                clean_logits = model(**inputs).logits
                if clean_quant_weight:
                    clean_task_loss = compute_qat_loss(
                        clean_logits,
                        labels,
                        teacher_logits=teacher_logits,
                        ce_weight=ce_weight,
                        distill_weight=distill_weight,
                        temperature=temperature,
                    )
            else:
                with torch.no_grad():
                    clean_logits = model(**inputs).logits
            if cvar_weight:
                clean_losses = F.cross_entropy(clean_logits, labels, reduction="none")
            if use_path_dual:
                if adapted_fp_logits is None or clean_logits is None:
                    raise AssertionError("paired path logits were not computed")
                if use_path_distribution_kl:
                    clean_constraint = distillation_kl(
                        clean_logits,
                        adapted_fp_logits.detach(),
                        temperature,
                    )
                elif use_path_decision_flip:
                    clean_constraint = matched_margin_flip_surrogate(
                        clean_logits,
                        adapted_fp_logits,
                        labels,
                        margin_floor=path_margin_floor,
                    )
                else:
                    if adapted_path_task_loss is None:
                        raise AssertionError("adapted path task loss was not computed")
                    clean_path_task_loss = F.cross_entropy(clean_logits, labels)
                    clean_constraint = clean_path_task_loss - adapted_path_task_loss
        task_losses = []
        excess_losses = []
        matched_logit_losses = []
        matched_margin_losses = []
        graph_path_constraints = []
        graph_path_distribution_losses = []
        for hardware_config in hardware_configs:
            set_qat_config(model, hardware_config)
            restore_rng_state()
            hardware_logits = model(**inputs).logits
            task_losses.append(
                compute_qat_loss(
                    hardware_logits,
                    labels,
                    teacher_logits=teacher_logits,
                    ce_weight=ce_weight,
                    distill_weight=distill_weight,
                    temperature=temperature,
                )
            )
            if clean_losses is not None:
                hardware_losses = F.cross_entropy(
                    hardware_logits, labels, reduction="none"
                )
                excess_losses.append(hardware_excess(hardware_losses, clean_losses))
            if matched_logit_weight:
                if clean_logits is None:
                    raise AssertionError("matched clean logits were not computed")
                matched_logit_losses.append(
                    distillation_kl(
                        hardware_logits,
                        clean_logits.detach(),
                        temperature,
                    )
                )
            if use_path_distribution_kl:
                if clean_logits is None:
                    raise AssertionError("matched clean logits were not computed")
                graph_path_distribution_losses.append(
                    distillation_kl(
                        hardware_logits,
                        clean_logits.detach(),
                        temperature,
                    )
                )
            if use_graph_loss_excess:
                if clean_path_task_loss is None:
                    raise AssertionError("clean path task loss was not computed")
                graph_path_constraints.append(
                    F.cross_entropy(hardware_logits, labels) - clean_path_task_loss
                )
            elif use_path_decision_flip:
                if clean_logits is None:
                    raise AssertionError("matched clean logits were not computed")
                graph_path_constraints.append(
                    matched_margin_flip_surrogate(
                        hardware_logits,
                        clean_logits,
                        labels,
                        margin_floor=path_margin_floor,
                    )
                )
            if matched_margin_weight:
                if clean_logits is None:
                    raise AssertionError("matched clean logits were not computed")
                matched_margin_losses.append(
                    matched_margin_flip_surrogate(
                        hardware_logits,
                        clean_logits,
                        labels,
                    )
                )
        hardware_task_loss = torch.stack(task_losses).mean()
        loss = hardware_task_loss
        if clean_task_loss is not None:
            loss = loss + clean_quant_weight * clean_task_loss
        if fp_preservation_loss is not None:
            loss = loss + fp_preservation_weight * fp_preservation_loss
        if matched_logit_losses:
            loss = (
                loss + matched_logit_weight * torch.stack(matched_logit_losses).mean()
            )
        if matched_margin_losses:
            loss = (
                loss + matched_margin_weight * torch.stack(matched_margin_losses).mean()
            )
        path_output = None
        if use_path_dual:
            if clean_constraint is None:
                raise AssertionError("adaptive path constraints were not computed")
            if path_constraint_metric == "kl":
                if (
                    fp_path_distribution_loss is None
                    or not graph_path_distribution_losses
                ):
                    raise AssertionError("path KL constraints were not computed")
                fp_constraint = fp_path_distribution_loss
                graph_constraint = torch.stack(graph_path_distribution_losses).mean()
            elif path_constraint_metric == "hybrid":
                if fp_constraint is None or not graph_path_distribution_losses:
                    raise AssertionError("hybrid path constraints were not computed")
                graph_constraint = torch.stack(graph_path_distribution_losses).mean()
            else:
                if fp_constraint is None or not graph_path_constraints:
                    raise AssertionError("path loss constraints were not computed")
                graph_constraint = torch.stack(graph_path_constraints).mean()
            constraints = torch.stack(
                (fp_constraint, clean_constraint, graph_constraint)
            )
            dual_weights = path_dual_weights.detach().to(constraints)
            loss = loss + torch.dot(dual_weights, constraints)
            path_output = PathConstrainedQATOutput(
                loss=loss,
                hardware_task_loss=hardware_task_loss,
                constraint_metric=path_constraint_metric,
                fp_constraint=fp_constraint,
                clean_constraint=clean_constraint,
                graph_constraint=graph_constraint,
            )
        if excess_losses:
            loss = loss + cvar_weight * empirical_cvar(
                torch.cat(excess_losses), tau=cvar_tau
            )
            if path_output is not None:
                path_output = replace(path_output, loss=loss)
        return path_output if path_output is not None else loss
    finally:
        set_qat_config(model, primary_config)
        for module, training in comparison_training_states:
            module.training = training


def weight_kurtosis_loss(
    model: torch.nn.Module, *, reduction: str = "mean"
) -> torch.Tensor:
    from imc_challenge.qat import QATWrapper

    losses = []
    for module in model.modules():
        if not isinstance(module, QATWrapper):
            continue
        weight = module._quantize_weight(module.module.weight)
        centered = weight - weight.mean()
        std = centered.std(unbiased=False).clamp_min(1e-6)
        losses.append(torch.mean((centered / std).pow(4)))
    if not losses:
        return torch.zeros((), device=next(model.parameters()).device)
    stacked = torch.stack(losses)
    if reduction == "mean":
        return stacked.mean()
    if reduction == "sum":
        return stacked.sum()
    raise ValueError(f"unsupported kurtosis reduction: {reduction}")


def execution_path_coverage(
    coverage_details: dict[str, object],
    *,
    digital_layer_names: tuple[str, ...],
) -> dict[str, int | float]:
    layers = coverage_details.get("layers")
    if not isinstance(layers, list):
        raise ValueError("coverage details must contain layer rows")
    wrapped = [row for row in layers if bool(row["wrapped"])]
    wrapped_names = {str(row["layer_name"]) for row in wrapped}
    digital_names = set(digital_layer_names)
    missing = digital_names - wrapped_names
    if missing:
        raise ValueError(
            "digital execution paths are absent from coverage rows: "
            + ", ".join(sorted(missing))
        )

    mapped = [row for row in wrapped if str(row["layer_name"]) not in digital_names]
    digital = [row for row in wrapped if str(row["layer_name"]) in digital_names]
    mapped_parameters = sum(int(row["parameters"]) for row in mapped)
    mapped_macs = sum(int(row["macs"]) for row in mapped)
    digital_parameters = sum(int(row["parameters"]) for row in digital)
    digital_macs = sum(int(row["macs"]) for row in digital)
    module_denominator = int(coverage_details["quantizable_modules"])
    parameter_denominator = int(coverage_details["quantizable_parameters"])
    mac_denominator = int(coverage_details["profiled_macs"])
    return {
        "mapped_modules": len(mapped),
        "mapped_module_ratio": (
            len(mapped) / module_denominator if module_denominator else 1.0
        ),
        "mapped_parameters": mapped_parameters,
        "mapped_parameter_ratio": (
            mapped_parameters / parameter_denominator if parameter_denominator else 1.0
        ),
        "mapped_macs": mapped_macs,
        "mapped_mac_ratio": mapped_macs / mac_denominator if mac_denominator else 1.0,
        "digital_quantized_modules": len(digital),
        "digital_quantized_parameters": digital_parameters,
        "digital_quantized_macs": digital_macs,
    }


def main() -> None:
    args = build_argparser().parse_args()
    data_protocol = validate_data_protocol(args)
    validate_raoq_protocol(args)
    validate_range_selection(args)
    validate_adaptive_path_dual(args)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    training_amp_dtype = resolve_training_amp_dtype(args.training_amp_dtype)
    calibration_batch_size = resolve_calibration_batch_size(
        args.batch_size,
        args.calibration_batch_size,
    )
    if training_amp_dtype is not None and device.type != "cuda":
        raise ValueError("training AMP currently requires a CUDA device")
    model_path = resolve_path(args.model_path)
    processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)

    def collate(raw_batch):
        images, labels, paths = zip(*raw_batch)
        inputs = processor(images=list(images), return_tensors="pt")
        return (
            inputs,
            torch.tensor(labels, dtype=torch.long),
            [str(path) for path in paths],
        )

    val_dataset = select_subset(
        ImageNetTxtDataset(args.val_root, args.val_label_file),
        args.val_limit,
        args.seed,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=lambda batch: batch,
        pin_memory=device.type == "cuda",
    )
    model = make_model(model_path, args.init).to(device)
    teacher = None
    if args.mode == "qat_finetune" and (
        args.distill_weight > 0.0
        or args.fp_preservation_weight > 0.0
        or args.adaptive_path_dual
    ):
        teacher = make_model(model_path, "pretrained").to(device).eval()
        for param in teacher.parameters():
            param.requires_grad = False
    protected_patterns = parse_patterns(args.protect_layer_patterns)
    primary_qat_config = make_qat_config(args, args.alpha)
    wrap_qat_model(
        model,
        primary_qat_config,
        exclude_name_patterns=protected_patterns,
    )
    digital_boundary_layer_names = (
        mark_boundary_layers_digital(model) if args.digital_boundary_layers else ()
    )
    initial_state_provenance = (
        load_initial_model_state(model, args.initial_model_state)
        if args.initial_model_state is not None
        else {}
    )
    if args.raoq_protocol_stage in {"adc", "adc_eval"}:
        validate_lsq_weight_scale_checkpoint(model)
    profile_raw_batch = next(iter(val_loader))[:1]
    profile_inputs, _, _ = collate(profile_raw_batch)
    profile_inputs = {
        key: value.to(device, non_blocking=True)
        for key, value in profile_inputs.items()
    }
    if primary_qat_config.linear_input_granularity == "static":
        set_qat_config(
            model,
            clean_qat_config(
                replace(
                    primary_qat_config,
                    linear_input_granularity="tensor",
                    adc_range_model="absolute",
                )
            ),
        )
    coverage_details = coverage_profile(
        model,
        example_kwargs=profile_inputs,
        wrapper_types=(QATWrapper,),
        target_types=DEFAULT_QAT_TARGET_TYPES,
    )
    set_qat_config(model, primary_qat_config)
    reset_hardware_random_states(model)
    coverage = {
        key: value for key, value in coverage_details.items() if key != "layers"
    }
    coverage.update(
        execution_path_coverage(
            coverage_details,
            digital_layer_names=digital_boundary_layer_names,
        )
    )
    adc_semantics = (
        "bpbs_unsigned_count"
        if args.aimc_datapath == "jia_bpbs"
        else (
            "generic_mapped_partial_sum"
            if primary_qat_config.adc_range_model == "mapped"
            else "generic_signed_partial_sum"
        )
    )
    trace = RunTrace.create(
        args.results_dir,
        f"imagenet-qat-{args.mode}-{args.backend}",
        vars(args)
        | {
            "adc_semantics": adc_semantics,
            "calibration_batch_size_effective": calibration_batch_size,
            "data_protocol": data_protocol,
            "digital_boundary_layer_names": digital_boundary_layer_names,
            "effective_hardware_config": asdict(primary_qat_config),
            **initial_state_provenance,
        }
        | coverage,
    )
    trace.write_csv("coverage_layers.csv", coverage_details["layers"])
    trace.write_json("coverage_summary.json", coverage)
    trace.write_dataset_manifest(
        "imagenet-val",
        args.val_root,
        sample_records(val_dataset, max_samples=args.manifest_limit),
        total_samples=len(val_dataset),
    )
    runtime_rows: list[dict[str, str | int | float]] = []

    checkpoint_range_rows = checkpoint_input_range_rows(
        model,
        args,
        primary_qat_config,
    )
    if primary_qat_config.linear_input_granularity == "static":
        trace.write_json(
            "input_range_source.json",
            {"source": args.static_input_range_source} | initial_state_provenance,
        )

    if (
        primary_qat_config.linear_input_granularity == "static"
        and checkpoint_range_rows is None
    ):
        if args.input_range_calibration_batches <= 0:
            raise ValueError("input-range-calibration-batches must be positive")
        if args.input_range_std_alpha <= 0.0:
            raise ValueError("input-range-std-alpha must be positive")
        if not 0.0 < args.input_range_calibration_quantile <= 1.0:
            raise ValueError("input-range-calibration-quantile must be in (0, 1]")
        if args.input_range_observer_max_samples <= 0:
            raise ValueError("input-range-observer-max-samples must be positive")
        input_range_dataset = select_subset(
            ImageNetTxtDataset(args.train_root, args.train_label_file),
            args.train_limit,
            args.seed,
        )
        input_range_loader = DataLoader(
            input_range_dataset,
            batch_size=calibration_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=lambda batch: batch,
            pin_memory=device.type == "cuda",
        )
        trace.write_json(
            "input_range_calibration_dataset_manifest.json",
            {
                "name": "imagenet-train-input-range-calibration",
                "root": args.train_root,
                "num_samples": len(input_range_dataset),
                "max_batches": args.input_range_calibration_batches,
                "batch_size": calibration_batch_size,
                "samples": sample_records(
                    input_range_dataset, max_samples=args.manifest_limit
                ),
            },
        )
        start_input_range_calibration(
            model,
            args.input_range_std_alpha,
            args.input_range_calibration_quantile,
            args.input_range_observer_max_samples,
        )
        set_qat_config(model, clean_qat_config(primary_qat_config))
        model.eval()
        input_range_items = 0
        input_range_started = start_runtime_phase(device)
        with torch.no_grad():
            for raw_batch in islice(
                input_range_loader, args.input_range_calibration_batches
            ):
                input_range_items += len(raw_batch)
                inputs, _, _ = collate(raw_batch)
                inputs = {
                    key: value.to(device, non_blocking=True)
                    for key, value in inputs.items()
                }
                model(**inputs)
        finish_input_range_calibration(model)
        runtime_rows.append(
            finish_runtime_phase(
                phase="input_range_calibration",
                epoch=-1,
                num_items=input_range_items,
                started_at=input_range_started,
                device=device,
            )
        )
        trace.write_csv("input_range_calibration.csv", input_range_summaries(model))
        set_qat_config(model, primary_qat_config)
        reset_hardware_random_states(model)
    elif checkpoint_range_rows is not None:
        trace.write_csv("input_range_calibration.csv", checkpoint_range_rows)

    if args.calibrate_raoq_a_shift_ranges:
        if args.input_range_calibration_batches <= 0:
            raise ValueError("input-range-calibration-batches must be positive")
        if args.input_range_std_alpha <= 0.0:
            raise ValueError("input-range-std-alpha must be positive")
        if not 0.0 < args.input_range_calibration_quantile <= 1.0:
            raise ValueError("input-range-calibration-quantile must be in (0, 1]")
        if args.input_range_observer_max_samples <= 0:
            raise ValueError("input-range-observer-max-samples must be positive")
        raoq_range_dataset = select_subset(
            ImageNetTxtDataset(args.train_root, args.train_label_file),
            args.train_limit,
            args.seed,
        )
        raoq_range_loader = DataLoader(
            raoq_range_dataset,
            batch_size=calibration_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=lambda batch: batch,
            pin_memory=device.type == "cuda",
        )
        trace.write_json(
            "raoq_a_shift_range_calibration_dataset_manifest.json",
            {
                "name": "imagenet-train-raoq-a-shift-range-calibration",
                "root": args.train_root,
                "num_samples": len(raoq_range_dataset),
                "max_batches": args.input_range_calibration_batches,
                "batch_size": calibration_batch_size,
                "samples": sample_records(
                    raoq_range_dataset, max_samples=args.manifest_limit
                ),
            },
        )
        start_input_range_calibration(
            model,
            args.input_range_std_alpha,
            args.input_range_calibration_quantile,
            args.input_range_observer_max_samples,
            preserve_input_range=True,
            raoq_only=True,
        )
        set_qat_config(model, clean_qat_config(primary_qat_config))
        model.eval()
        raoq_range_items = 0
        raoq_range_started = start_runtime_phase(device)
        with torch.no_grad():
            for raw_batch in islice(
                raoq_range_loader, args.input_range_calibration_batches
            ):
                raoq_range_items += len(raw_batch)
                inputs, _, _ = collate(raw_batch)
                inputs = {
                    key: value.to(device, non_blocking=True)
                    for key, value in inputs.items()
                }
                model(**inputs)
        finish_input_range_calibration(model, raoq_only=True)
        runtime_rows.append(
            finish_runtime_phase(
                phase="raoq_a_shift_range_calibration",
                epoch=-1,
                num_items=raoq_range_items,
                started_at=raoq_range_started,
                device=device,
            )
        )
        trace.write_csv(
            "raoq_a_shift_range_calibration.csv",
            [row for row in input_range_summaries(model) if "raoq_a_shift_min" in row],
        )
        set_qat_config(model, primary_qat_config)
        reset_hardware_random_states(model)

    trace.write_json(
        "activation_quantizer_contract.json",
        activation_quantizer_contract(model),
    )

    if args.calibrate_adc_gain_shifts:
        if args.range_calibration_batches <= 0:
            raise ValueError("range-calibration-batches must be positive")
        if (
            args.range_projected_weight < 0.0
            or args.range_saturation_weight < 0.0
            or args.range_reconstruction_weight < 0.0
            or args.range_cost_weight < 0.0
        ):
            raise ValueError("range calibration penalty weights must be nonnegative")
        if args.range_global_temperature <= 0.0:
            raise ValueError("range-global-temperature must be positive")
        calibration_dataset = select_subset(
            ImageNetTxtDataset(args.train_root, args.train_label_file),
            args.train_limit,
            args.seed,
        )
        calibration_loader = DataLoader(
            calibration_dataset,
            batch_size=calibration_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=lambda batch: batch,
            pin_memory=device.type == "cuda",
        )
        trace.write_json(
            "range_calibration_dataset_manifest.json",
            {
                "name": "imagenet-train-range-calibration",
                "root": args.train_root,
                "num_samples": len(calibration_dataset),
                "max_batches": args.range_calibration_batches,
                "batch_size": calibration_batch_size,
                "samples": sample_records(
                    calibration_dataset, max_samples=args.manifest_limit
                ),
            },
        )

        range_started = start_runtime_phase(device)
        calibration_batches = list(
            islice(calibration_loader, args.range_calibration_batches)
        )
        range_items = sum(len(raw_batch) for raw_batch in calibration_batches)

        def collate_calibration_batch(raw_batch):
            inputs, labels, _ = collate(raw_batch)
            inputs = {
                key: value.to(device, non_blocking=True)
                for key, value in inputs.items()
            }
            labels = labels.to(device, non_blocking=True)
            return inputs, labels

        def calibration_loss(active_model, raw_batch):
            inputs, labels = collate_calibration_batch(raw_batch)
            return F.cross_entropy(active_model(**inputs).logits, labels)

        global_loss_closure = None
        if (
            args.range_selection_mode == "global_replay"
            and args.range_global_objective == "matched_kl"
        ):
            clean_logits_by_batch: dict[int, torch.Tensor] = {}
            training_states = {module: module.training for module in model.modules()}
            set_qat_config(model, clean_qat_config(primary_qat_config))
            model.eval()
            with torch.no_grad():
                for raw_batch in calibration_batches:
                    inputs, _ = collate_calibration_batch(raw_batch)
                    clean_logits_by_batch[id(raw_batch)] = model(
                        **inputs
                    ).logits.detach()
            for module, training in training_states.items():
                module.training = training
            set_qat_config(model, primary_qat_config)
            reset_hardware_random_states(model)

            def matched_global_loss(active_model, raw_batch):
                inputs, labels = collate_calibration_batch(raw_batch)
                return range_global_replay_loss(
                    active_model(**inputs).logits,
                    labels,
                    objective=args.range_global_objective,
                    clean_logits=clean_logits_by_batch[id(raw_batch)],
                    temperature=args.range_global_temperature,
                )

            global_loss_closure = matched_global_loss

        calibration_rows = calibrate_model_gain_shifts(
            model,
            calibration_batches,
            loss_closure=calibration_loss,
            global_loss_closure=global_loss_closure,
            clean_config=clean_qat_config(primary_qat_config),
            hardware_config=range_calibration_hardware_config(
                primary_qat_config,
                adc_placement=(
                    None
                    if args.range_calibration_adc_placement == "primary"
                    else args.range_calibration_adc_placement
                ),
            ),
            gain_shifts=parse_int_list(args.adc_gain_shift_candidates),
            projected_weight=args.range_projected_weight,
            saturation_weight=args.range_saturation_weight,
            reconstruction_weight=args.range_reconstruction_weight,
            cost_weight=args.range_cost_weight,
            observer_max_samples=args.range_observer_max_samples,
            score_normalization=args.range_score_normalization,
            selection_mode=args.range_selection_mode,
            local_nmse_budget=args.range_local_nmse_budget,
            saturation_budget=args.range_saturation_budget,
            global_min_improvement=args.range_global_min_improvement,
            global_search=args.range_global_search,
            global_baseline=args.range_global_baseline,
            global_guard_batches=args.range_global_guard_batches,
            global_max_sweeps=args.range_global_max_sweeps,
        )
        runtime_rows.append(
            finish_runtime_phase(
                phase="range_calibration",
                epoch=-1,
                num_items=range_items,
                started_at=range_started,
                device=device,
            )
        )
        trace.write_csv("range_calibration.csv", calibration_rows)
        trace.write_json(
            "adc_gain_shifts.json",
            {
                str(row["layer_name"]): int(row["gain_shift"])
                for row in calibration_rows
                if row["selected"]
            },
        )
        set_qat_config(model, primary_qat_config)
        reset_hardware_random_states(model)

    if args.mode == "qat_finetune":
        train_dataset = select_subset(
            ImageNetTxtDataset(args.train_root, args.train_label_file),
            args.train_limit,
            args.seed,
        )
        trace.write_json(
            "train_dataset_manifest.json",
            {
                "name": "imagenet-train",
                "root": args.train_root,
                "num_samples": len(train_dataset),
                "samples": sample_records(
                    train_dataset, max_samples=args.manifest_limit
                ),
            },
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=lambda batch: batch,
            pin_memory=device.type == "cuda",
        )
        optimizer = make_optimizer(
            qat_optimizer_parameter_groups(
                model,
                classifier_only=args.classifier_only,
                base_lr=args.lr,
                weight_scale_lr_factor=args.weight_scale_lr_factor,
                activation_qparam_lr_factor=args.activation_qparam_lr_factor,
            ),
            name=args.optimizer,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
        scheduler = make_lr_scheduler(
            optimizer,
            name=args.lr_scheduler,
            total_steps=args.epochs * len(train_loader),
        )
        bitaug_bits = parse_int_list(args.adc_bitaug_bits)
        validate_training_auxiliaries(args, bitaug_bits)
        bitaug_generator = torch.Generator().manual_seed(args.seed + 0xB17A9)
        total_training_steps = args.epochs * len(train_loader)
        clipaug_factors = parse_float_list(args.adc_clipaug_factors)
        hardware_seeds = parse_int_list(args.static_hardware_seeds)
        path_dual_weights = None
        path_dual_targets = None
        if args.adaptive_path_dual:
            path_dual_weights = torch.full(
                (3,),
                args.path_dual_initial_weight,
                device=device,
                dtype=torch.float32,
            )
            path_dual_targets = torch.tensor(
                (
                    args.path_fp_target,
                    args.path_clean_target,
                    args.path_graph_target,
                ),
                device=device,
                dtype=torch.float32,
            )
        if args.hardware_states_per_batch <= 0:
            raise ValueError("hardware-states-per-batch must be positive")
        if args.cvar_weight < 0.0:
            raise ValueError("cvar-weight must be nonnegative")
        if args.fp_preservation_weight < 0.0:
            raise ValueError("fp-preservation-weight must be nonnegative")
        if args.clean_quant_weight < 0.0:
            raise ValueError("clean-quant-weight must be nonnegative")
        if args.matched_logit_weight < 0.0:
            raise ValueError("matched-logit-weight must be nonnegative")
        if args.backend != "aimc" and (
            args.hardware_states_per_batch > 1
            or args.cvar_weight
            or args.clean_quant_weight
            or args.fp_preservation_weight
            or args.matched_logit_weight
            or args.adaptive_path_dual
        ):
            raise ValueError(
                "multi-state risk and path preservation currently require backend=aimc"
            )
        for epoch in range(args.epochs):
            alpha = (
                args.alpha * float(epoch + 1) / max(args.epochs, 1)
                if args.progressive_alpha
                else args.alpha
            )
            primary_qat_config = make_qat_config(args, alpha)
            set_qat_config(model, primary_qat_config)
            if args.training_module_mode == "train":
                model.train()
            else:
                model.eval()
            total_loss = 0.0
            total = 0
            path_constraint_sum = torch.zeros(3, device=device)
            path_constraint_batches = 0
            train_started = start_runtime_phase(device)
            for step, raw_batch in enumerate(train_loader):
                inputs, labels, _ = collate(raw_batch)
                inputs = {
                    key: value.to(device, non_blocking=True)
                    for key, value in inputs.items()
                }
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with training_autocast(device, training_amp_dtype):
                    teacher_logits = None
                    if teacher is not None:
                        with torch.no_grad():
                            teacher_logits = teacher(**inputs).logits
                    global_step = epoch * len(train_loader) + step
                    use_multi_state = (
                        args.hardware_states_per_batch > 1
                        or args.cvar_weight > 0.0
                        or args.clean_quant_weight > 0.0
                        or args.fp_preservation_weight > 0.0
                        or args.matched_logit_weight > 0.0
                        or args.matched_margin_weight > 0.0
                        or args.adaptive_path_dual
                    )
                    path_output = None
                    if use_multi_state:
                        hardware_configs = build_hardware_state_configs(
                            primary_qat_config,
                            states_per_batch=args.hardware_states_per_batch,
                            hardware_seeds=hardware_seeds,
                            range_jitter=args.hardware_state_range_jitter,
                            global_step=global_step,
                        )
                        multi_state_output = compute_multi_state_qat_loss(
                            model,
                            inputs,
                            labels,
                            primary_config=primary_qat_config,
                            hardware_configs=hardware_configs,
                            teacher_logits=teacher_logits,
                            ce_weight=args.ce_weight,
                            distill_weight=args.distill_weight,
                            temperature=args.distill_temperature,
                            clean_quant_weight=args.clean_quant_weight,
                            fp_preservation_weight=args.fp_preservation_weight,
                            matched_logit_weight=args.matched_logit_weight,
                            matched_margin_weight=args.matched_margin_weight,
                            cvar_weight=args.cvar_weight,
                            cvar_tau=args.cvar_tau,
                            path_dual_weights=path_dual_weights,
                            path_constraint_metric=args.path_constraint_metric,
                            path_margin_floor=args.path_margin_floor,
                        )
                        if args.adaptive_path_dual:
                            if not isinstance(
                                multi_state_output, PathConstrainedQATOutput
                            ):
                                raise AssertionError(
                                    "path-constrained QAT output is missing"
                                )
                            path_output = multi_state_output
                            loss = multi_state_output.loss
                        else:
                            if not torch.is_tensor(multi_state_output):
                                raise AssertionError(
                                    "multi-state QAT returned metadata"
                                )
                            loss = multi_state_output
                    else:
                        logits = model(**inputs).logits
                        loss = compute_qat_loss(
                            logits,
                            labels,
                            teacher_logits=teacher_logits,
                            ce_weight=args.ce_weight,
                            distill_weight=args.distill_weight,
                            temperature=args.distill_temperature,
                        )
                    if args.w_reshape_weight:
                        loss = (
                            args.w_reshape_weight
                            * weight_kurtosis_loss(
                                model, reduction=args.w_reshape_reduction
                            )
                            + loss
                        )
                    if args.adc_bitaug_weight and bitaug_bits:
                        bit = select_bitaug_bit(
                            bitaug_bits,
                            global_step,
                            args.adc_bitaug_sampling,
                            bitaug_generator,
                        )
                        bitaug_weight = scheduled_auxiliary_weight(
                            args.adc_bitaug_weight,
                            args.adc_bitaug_schedule,
                            global_step,
                            total_training_steps,
                        )
                        try:
                            set_qat_config(
                                model, replace(primary_qat_config, adc_bits=bit)
                            )
                            aug_logits = model(**inputs).logits
                            aug_loss = compute_qat_loss(
                                aug_logits,
                                labels,
                                teacher_logits=teacher_logits,
                                ce_weight=args.ce_weight,
                                distill_weight=args.distill_weight,
                                temperature=args.distill_temperature,
                            )
                            loss = loss + bitaug_weight * aug_loss
                        finally:
                            set_qat_config(model, primary_qat_config)
                    if (
                        args.adc_clipaug_weight
                        and clipaug_factors
                        and primary_qat_config.adc_clip is not None
                    ):
                        factor = clipaug_factors[
                            (epoch * len(train_loader) + step) % len(clipaug_factors)
                        ]
                        set_qat_config(
                            model,
                            replace(
                                primary_qat_config,
                                adc_clip=primary_qat_config.adc_clip * factor,
                            ),
                        )
                        try:
                            aug_logits = model(**inputs).logits
                            aug_loss = compute_qat_loss(
                                aug_logits,
                                labels,
                                teacher_logits=teacher_logits,
                                ce_weight=args.ce_weight,
                                distill_weight=args.distill_weight,
                                temperature=args.distill_temperature,
                            )
                            loss = loss + args.adc_clipaug_weight * aug_loss
                        finally:
                            set_qat_config(model, primary_qat_config)
                loss.backward()
                optimizer.step()
                if path_output is not None:
                    if path_dual_weights is None or path_dual_targets is None:
                        raise AssertionError("path dual state is missing")
                    path_constraints = torch.stack(
                        (
                            path_output.fp_constraint,
                            path_output.clean_constraint,
                            path_output.graph_constraint,
                        )
                    ).detach()
                    update_path_dual_weights(
                        path_dual_weights,
                        path_constraints,
                        path_dual_targets,
                        learning_rate=args.path_dual_lr,
                        max_weight=args.path_dual_max_weight,
                    )
                    path_constraint_sum.add_(path_constraints)
                    path_constraint_batches += 1
                scheduler.step()
                total_loss += float(loss.item()) * labels.numel()
                total += labels.numel()
            runtime_rows.append(
                finish_runtime_phase(
                    phase="train",
                    epoch=epoch,
                    num_items=total,
                    started_at=train_started,
                    device=device,
                )
            )
            set_qat_config(model, primary_qat_config)
            metrics = None
            if should_run_validation(
                epoch=epoch,
                epochs=args.epochs,
                frequency=args.validation_frequency,
            ):
                if args.record_adc_metrics and args.backend == "aimc":
                    enable_adc_observers(
                        model, max_samples=args.adc_observer_max_samples
                    )
                validation_started = start_runtime_phase(device)
                metrics = evaluate_classifier(model, val_loader, device, collate)
                runtime_rows.append(
                    finish_runtime_phase(
                        phase="validation",
                        epoch=epoch,
                        num_items=int(metrics["num_samples"]),
                        started_at=validation_started,
                        device=device,
                    )
                )
                if args.record_adc_metrics and args.backend == "aimc":
                    adc_rows = adc_observer_summaries(model)
                    trace.write_csv(f"adc_layer_metrics_epoch_{epoch}.csv", adc_rows)
                    trace.write_csv("adc_layer_metrics.csv", adc_rows)
                    disable_adc_observers(model)
            path_metrics = {}
            if path_dual_weights is not None and path_dual_targets is not None:
                mean_constraints = path_constraint_sum / max(path_constraint_batches, 1)
                weight_values = path_dual_weights.detach().cpu().tolist()
                target_values = path_dual_targets.detach().cpu().tolist()
                constraint_values = mean_constraints.detach().cpu().tolist()
                path_metrics = {
                    "path_dual_fp_weight": weight_values[0],
                    "path_dual_clean_weight": weight_values[1],
                    "path_dual_graph_weight": weight_values[2],
                    "path_fp_constraint_mean": constraint_values[0],
                    "path_clean_constraint_mean": constraint_values[1],
                    "path_graph_constraint_mean": constraint_values[2],
                }
                path_state = {
                    "epoch": epoch,
                    "constraint_metric": args.path_constraint_metric,
                    "constraint_batches": path_constraint_batches,
                    "weights": {
                        "fp": weight_values[0],
                        "clean": weight_values[1],
                        "graph": weight_values[2],
                    },
                    "targets": {
                        "fp": target_values[0],
                        "clean": target_values[1],
                        "graph": target_values[2],
                    },
                    "mean_constraints": {
                        "fp": constraint_values[0],
                        "clean": constraint_values[1],
                        "graph": constraint_values[2],
                    },
                }
                trace.write_json(f"path_dual_state_epoch_{epoch}.json", path_state)
                trace.write_json("path_dual_state.json", path_state)
            if metrics is not None:
                trace.append_metric(
                    {
                        "epoch": epoch,
                        "alpha": alpha,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "train_loss": total_loss / max(total, 1),
                        **path_metrics,
                        **coverage,
                        **metrics,
                    }
                )
                print({"epoch": epoch, "alpha": alpha, **metrics})
            else:
                print(
                    {
                        "epoch": epoch,
                        "alpha": alpha,
                        "train_loss": total_loss / max(total, 1),
                        "validation": "skipped",
                    }
                )
    else:
        if args.record_adc_metrics and args.backend == "aimc":
            enable_adc_observers(model, max_samples=args.adc_observer_max_samples)
        validation_started = start_runtime_phase(device)
        metrics = evaluate_classifier(model, val_loader, device, collate)
        runtime_rows.append(
            finish_runtime_phase(
                phase="validation",
                epoch=-1,
                num_items=int(metrics["num_samples"]),
                started_at=validation_started,
                device=device,
            )
        )
        if args.record_adc_metrics and args.backend == "aimc":
            trace.write_csv("adc_layer_metrics.csv", adc_observer_summaries(model))
            disable_adc_observers(model)
        trace.append_metric(
            {"epoch": -1, "alpha": args.alpha, "train_loss": 0.0, **coverage, **metrics}
        )
        print(metrics)

    trace.write_csv("runtime_metrics.csv", runtime_rows)
    trace.write_json(
        "activation_quantizer_contract_final.json",
        activation_quantizer_contract(model),
    )
    if args.save_checkpoint:
        torch.save(model.state_dict(), trace.run_dir / "model_state.pt")
    trace.finalize()
    print(f"run_dir={trace.run_dir}")


if __name__ == "__main__":
    main()
