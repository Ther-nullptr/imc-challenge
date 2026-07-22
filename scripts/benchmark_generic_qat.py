#!/usr/bin/env python
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from imc_challenge.cim_simulator import CIMConfig, analog_tile_linear_vectorized


def full_graph_forward(
    x: torch.Tensor, weight: torch.Tensor, config: CIMConfig
) -> torch.Tensor:
    return analog_tile_linear_vectorized(x, weight, None, config)


def detached_ste_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    config: CIMConfig,
    *,
    hardware_output: torch.Tensor | None = None,
) -> torch.Tensor:
    if config.alpha or config.ir_drop:
        raise ValueError("detached linear STE requires alpha=0 and ir_drop=0")
    if hardware_output is None:
        with torch.no_grad():
            hardware_output = analog_tile_linear_vectorized(x, weight, None, config)
    surrogate = F.linear(x, weight)
    merged = surrogate.float() + (
        hardware_output.float() - surrogate.float()
    ).detach()
    return merged.to(dtype=surrogate.dtype)


def training_step(forward, x, weight, config) -> None:
    x.grad = None
    weight.grad = None
    output = forward(x, weight, config)
    output.float().square().mean().backward()


def benchmark(function, *, warmup: int, iterations: int, device: torch.device) -> float:
    for _ in range(warmup):
        function()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(iterations):
        function()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - start) * 1000.0 / iterations


def peak_memory_bytes(function, *, device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    function()
    torch.cuda.synchronize(device)
    return int(torch.cuda.max_memory_allocated(device) - baseline)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark full ADC autograd against the equivalent linear STE."
    )
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--input-features", type=int, default=5632)
    parser.add_argument("--output-features", type=int, default=2048)
    parser.add_argument("--tile-rows", type=int, default=128)
    parser.add_argument("--adc-bits", type=int, default=6)
    parser.add_argument("--adc-clip", type=float, default=4.0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument(
        "--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    if args.iterations <= 0 or args.warmup < 0:
        raise ValueError("iterations must be positive and warmup must be nonnegative")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]
    if device.type != "cuda":
        dtype = torch.float32
    generator = torch.Generator(device=device).manual_seed(args.seed)
    x = torch.randn(
        args.batch,
        args.tokens,
        args.input_features,
        device=device,
        dtype=dtype,
        generator=generator,
        requires_grad=True,
    )
    weight = torch.randn(
        args.output_features,
        args.input_features,
        device=device,
        dtype=dtype,
        generator=generator,
        requires_grad=True,
    )
    config = CIMConfig(
        tile_rows=args.tile_rows,
        adc_bits=args.adc_bits,
        adc_mode="fixed",
        adc_clip=args.adc_clip,
        alpha=0.0,
        ir_drop=0.0,
        seed=args.seed,
    )

    full_output = full_graph_forward(x, weight, config)
    full_grads = torch.autograd.grad(full_output.float().square().mean(), (x, weight))
    independent_hardware_output = detached_ste_forward(x, weight, config).detach()
    hardware_replay_max_abs_error = float(
        (independent_hardware_output - full_output).abs().max().item()
    )
    detached_output = detached_ste_forward(
        x, weight, config, hardware_output=full_output.detach()
    )
    detached_grads = torch.autograd.grad(
        detached_output.float().square().mean(), (x, weight)
    )
    max_output_error = float((detached_output - full_output).abs().max().item())
    max_input_grad_error = float((detached_grads[0] - full_grads[0]).abs().max().item())
    max_weight_grad_error = float(
        (detached_grads[1] - full_grads[1]).abs().max().item()
    )
    gradient_atol = 2e-2 if dtype in {torch.bfloat16, torch.float16} else 1e-5
    gradients_match = torch.allclose(
        detached_grads[0], full_grads[0], atol=gradient_atol, rtol=1e-3
    ) and torch.allclose(
        detached_grads[1], full_grads[1], atol=gradient_atol, rtol=1e-3
    )
    if max_output_error or not gradients_match:
        raise RuntimeError(
            "detached STE parity failed: "
            f"output={max_output_error}, input_grad={max_input_grad_error}, "
            f"weight_grad={max_weight_grad_error}"
        )

    full_step = lambda: training_step(full_graph_forward, x, weight, config)
    detached_step = lambda: training_step(detached_ste_forward, x, weight, config)
    x.grad = None
    weight.grad = None
    full_graph_peak_bytes = peak_memory_bytes(full_step, device=device)
    x.grad = None
    weight.grad = None
    detached_ste_peak_bytes = peak_memory_bytes(detached_step, device=device)
    full_graph_ms = benchmark(
        full_step, warmup=args.warmup, iterations=args.iterations, device=device
    )
    detached_ste_ms = benchmark(
        detached_step, warmup=args.warmup, iterations=args.iterations, device=device
    )

    result = {
        "benchmark_scope": "operator_forward_backward",
        "hardware_instance": "generic_tile",
        "gradient_semantics": "fixed_adc_ste_alpha0_ir0",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU",
        "dtype": str(dtype).removeprefix("torch."),
        "shape": [
            args.batch,
            args.tokens,
            args.input_features,
            args.output_features,
        ],
        "tile_rows": args.tile_rows,
        "adc_bits": args.adc_bits,
        "adc_clip": args.adc_clip,
        "full_graph_ms": full_graph_ms,
        "detached_ste_ms": detached_ste_ms,
        "training_step_speedup": full_graph_ms / detached_ste_ms,
        "full_graph_peak_bytes": full_graph_peak_bytes,
        "detached_ste_peak_bytes": detached_ste_peak_bytes,
        "peak_memory_reduction_ratio": (
            1.0 - detached_ste_peak_bytes / full_graph_peak_bytes
            if full_graph_peak_bytes and detached_ste_peak_bytes is not None
            else None
        ),
        "max_output_error": max_output_error,
        "hardware_replay_max_abs_error": hardware_replay_max_abs_error,
        "max_input_grad_error": max_input_grad_error,
        "max_weight_grad_error": max_weight_grad_error,
        "gradient_atol": gradient_atol,
    }
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
