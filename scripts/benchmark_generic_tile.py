#!/usr/bin/env python
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from imc_challenge.cim_simulator import (
    CIMConfig,
    analog_tile_linear_reference,
    analog_tile_linear_vectorized,
)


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


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark reference and vectorized generic tile ADC operators."
    )
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--input-features", type=int, default=768)
    parser.add_argument("--output-features", type=int, default=768)
    parser.add_argument("--tile-rows", type=int, default=128)
    parser.add_argument("--adc-bits", type=int, default=6)
    parser.add_argument("--adc-step", type=float, default=1.0)
    parser.add_argument(
        "--adc-rounding",
        choices=("nearest", "floor"),
        default="nearest",
    )
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--ir-drop", type=float, default=0.0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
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
    generator = torch.Generator(device=device).manual_seed(args.seed)
    x = torch.randn(
        args.batch,
        args.tokens,
        args.input_features,
        device=device,
        generator=generator,
    )
    weight = torch.randn(
        args.output_features,
        args.input_features,
        device=device,
        generator=generator,
    )
    config = CIMConfig(
        tile_rows=args.tile_rows,
        adc_bits=args.adc_bits,
        adc_mode="fixed",
        adc_step=args.adc_step,
        adc_rounding=args.adc_rounding,
        alpha=args.alpha,
        ir_drop=args.ir_drop,
        seed=args.seed,
    )

    with torch.inference_mode():
        reference = analog_tile_linear_reference(x, weight, None, config)
        vectorized = analog_tile_linear_vectorized(x, weight, None, config)
        max_abs_error = float((reference - vectorized).abs().max().item())
        max_relative_error = float(
            ((reference - vectorized).abs() / reference.abs().clamp_min(1.0))
            .max()
            .item()
        )
        if not torch.allclose(reference, vectorized, atol=2e-4, rtol=1e-5):
            raise RuntimeError(
                f"vectorized generic tile parity failed: max_abs={max_abs_error}, "
                f"max_relative={max_relative_error}"
            )
        reference_ms = benchmark(
            lambda: analog_tile_linear_reference(x, weight, None, config),
            warmup=args.warmup,
            iterations=args.iterations,
            device=device,
        )
        vectorized_ms = benchmark(
            lambda: analog_tile_linear_vectorized(x, weight, None, config),
            warmup=args.warmup,
            iterations=args.iterations,
            device=device,
        )

    result = {
        "benchmark_scope": "operator_forward_only",
        "hardware_instance": "generic_tile",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU",
        "shape": [
            args.batch,
            args.tokens,
            args.input_features,
            args.output_features,
        ],
        "tile_rows": args.tile_rows,
        "adc_bits": args.adc_bits,
        "adc_step": args.adc_step,
        "adc_rounding": args.adc_rounding,
        "alpha": args.alpha,
        "ir_drop": args.ir_drop,
        "reference_ms": reference_ms,
        "vectorized_ms": vectorized_ms,
        "speedup": reference_ms / vectorized_ms,
        "max_abs_error": max_abs_error,
        "max_relative_error": max_relative_error,
    }
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
