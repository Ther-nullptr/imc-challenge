#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from imc_challenge.bpbs import (
    bpbs_integer_matmul_reference,
    bpbs_integer_matmul_vectorized,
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
        description="Benchmark Jia-style BPBS reference and vectorized operators."
    )
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--input-features", type=int, default=128)
    parser.add_argument("--output-features", type=int, default=128)
    parser.add_argument("--input-bits", type=int, default=8)
    parser.add_argument("--weight-bits", type=int, default=8)
    parser.add_argument("--adc-bits", type=int, default=6)
    parser.add_argument("--tile-rows", type=int, default=63)
    parser.add_argument("--full-scale-rows", type=int, default=63)
    parser.add_argument("--max-plane-elements", type=int, default=33_554_432)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def benchmark_context(args: argparse.Namespace) -> dict[str, str | int | bool]:
    qmax = (1 << args.adc_bits) - 1
    exact_count_codebook = bool(
        args.full_scale_rows > 0
        and args.tile_rows <= args.full_scale_rows
        and qmax % args.full_scale_rows == 0
    )
    return {
        "hardware_instance": "jia_bpbs",
        "adc_semantics": "bpbs_unsigned_count",
        "benchmark_scope": "operator_forward_only",
        "prototype_physical_adc_bits": 8,
        "counterfactual_low_bit_adc": args.adc_bits != 8,
        "exact_count_codebook": exact_count_codebook,
    }


def main() -> None:
    args = build_argparser().parse_args()
    if args.iterations <= 0 or args.warmup < 0:
        raise ValueError("iterations must be positive and warmup must be nonnegative")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    x_qmin, x_qmax = -(1 << (args.input_bits - 1)), (1 << (args.input_bits - 1)) - 1
    w_qmin, w_qmax = -(1 << (args.weight_bits - 1)), (1 << (args.weight_bits - 1)) - 1
    qx = torch.randint(
        x_qmin,
        x_qmax + 1,
        (args.batch, args.tokens, args.input_features),
        dtype=torch.int32,
        device=device,
        generator=generator,
    )
    qw = torch.randint(
        w_qmin,
        w_qmax + 1,
        (args.output_features, args.input_features),
        dtype=torch.int32,
        device=device,
        generator=generator,
    )
    common = {
        "input_bits": args.input_bits,
        "weight_bits": args.weight_bits,
        "adc_bits": args.adc_bits,
        "tile_rows": args.tile_rows,
        "full_scale_rows": args.full_scale_rows,
    }

    with torch.inference_mode():
        reference = bpbs_integer_matmul_reference(qx, qw, **common)
        vectorized = bpbs_integer_matmul_vectorized(
            qx,
            qw,
            **common,
            max_plane_elements=args.max_plane_elements,
        )
        max_abs_error = float((reference - vectorized).abs().max().item())
        denominator = reference.abs().clamp_min(1.0)
        max_relative_error = float(
            ((reference - vectorized).abs() / denominator).max().item()
        )
        if not torch.allclose(reference, vectorized, atol=1e-2, rtol=1e-6):
            raise RuntimeError(
                f"vectorized BPBS failed parity: max_abs={max_abs_error}, "
                f"max_relative={max_relative_error}"
            )

        reference_ms = benchmark(
            lambda: bpbs_integer_matmul_reference(qx, qw, **common),
            warmup=args.warmup,
            iterations=args.iterations,
            device=device,
        )
        vectorized_ms = benchmark(
            lambda: bpbs_integer_matmul_vectorized(
                qx,
                qw,
                **common,
                max_plane_elements=args.max_plane_elements,
            ),
            warmup=args.warmup,
            iterations=args.iterations,
            device=device,
        )

    result = {
        **benchmark_context(args),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU",
        "shape": [args.batch, args.tokens, args.input_features, args.output_features],
        "input_bits": args.input_bits,
        "weight_bits": args.weight_bits,
        "adc_bits": args.adc_bits,
        "tile_rows": args.tile_rows,
        "full_scale_rows": args.full_scale_rows,
        "max_plane_elements": args.max_plane_elements,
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
