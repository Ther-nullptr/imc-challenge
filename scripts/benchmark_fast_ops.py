#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from imc_challenge.fast_ops import fused_fake_quant_cubic, has_triton_fast_ops
from imc_challenge.nonlinearity import cubic_nonlinearity
from imc_challenge.quantization import fake_quantize


def bench(fn, x, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn(x)
    if x.is_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn(x)
    if x.is_cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0 / iters


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark QAT fused fake-quant+cubic op.")
    parser.add_argument("--shape", default="64,197,768")
    parser.add_argument("--bits", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--cubic-granularity", choices=("tensor", "channel"), default="tensor")
    parser.add_argument("--channel-axis", type=int, default=1)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    shape = tuple(int(v) for v in args.shape.split(","))
    x = torch.randn(shape, device=device)

    def fallback(t):
        return cubic_nonlinearity(
            fake_quantize(t, args.bits),
            alpha=args.alpha,
            granularity=args.cubic_granularity,
            channel_axis=args.channel_axis,
        )

    def fused(t):
        return fused_fake_quant_cubic(
            t,
            args.bits,
            args.alpha,
            cubic_granularity=args.cubic_granularity,
            channel_axis=args.channel_axis,
        )

    fallback_ms = bench(fallback, x, args.warmup, args.iters)
    fused_ms = bench(fused, x, args.warmup, args.iters)
    speedup = fallback_ms / fused_ms if fused_ms > 0 else float("inf")
    print(
        {
            "shape": shape,
            "bits": args.bits,
            "alpha": args.alpha,
            "cubic_granularity": args.cubic_granularity,
            "channel_axis": args.channel_axis,
            "triton": has_triton_fast_ops(),
            "fallback_ms": fallback_ms,
            "fused_ms": fused_ms,
            "speedup": speedup,
        }
    )


if __name__ == "__main__":
    main()
