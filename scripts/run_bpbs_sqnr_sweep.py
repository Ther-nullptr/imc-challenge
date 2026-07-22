#!/usr/bin/env python
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from imc_challenge.bpbs import (
    bpbs_integer_matmul_vectorized,
    bpbs_read_noise_variance,
)
from imc_challenge.adc_observer import ADCObserver
from imc_challenge.quantization import quantize_symmetric
from imc_challenge.random_state import LayerRandomStream


SCENARIO_NAMES = (
    "quantization_only",
    "jssc_read_noise",
    "residual_inl_stress",
)
SUMMARY_METRICS = (
    "total_sqnr_db",
    "adc_sqnr_db",
    "adc_count_sqnr_db",
    "adc_saturation_ratio",
    "adc_code_utilization",
    "predicted_read_noise_sqnr_db",
)


def parse_int_list(value: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not values or any(item <= 0 for item in values):
        raise ValueError("integer lists must contain positive values")
    return values


def parse_seed_list(value: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not values or any(item < 0 for item in values):
        raise ValueError("hardware seeds must be nonnegative integers")
    return values


def parse_scenarios(value: str) -> tuple[str, ...]:
    scenarios = tuple(item.strip() for item in value.split(",") if item.strip())
    invalid = [item for item in scenarios if item not in SCENARIO_NAMES]
    if not scenarios or invalid:
        raise ValueError(
            f"scenarios must be selected from {', '.join(SCENARIO_NAMES)}; "
            f"invalid={invalid}"
        )
    return scenarios


def _mean_std(values: list[float]) -> tuple[float, float]:
    if all(math.isfinite(value) for value in values):
        return statistics.fmean(values), statistics.pstdev(values)
    if values and all(value == values[0] for value in values):
        return values[0], 0.0
    return float("nan"), float("nan")


def summarize_rows(
    rows: list[dict[str, float | int | str]],
) -> list[dict[str, float | int | str]]:
    grouped: dict[tuple[str, int, int, int], list[dict]] = defaultdict(list)
    for row in rows:
        key = (
            str(row["scenario"]),
            int(row["operand_bits"]),
            int(row["adc_bits"]),
            int(row["tile_rows"]),
        )
        grouped[key].append(row)

    summaries = []
    for (scenario, operand_bits, adc_bits, tile_rows), group in sorted(grouped.items()):
        summary: dict[str, float | int | str] = {
            "scenario": scenario,
            "operand_bits": operand_bits,
            "adc_bits": adc_bits,
            "tile_rows": tile_rows,
            "hardware_seed_count": len({int(row["hardware_seed"]) for row in group}),
            "adc_conversions_per_output": int(group[0]["adc_conversions_per_output"]),
        }
        for metric in SUMMARY_METRICS:
            mean, std = _mean_std([float(row[metric]) for row in group])
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_std"] = std
        summaries.append(summary)
    return summaries


def _format_metric(value: float) -> str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.3f}"


def render_analysis(
    summaries: list[dict[str, float | int | str]],
) -> str:
    selected_bits = max(int(row["operand_bits"]) for row in summaries)
    lines = [
        "# Jia-Style BPBS CUDA Sweep",
        "",
        "These are simulations of the Jia-style BPBS execution graph, not measured chip points.",
        "The `jssc_read_noise` scenario uses the paper's 0.68-LSB measured noise scale; ",
        "`residual_inl_stress` uses a synthetic endpoint-corrected INL model.",
        "Counterfactual low-bit ADC configurations do not change the prototype's physical 8-bit ADC.",
        "",
        f"## W{selected_bits}A{selected_bits} Summary",
        "",
        "| Scenario | ADC bits | Tile rows | Conversions/output | Total SQNR mean+/-std (dB) | Count SQNR (dB) | Predicted read-noise SQNR (dB) | Saturation |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        if int(row["operand_bits"]) != selected_bits:
            continue
        total = _format_metric(float(row["total_sqnr_db_mean"]))
        total_std = _format_metric(float(row["total_sqnr_db_std"]))
        lines.append(
            f"| {row['scenario']} | {row['adc_bits']} | {row['tile_rows']} | "
            f"{row['adc_conversions_per_output']} | {total} +/- {total_std} | "
            f"{_format_metric(float(row['adc_count_sqnr_db_mean']))} | "
            f"{_format_metric(float(row['predicted_read_noise_sqnr_db_mean']))} | "
            f"{float(row['adc_saturation_ratio_mean']):.6f} |"
        )
    lines.extend(
        [
            "",
            "The closed-form prediction includes independent read noise only. Differences from total SQNR reflect operand quantization, ADC rounding/clipping and static transfer error.",
        ]
    )
    read_noise_rows = [row for row in summaries if row["scenario"] == "jssc_read_noise"]
    if read_noise_rows:
        prediction_error = max(
            abs(
                float(row["adc_sqnr_db_mean"])
                - float(row["predicted_read_noise_sqnr_db_mean"])
            )
            for row in read_noise_rows
        )
        lines.append(
            "Across the read-noise-only rows, observed integer-MVM ADC SQNR is "
            f"within {prediction_error:.3f} dB of the independent-noise prediction."
        )
    lines.append("")
    return "\n".join(lines)


def sqnr_db(reference: torch.Tensor, estimate: torch.Tensor) -> float:
    signal_power = torch.sum(reference.to(torch.float64).square())
    noise_power = torch.sum(
        (reference.to(torch.float64) - estimate.to(torch.float64)).square()
    )
    if float(noise_power.item()) == 0.0:
        return math.inf
    return float((10.0 * torch.log10(signal_power / noise_power)).item())


def evaluate_point(
    qx: torch.Tensor,
    qw: torch.Tensor,
    *,
    input_bits: int,
    weight_bits: int,
    adc_bits: int,
    tile_rows: int,
    full_scale_rows: int,
    max_plane_elements: int,
    floating_reference: torch.Tensor | None = None,
    dequant_scale: float = 1.0,
    adc_gain_mismatch_std: float = 0.0,
    adc_offset_mismatch_std_lsb: float = 0.0,
    adc_inl_std_lsb: float = 0.0,
    adc_read_noise_std_lsb: float = 0.0,
    hardware_seed: int = 0,
) -> dict[str, float | int]:
    ideal = F.linear(qx.to(torch.float32), qw.to(torch.float32))
    random_stream = LayerRandomStream(hardware_seed, "sqnr_probe")
    read_noise_generator = (
        random_stream.dynamic_generator(device=qx.device, tag="adc_read_noise")
        if adc_read_noise_std_lsb
        else None
    )
    adc_observer = ADCObserver("sqnr_probe", adc_bits=adc_bits)
    actual = bpbs_integer_matmul_vectorized(
        qx,
        qw,
        input_bits=input_bits,
        weight_bits=weight_bits,
        adc_bits=adc_bits,
        tile_rows=tile_rows,
        full_scale_rows=full_scale_rows,
        max_plane_elements=max_plane_elements,
        read_noise_std_lsb=adc_read_noise_std_lsb,
        generator=read_noise_generator,
        adc_observer=adc_observer,
        adc_gain_mismatch_std=adc_gain_mismatch_std,
        adc_offset_mismatch_std_lsb=adc_offset_mismatch_std_lsb,
        adc_inl_std_lsb=adc_inl_std_lsb,
        random_stream=random_stream,
    )
    error = actual - ideal
    tiles = math.ceil(qx.shape[-1] / tile_rows)
    adc_summary = adc_observer.summary()
    predicted_noise_variance = bpbs_read_noise_variance(
        input_bits=input_bits,
        weight_bits=weight_bits,
        adc_bits=adc_bits,
        full_scale_rows=full_scale_rows,
        num_tiles=tiles,
        read_noise_std_lsb=adc_read_noise_std_lsb,
    )
    signal_rms = float(ideal.to(torch.float64).square().mean().sqrt().item())
    predicted_noise_rms = math.sqrt(predicted_noise_variance)
    predicted_noise_sqnr_db = (
        math.inf
        if predicted_noise_rms == 0.0
        else 20.0 * math.log10(signal_rms / predicted_noise_rms)
    )
    result: dict[str, float | int] = {
        "adc_sqnr_db": sqnr_db(ideal, actual),
        "adc_mse": float(error.to(torch.float64).square().mean().item()),
        "max_abs_error": float(error.abs().max().item()),
        "signal_rms": signal_rms,
        "adc_conversions_per_output": tiles * input_bits * weight_bits,
        "row_tiles": tiles,
        "predicted_read_noise_rms_integer": predicted_noise_rms,
        "predicted_read_noise_sqnr_db": predicted_noise_sqnr_db,
        "adc_count_sqnr_db": float(adc_summary["sqnr_db"]),
        "adc_saturation_ratio": float(adc_summary["saturation_ratio"]),
        "adc_positive_saturation_ratio": float(
            adc_summary["positive_saturation_ratio"]
        ),
        "adc_negative_saturation_ratio": float(
            adc_summary["negative_saturation_ratio"]
        ),
        "adc_code_utilization": float(adc_summary["code_utilization"]),
    }
    if floating_reference is not None:
        quantized_output = ideal * dequant_scale
        bpbs_output = actual * dequant_scale
        result["data_only_sqnr_db"] = sqnr_db(floating_reference, quantized_output)
        result["total_sqnr_db"] = sqnr_db(floating_reference, bpbs_output)
        result["floating_signal_rms"] = float(
            floating_reference.to(torch.float64).square().mean().sqrt().item()
        )
    return result


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CUDA-capable Jia-style BPBS SQNR and row-partition sweep."
    )
    parser.add_argument("--operand-bits", default="2,4,6,8")
    parser.add_argument("--adc-bits", default="4,6,8")
    parser.add_argument("--tile-rows", default="64,128,256,1152")
    parser.add_argument("--rows", type=int, default=1152)
    parser.add_argument("--vectors", type=int, default=256)
    parser.add_argument("--outputs", type=int, default=64)
    parser.add_argument("--max-plane-elements", type=int, default=33_554_432)
    parser.add_argument("--scenarios", default=",".join(SCENARIO_NAMES))
    parser.add_argument("--hardware-seeds", default="0,1,2,3,4")
    parser.add_argument("--measured-read-noise-std-lsb", type=float, default=0.68)
    parser.add_argument("--stress-gain-mismatch-std", type=float, default=0.0)
    parser.add_argument("--stress-offset-mismatch-std-lsb", type=float, default=0.0)
    parser.add_argument("--stress-inl-std-lsb", type=float, default=0.5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("results/bpbs_sqnr"))
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if args.rows <= 0 or args.vectors <= 0 or args.outputs <= 0:
        raise ValueError("rows, vectors and outputs must be positive")
    operand_bits = parse_int_list(args.operand_bits)
    adc_bits_values = parse_int_list(args.adc_bits)
    tile_rows_values = parse_int_list(args.tile_rows)
    scenarios = parse_scenarios(args.scenarios)
    hardware_seeds = parse_seed_list(args.hardware_seeds)
    if any(tile_rows > args.rows for tile_rows in tile_rows_values):
        raise ValueError("tile_rows cannot exceed the logical row dimension")

    rows = []
    with torch.inference_mode():
        generator = torch.Generator(device=device)
        generator.manual_seed(args.seed)
        floating_x = (
            torch.rand(
                (args.vectors, args.rows),
                dtype=torch.float32,
                device=device,
                generator=generator,
            )
            * 2.0
            - 1.0
        )
        floating_w = (
            torch.rand(
                (args.outputs, args.rows),
                dtype=torch.float32,
                device=device,
                generator=generator,
            )
            * 2.0
            - 1.0
        )
        floating_reference = F.linear(floating_x, floating_w)
        for bits in operand_bits:
            qx, input_scale = quantize_symmetric(floating_x, bits=bits)
            qw, weight_scale = quantize_symmetric(floating_w, bits=bits)
            dequant_scale = float((input_scale * weight_scale).item())
            for scenario in scenarios:
                scenario_parameters = {
                    "adc_gain_mismatch_std": 0.0,
                    "adc_offset_mismatch_std_lsb": 0.0,
                    "adc_inl_std_lsb": 0.0,
                    "adc_read_noise_std_lsb": 0.0,
                }
                scenario_status = "bit_true_quantization_simulation"
                if scenario == "jssc_read_noise":
                    scenario_parameters["adc_read_noise_std_lsb"] = (
                        args.measured_read_noise_std_lsb
                    )
                    scenario_status = "measured_scale_noise_simulation"
                elif scenario == "residual_inl_stress":
                    scenario_parameters.update(
                        {
                            "adc_gain_mismatch_std": args.stress_gain_mismatch_std,
                            "adc_offset_mismatch_std_lsb": args.stress_offset_mismatch_std_lsb,
                            "adc_inl_std_lsb": args.stress_inl_std_lsb,
                            "adc_read_noise_std_lsb": args.measured_read_noise_std_lsb,
                        }
                    )
                    scenario_status = "synthetic_residual_inl_stress_simulation"
                scenario_seeds = (
                    hardware_seeds[:1]
                    if scenario == "quantization_only"
                    else hardware_seeds
                )
                for hardware_seed in scenario_seeds:
                    for adc_bits in adc_bits_values:
                        for tile_rows in tile_rows_values:
                            point = evaluate_point(
                                qx,
                                qw,
                                input_bits=bits,
                                weight_bits=bits,
                                adc_bits=adc_bits,
                                tile_rows=tile_rows,
                                full_scale_rows=tile_rows,
                                max_plane_elements=args.max_plane_elements,
                                floating_reference=floating_reference,
                                dequant_scale=dequant_scale,
                                hardware_seed=hardware_seed,
                                **scenario_parameters,
                            )
                            rows.append(
                                {
                                    "scenario": scenario,
                                    "scenario_status": scenario_status,
                                    "hardware_seed": hardware_seed,
                                    "operand_bits": bits,
                                    "input_bits": bits,
                                    "weight_bits": bits,
                                    "adc_bits": adc_bits,
                                    "logical_rows": args.rows,
                                    "tile_rows": tile_rows,
                                    "full_scale_rows": tile_rows,
                                    "vectors": args.vectors,
                                    "outputs": args.outputs,
                                    **scenario_parameters,
                                    **point,
                                }
                            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "bpbs_sqnr_sweep.csv"
    json_path = args.output_dir / "bpbs_sqnr_sweep.json"
    summary_path = args.output_dir / "bpbs_sqnr_summary.csv"
    analysis_path = args.output_dir / "analysis.md"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summaries = summarize_rows(rows)
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    analysis_path.write_text(render_analysis(summaries), encoding="utf-8")
    payload = {
        "hardware_instance": "jia_bpbs",
        "measurement_status": "counterfactual_low_bit_adc_simulation",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU",
        "seed": args.seed,
        "hardware_seeds": list(hardware_seeds),
        "scenarios": list(scenarios),
        "summaries": summaries,
        "rows": rows,
    }
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "csv": str(csv_path),
                "summary_csv": str(summary_path),
                "analysis": str(analysis_path),
                "json": str(json_path),
                "num_points": len(rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
