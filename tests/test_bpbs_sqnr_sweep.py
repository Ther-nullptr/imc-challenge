import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_bpbs_sqnr_sweep


def test_sweep_parses_named_scenarios_and_zero_hardware_seed():
    assert run_bpbs_sqnr_sweep.parse_scenarios(
        "quantization_only, residual_inl_stress"
    ) == ("quantization_only", "residual_inl_stress")
    assert run_bpbs_sqnr_sweep.parse_seed_list("0, 3") == (0, 3)


def test_summarize_rows_aggregates_hardware_seeds_without_cherry_picking():
    rows = [
        {
            "scenario": "jssc_read_noise",
            "operand_bits": 8,
            "adc_bits": 6,
            "tile_rows": 64,
            "hardware_seed": seed,
            "total_sqnr_db": value,
            "adc_sqnr_db": value + 1.0,
            "adc_count_sqnr_db": value + 2.0,
            "adc_saturation_ratio": 0.01 * seed,
            "adc_code_utilization": 0.5,
            "predicted_read_noise_sqnr_db": 9.0,
            "adc_conversions_per_output": 1152,
        }
        for seed, value in enumerate((8.0, 10.0))
    ]

    summary = run_bpbs_sqnr_sweep.summarize_rows(rows)

    assert len(summary) == 1
    assert summary[0]["hardware_seed_count"] == 2
    assert summary[0]["total_sqnr_db_mean"] == 9.0
    assert summary[0]["total_sqnr_db_std"] == 1.0


def test_sqnr_db_matches_power_ratio():
    reference = torch.tensor([1.0, -1.0])
    estimate = torch.tensor([0.5, -0.5])

    actual = run_bpbs_sqnr_sweep.sqnr_db(reference, estimate)

    assert math.isclose(actual, 6.020599913, rel_tol=1e-6)


def test_sqnr_db_is_infinite_for_exact_result():
    reference = torch.tensor([1.0, -1.0])

    assert math.isinf(run_bpbs_sqnr_sweep.sqnr_db(reference, reference))


def test_evaluate_point_reports_exact_count_condition():
    qx = torch.tensor([[1, -2, 0], [-1, 1, 1]], dtype=torch.int32)
    qw = torch.tensor([[1, 0, -2], [-1, 1, 0]], dtype=torch.int32)

    result = run_bpbs_sqnr_sweep.evaluate_point(
        qx,
        qw,
        input_bits=2,
        weight_bits=2,
        adc_bits=2,
        tile_rows=3,
        full_scale_rows=3,
        max_plane_elements=1024,
    )

    assert result["max_abs_error"] == 0.0
    assert math.isinf(result["adc_sqnr_db"])
    assert result["adc_conversions_per_output"] == 4


def test_evaluate_point_separates_data_and_adc_sqnr():
    qx = torch.tensor([[1, 0, -1]], dtype=torch.int32)
    qw = torch.tensor([[1, -1, 0]], dtype=torch.int32)
    quantized = torch.nn.functional.linear(qx.float(), qw.float()) * 0.25
    floating_reference = quantized + 0.5

    result = run_bpbs_sqnr_sweep.evaluate_point(
        qx,
        qw,
        input_bits=2,
        weight_bits=2,
        adc_bits=2,
        tile_rows=3,
        full_scale_rows=3,
        max_plane_elements=1024,
        floating_reference=floating_reference,
        dequant_scale=0.25,
    )

    assert math.isinf(result["adc_sqnr_db"])
    assert math.isfinite(result["data_only_sqnr_db"])
    assert result["total_sqnr_db"] == result["data_only_sqnr_db"]


def test_evaluate_point_reports_reproducible_adc_nonideality_metrics():
    qx = torch.tensor([[1, -2, 0, 1], [-1, 1, 1, -2]], dtype=torch.int32)
    qw = torch.tensor([[1, 0, -2, 1], [-1, 1, 0, -2]], dtype=torch.int32)
    kwargs = {
        "input_bits": 3,
        "weight_bits": 3,
        "adc_bits": 3,
        "tile_rows": 4,
        "full_scale_rows": 4,
        "max_plane_elements": 1024,
        "adc_read_noise_std_lsb": 0.68,
        "adc_inl_std_lsb": 0.5,
        "hardware_seed": 71,
    }

    first = run_bpbs_sqnr_sweep.evaluate_point(qx, qw, **kwargs)
    replay = run_bpbs_sqnr_sweep.evaluate_point(qx, qw, **kwargs)

    assert first == replay
    assert first["adc_count_sqnr_db"] < math.inf
    assert math.isfinite(first["predicted_read_noise_sqnr_db"])
    assert first["predicted_read_noise_rms_integer"] > 0.0
    assert 0.0 <= first["adc_saturation_ratio"] <= 1.0
    assert 0.0 < first["adc_code_utilization"] <= 1.0
