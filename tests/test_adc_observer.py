import math

import torch
from torch import nn

from imc_challenge.adc_observer import ADCObserver
from imc_challenge.qat import (
    QATConfig,
    QATWrapper,
    adc_observer_summaries,
    enable_adc_observers,
    wrap_qat_model,
)
from imc_challenge.quantization import adc_quantize


def test_adc_observer_accumulates_exact_code_and_error_metrics():
    pre_adc = torch.tensor([-2.0, -1.0, -0.2, 0.0, 0.2, 1.0, 2.0])
    result = adc_quantize(
        pre_adc,
        bits=3,
        mode="fixed",
        clip=1.0,
        ste=False,
    )
    observer = ADCObserver("encoder.fc", adc_bits=3, max_samples=32)

    observer.update(pre_adc, result)
    summary = observer.summary()

    expected_error = torch.sum((result.value - pre_adc).square()).item()
    expected_signal = torch.sum(pre_adc.square()).item()
    assert summary["layer_name"] == "encoder.fc"
    assert summary["adc_bits"] == 3
    assert summary["qmin"] == -4
    assert summary["qmax"] == 3
    assert summary["num_values"] == 7
    assert summary["num_saturated"] == 2
    assert math.isclose(summary["saturation_ratio"], 2.0 / 7.0)
    assert math.isclose(summary["positive_saturation_ratio"], 1.0 / 7.0)
    assert math.isclose(summary["negative_saturation_ratio"], 1.0 / 7.0)
    assert math.isclose(summary["code_utilization"], 6.0 / 8.0)
    assert math.isclose(summary["nmse"], expected_error / expected_signal, rel_tol=1e-6)
    assert math.isclose(
        summary["sqnr_db"],
        10.0 * math.log10(expected_signal / expected_error),
        rel_tol=1e-6,
    )
    assert math.isclose(
        summary["p99_abs"],
        torch.quantile(pre_adc.abs(), 0.99).item(),
        rel_tol=1e-6,
    )


def test_adc_observer_reports_directional_floor_bias_in_lsb():
    pre_adc = torch.tensor([-1.2, -0.2, 0.2, 1.2])
    result = adc_quantize(
        pre_adc,
        bits=3,
        mode="fixed",
        step=1.0,
        rounding="floor",
        ste=False,
    )
    observer = ADCObserver("floor", adc_bits=3)

    observer.update(pre_adc, result)
    summary = observer.summary()

    assert math.isclose(summary["mean_error"], -0.5, abs_tol=1e-6)
    assert math.isclose(summary["mean_abs_error"], 0.5, abs_tol=1e-6)
    assert math.isclose(summary["mean_error_lsb"], -0.5, abs_tol=1e-6)


def test_adc_observer_reset_clears_streaming_state():
    pre_adc = torch.linspace(-2.0, 2.0, 17)
    result = adc_quantize(pre_adc, bits=3, mode="fixed", clip=1.0, ste=False)
    observer = ADCObserver("head", adc_bits=3, max_samples=8)
    observer.update(pre_adc, result)

    assert observer.retained_samples <= 8

    observer.reset()
    summary = observer.summary()

    assert observer.retained_samples == 0
    assert summary["num_values"] == 0
    assert summary["num_saturated"] == 0
    assert summary["code_utilization"] == 0.0


def test_generic_qat_observer_sees_each_tile_before_digital_sum():
    layer = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1.0)
    wrapper = QATWrapper(
        layer,
        QATConfig(
            backend="aimc",
            aimc_datapath="generic_tile",
            input_bits=8,
            weight_bits=8,
            adc_bits=2,
            adc_mode="fixed",
            adc_step=1.0,
            tile_rows=1,
            fast_ops=False,
        ),
        "fc",
    ).eval()
    wrapper.enable_adc_observer(max_samples=16)

    wrapper(torch.tensor([[0.8, 0.8]]))
    summary = wrapper.adc_summary()

    assert summary is not None
    assert summary["num_values"] == 2


def test_bpbs_qat_observer_counts_every_plane_conversion():
    layer = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1.0)
    wrapper = QATWrapper(
        layer,
        QATConfig(
            backend="aimc",
            aimc_datapath="jia_bpbs",
            input_bits=2,
            weight_bits=2,
            adc_bits=2,
            tile_rows=2,
            bpbs_full_scale_rows=2,
            fast_ops=False,
        ),
        "fc",
    ).eval()
    wrapper.enable_adc_observer(max_samples=16)

    wrapper(torch.tensor([[0.5, 1.0]]))
    summary = wrapper.adc_summary()

    assert summary is not None
    assert summary["num_values"] == 4
    assert summary["qmin"] == 0
    assert summary["qmax"] == 3


def test_model_observer_summary_includes_weighted_aggregate_row():
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
    wrap_qat_model(
        model,
        QATConfig(
            backend="aimc",
            adc_bits=3,
            adc_mode="fixed",
            adc_clip=1.0,
            tile_rows=2,
            fast_ops=False,
        ),
    )
    enable_adc_observers(model, max_samples=32)

    model(torch.tensor([[0.25, -0.5]]))
    rows = adc_observer_summaries(model)

    aggregate = rows[-1]
    assert aggregate["layer_name"] == "__aggregate__"
    assert aggregate["num_values"] == sum(int(row["num_values"]) for row in rows[:-1])
