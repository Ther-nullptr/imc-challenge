import math

import pytest
import torch

from imc_challenge.distribution_analysis import (
    deterministic_sample,
    summarize_tensor,
)


def _population_kurtosis(values: torch.Tensor) -> float:
    centered = values.double() - values.double().mean()
    variance = centered.square().mean()
    return (centered.pow(4).mean() / variance.square()).item()


def test_distribution_summary_reports_tail_and_range_metrics():
    values = torch.tensor([-4.0, -1.0, 0.0, 1.0, 4.0])

    row = summarize_tensor(values)

    assert row["num_values"] == 5
    assert row["zero_fraction"] == pytest.approx(0.2)
    assert row["absmax"] == 4.0
    assert row["std"] == pytest.approx(values.std(correction=0).item(), rel=1e-7)
    assert row["kurtosis"] == pytest.approx(_population_kurtosis(values))
    assert row["q99_9_over_q50"] == pytest.approx(
        torch.quantile(values.abs().double(), 0.999).item()
        / torch.quantile(values.abs().double(), 0.5).item()
    )
    assert row["top_1pct_energy_share"] == pytest.approx(16.0 / 34.0)


@pytest.mark.parametrize(
    "values",
    [
        torch.zeros(16),
        torch.full((16,), 3.0),
    ],
)
def test_degenerate_tensors_never_return_nan_or_infinity(values):
    row = summarize_tensor(values)

    numeric_values = [
        value
        for value in row.values()
        if isinstance(value, float) and value is not None
    ]
    assert all(math.isfinite(value) for value in numeric_values)
    assert row["std"] == 0.0
    assert row["kurtosis"] == 0.0
    assert row["tail_mass_3sigma"] == 0.0


def test_zero_denominators_are_explicit():
    row = summarize_tensor(torch.zeros(32), group_axis=0)

    assert row["q99_9_over_q50"] is None
    assert row["q50_is_zero"] is True
    assert row["top_1pct_energy_share"] == 0.0
    assert row["energy_is_zero"] is True
    assert row["group_range_cv"] is None
    assert row["group_range_mean_zero"] is True


def test_deterministic_sample_is_bounded_and_repeatable():
    values = torch.arange(20)

    first = deterministic_sample(values, max_values=5)
    second = deterministic_sample(values.clone(), max_values=5)

    assert first.tolist() == [2, 6, 10, 14, 18]
    assert torch.equal(first, second)
    assert deterministic_sample(values, max_values=20).tolist() == list(range(20))


def test_deterministic_sample_validates_limit():
    with pytest.raises(ValueError, match="positive"):
        deterministic_sample(torch.ones(4), max_values=0)


def test_tail_mass_uses_population_standard_deviation():
    values = torch.cat([torch.zeros(99), torch.tensor([10.0])])

    row = summarize_tensor(values)

    assert row["tail_mass_3sigma"] == pytest.approx(0.01)


def test_top_one_percent_energy_share_uses_at_least_one_value():
    values = torch.cat([torch.ones(99), torch.tensor([10.0])])

    row = summarize_tensor(values)

    assert row["top_1pct_energy_share"] == pytest.approx(100.0 / 199.0)


def test_group_range_cv_uses_per_group_absolute_maximum():
    values = torch.tensor([[1.0, 2.0], [2.0, 4.0]])

    row = summarize_tensor(values, group_axis=0)

    assert row["group_range_cv"] == pytest.approx(1.0 / 3.0)
    assert row["group_range_mean_zero"] is False


def test_nonfinite_and_empty_tensors_are_rejected():
    with pytest.raises(ValueError, match="empty"):
        summarize_tensor(torch.tensor([]))
    with pytest.raises(ValueError, match="finite"):
        summarize_tensor(torch.tensor([1.0, float("nan")]))
    with pytest.raises(ValueError, match="finite"):
        summarize_tensor(torch.tensor([1.0, float("inf")]))


def test_invalid_group_axis_is_rejected():
    with pytest.raises(IndexError, match="group_axis"):
        summarize_tensor(torch.ones(2, 3), group_axis=2)
