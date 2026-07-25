import sys
from pathlib import Path

import pytest

from imc_challenge.sensitivity_analysis import (
    join_distribution_and_sensitivity,
    spearman_correlation,
    summarize_sensitivity,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import summarize_challenge_sensitivity  # noqa: E402


def _rows_for_model(
    model_id,
    family,
    distribution_values,
    sensitivity_values,
    *,
    distribution_domain="weight",
    sensitivity_domain="task",
):
    return [
        {
            "model_id": model_id,
            "architecture_family": family,
            "layer_name": f"layer.{index}",
            "run_key": "condition-a",
            "noise_unit": "0.25_lsb",
            "adc_bits": 6,
            "range_contract": "mapped-k3",
            "replicate_id": "seed-0",
            "distribution_domain": distribution_domain,
            "sensitivity_domain": sensitivity_domain,
            "distribution_value": x_value,
            "sensitivity_value": y_value,
        }
        for index, (x_value, y_value) in enumerate(
            zip(distribution_values, sensitivity_values, strict=True)
        )
    ]


def test_spearman_correlation_uses_average_tie_ranks():
    correlation = spearman_correlation([1, 2, 2, 4], [1, 2, 3, 4])

    assert correlation == pytest.approx(0.9486832980505138)


def test_family_interaction_uses_models_as_replication_units():
    rows = []
    rows += _rows_for_model("cnn-a", "cnn", [1, 2, 3, 4], [1, 2, 3, 4])
    rows += _rows_for_model("cnn-b", "cnn", [1, 2, 3, 4], [1, 3, 2, 4])
    rows += _rows_for_model("vit-a", "vit", [1, 2, 3, 4], [4, 3, 2, 1])
    rows += _rows_for_model("vit-b", "vit", [1, 2, 3, 4], [3, 4, 2, 1])

    summary = summarize_sensitivity(rows, bootstrap_iterations=200)
    analysis = summary["analyses"]["weight__task"]

    assert analysis["claim_scope"] == "cross_family_supported"
    assert analysis["family_interaction"]["replication_unit"] == "model"
    assert analysis["family_interaction"]["cnn_model_count"] == 2
    assert analysis["family_interaction"]["vit_model_count"] == 2
    assert len(analysis["model_summaries"]) == 4
    assert all(
        row["replication_unit"] == "model" for row in analysis["family_summaries"]
    )


def test_one_model_per_family_is_pair_only_not_universal():
    rows = []
    rows += _rows_for_model("resnet50", "cnn", [1, 2, 3], [1, 2, 3])
    vit_rows = _rows_for_model("deit-small", "vit", [1, 2, 3], [3, 2, 1])
    for row in vit_rows:
        row["run_key"] = "condition-b"
    rows += vit_rows

    analysis = summarize_sensitivity(rows)["analyses"]["weight__task"]

    assert analysis["claim_scope"] == "model_pair_only"
    assert analysis["family_interaction"] is None
    assert "at least two" in analysis["interaction_reason"]


def test_multiple_models_from_one_family_support_only_within_family_scope():
    rows = []
    rows += _rows_for_model("cnn-a", "cnn", [1, 2, 3], [1, 2, 3])
    rows += _rows_for_model("cnn-b", "cnn", [1, 2, 3], [1, 3, 2])

    analysis = summarize_sensitivity(rows)["analyses"]["weight__task"]

    assert analysis["claim_scope"] == "within_family_multi_model"
    assert analysis["family_interaction"] is None


def test_weight_activation_conversion_and_task_analyses_stay_separate():
    rows = []
    rows += _rows_for_model(
        "model",
        "cnn",
        [1, 2, 3],
        [2, 3, 4],
        distribution_domain="weight",
        sensitivity_domain="conversion",
    )
    rows += _rows_for_model(
        "model",
        "cnn",
        [3, 2, 1],
        [4, 3, 2],
        distribution_domain="activation",
        sensitivity_domain="task",
    )

    summary = summarize_sensitivity(rows)

    assert set(summary["analyses"]) == {
        "weight__conversion",
        "activation__task",
    }


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("adc_bits", 8, "ADC widths"),
        ("range_contract", "global", "range contracts"),
        ("noise_unit", "0.5_lsb", "noise units"),
    ],
)
def test_summary_rejects_accidental_condition_pooling(field, value, message):
    rows = _rows_for_model("model", "cnn", [1, 2, 3], [1, 2, 3])
    rows[-1][field] = value

    with pytest.raises(ValueError, match=message):
        summarize_sensitivity(rows)


def test_join_is_one_to_one_and_checks_contracts():
    distribution_rows = [
        {
            "model_id": "resnet50",
            "layer_name": "layer.0",
            "run_key": "run-a",
            "noise_unit": "0.25_lsb",
            "adc_bits": "6",
            "range_contract": "mapped-k3",
            "architecture_family": "cnn",
            "distribution_domain": "weight",
            "distribution_value": "2.5",
        }
    ]
    sensitivity_rows = [
        {
            "model_id": "resnet50",
            "layer_name": "layer.0",
            "run_key": "run-a",
            "noise_unit": "0.25_lsb",
            "adc_bits": "6",
            "range_contract": "mapped-k3",
            "replicate_id": "seed-0",
            "sensitivity_domain": "task",
            "sensitivity_value": "0.4",
        }
    ]

    joined = join_distribution_and_sensitivity(distribution_rows, sensitivity_rows)

    assert joined[0]["distribution_value"] == 2.5
    assert joined[0]["sensitivity_value"] == 0.4
    assert joined[0]["adc_bits"] == 6

    sensitivity_rows[0]["adc_bits"] = "8"
    with pytest.raises(ValueError, match="ADC width"):
        join_distribution_and_sensitivity(distribution_rows, sensitivity_rows)


def test_cli_requires_separate_distribution_and_sensitivity_inputs():
    parser = summarize_challenge_sensitivity.build_argparser()
    args = parser.parse_args(
        [
            "--distribution-csv",
            "distribution.csv",
            "--sensitivity-csv",
            "sensitivity.csv",
            "--output",
            "summary.json",
        ]
    )

    assert args.distribution_csv == Path("distribution.csv")
    assert args.sensitivity_csv == Path("sensitivity.csv")
    assert args.output == Path("summary.json")
