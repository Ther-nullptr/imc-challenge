import json
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from imc_challenge.distribution_analysis import (
    ActivationDistributionAccumulator,
    activation_distribution_hooks,
    profile_weight_distributions,
)
from imc_challenge.trace import RunTrace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import profile_imagenet_distributions  # noqa: E402


class TinyVisionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 2, kernel_size=1, bias=False)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(2, 3, bias=False)

    def forward(self, inputs):
        hidden = self.pool(self.conv(inputs)).flatten(1)
        return self.head(hidden)


def _profile_activations(model, batches, max_values=32):
    accumulator = ActivationDistributionAccumulator(max_values_per_layer=max_values)
    with activation_distribution_hooks(model, accumulator):
        for batch in batches:
            model(batch)
    return accumulator.rows()


def test_cli_is_training_calibration_only():
    parser = profile_imagenet_distributions.build_argparser()

    args = parser.parse_args([])
    profile_imagenet_distributions.validate_data_protocol(args)

    assert args.split == "train_calibration"
    assert args.calibration_limit == 2048
    assert not any(action.dest == "val_root" for action in parser._actions)


def test_formal_distribution_profile_forbids_a_training_subset():
    parser = profile_imagenet_distributions.build_argparser()
    formal = parser.parse_args(["--formal-full-data", "--calibration-limit", "2048"])

    with pytest.raises(ValueError, match="complete ImageNet training split"):
        profile_imagenet_distributions.validate_data_protocol(formal)

    complete = parser.parse_args(["--formal-full-data", "--calibration-limit", "none"])
    assert profile_imagenet_distributions.validate_data_protocol(complete) is None


def test_weight_profile_has_one_row_per_eligible_module():
    model = TinyVisionModel()

    rows = profile_weight_distributions(model)

    assert [row["layer_name"] for row in rows] == ["conv", "head"]
    assert [row["module_type"] for row in rows] == ["Conv2d", "Linear"]
    assert all(row["tensor_kind"] == "weight" for row in rows)
    assert rows[0]["tensor_shape"] == [2, 1, 1, 1]
    assert rows[1]["num_values_seen"] == 6
    assert all(row["group_semantics"] == "output_channel" for row in rows)


def test_activation_hooks_capture_names_types_and_remove_themselves():
    model = TinyVisionModel()
    before = {
        name: len(module._forward_hooks) for name, module in model.named_modules()
    }
    accumulator = ActivationDistributionAccumulator(max_values_per_layer=32)

    with activation_distribution_hooks(model, accumulator):
        model(torch.arange(8, dtype=torch.float32).reshape(2, 1, 2, 2))

    after = {name: len(module._forward_hooks) for name, module in model.named_modules()}
    rows = accumulator.rows()
    assert before == after
    assert [row["layer_name"] for row in rows] == ["conv", "head"]
    assert [row["module_type"] for row in rows] == ["Conv2d", "Linear"]
    assert all(row["tensor_kind"] == "activation_input" for row in rows)
    assert rows[0]["channel_range_cv"] is not None


def test_activation_sampling_is_bounded_and_deterministic():
    torch.manual_seed(4)
    model = TinyVisionModel().eval()
    batches = [torch.randn(4, 1, 8, 8), torch.randn(3, 1, 8, 8)]

    first = _profile_activations(model, batches, max_values=17)
    second = _profile_activations(model, batches, max_values=17)

    assert first == second
    assert all(row["num_values"] <= 17 for row in first)
    assert first[0]["num_values_seen"] == 7 * 1 * 8 * 8
    assert first[0]["num_observations"] == 2


def test_rank_three_linear_activations_report_token_and_channel_ranges():
    layer = nn.Linear(4, 6)
    model = nn.Sequential(layer)
    accumulator = ActivationDistributionAccumulator(max_values_per_layer=64)

    with activation_distribution_hooks(model, accumulator):
        model(torch.arange(24, dtype=torch.float32).reshape(2, 3, 4))

    row = accumulator.rows()[0]
    assert row["channel_range_cv"] is not None
    assert row["token_range_cv"] is not None
    assert row["channel_axis"] == 2
    assert row["token_axis"] == 1


def test_hooks_are_removed_when_forward_raises():
    class FailingLinear(nn.Linear):
        def forward(self, inputs):
            super().forward(inputs)
            raise RuntimeError("expected failure")

    model = nn.Sequential(FailingLinear(2, 2))
    accumulator = ActivationDistributionAccumulator(max_values_per_layer=8)

    with pytest.raises(RuntimeError, match="expected failure"):
        with activation_distribution_hooks(model, accumulator):
            model(torch.ones(1, 2))

    assert not model[0]._forward_hooks


def test_distribution_trace_requires_all_three_artifacts(tmp_path):
    trace = RunTrace.create(tmp_path, "distributions", {"model_id": "toy"})
    trace.write_csv("weight_distributions.csv", [{"layer_name": "conv"}])
    trace.write_csv("activation_distributions.csv", [{"layer_name": "conv"}])

    with pytest.raises(FileNotFoundError, match="distribution_manifest.json"):
        trace.finalize(
            required_artifacts={
                "weight_distributions.csv",
                "activation_distributions.csv",
                "distribution_manifest.json",
            }
        )

    trace.write_json("distribution_manifest.json", {"model_id": "toy"})
    trace.finalize(
        required_artifacts={
            "weight_distributions.csv",
            "activation_distributions.csv",
            "distribution_manifest.json",
        }
    )
    manifest = json.loads(
        (trace.run_dir / "artifact_manifest.json").read_text(encoding="utf-8")
    )
    artifact_names = {row["path"] for row in manifest["artifacts"]}
    assert {
        "weight_distributions.csv",
        "activation_distributions.csv",
        "distribution_manifest.json",
    }.issubset(artifact_names)
