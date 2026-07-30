# ruff: noqa: E402
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_imagenet_sensitivity


def test_argparser_accepts_torchvision_resnet_source():
    parser = run_imagenet_sensitivity.build_argparser()

    args = parser.parse_args(
        ["--model-source", "torchvision", "--model-path", "resnet50"]
    )

    assert args.model_source == "torchvision"
    assert args.model_path == "resnet50"


def test_torchvision_logits_wrapper_exposes_logits_attribute():
    module = nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, 5))
    wrapped = run_imagenet_sensitivity.TorchvisionLogitsWrapper(module)
    pixel_values = torch.randn(2, 3, 4, 4)

    output = wrapped(pixel_values=pixel_values)

    assert output.logits.shape == (2, 5)


def test_make_torchvision_collate_returns_pixel_values_dict():
    def transform(_image):
        return torch.ones(3, 8, 8)

    collate = run_imagenet_sensitivity.make_torchvision_collate(transform)

    inputs, labels, paths = collate(
        [("image-a", 7, Path("a.jpg")), ("image-b", 9, Path("b.jpg"))]
    )

    assert set(inputs) == {"pixel_values"}
    assert inputs["pixel_values"].shape == (2, 3, 8, 8)
    assert labels.tolist() == [7, 9]
    assert paths == ["a.jpg", "b.jpg"]


def test_coverage_metric_fields_reports_quantized_layer_ratio():
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    backend = run_imagenet_sensitivity.AIMCBackend(
        run_imagenet_sensitivity.AIMCConfig(alpha=0.1)
    )
    run_imagenet_sensitivity.wrap_model(model, backend, exclude_patterns=[r"1"])

    fields = run_imagenet_sensitivity.coverage_metric_fields(model)

    assert fields == {
        "quantizable_modules": 2,
        "wrapped_modules": 1,
        "unwrapped_modules": 1,
        "wrapped_module_ratio": 0.5,
    }


def test_formal_full_data_rejects_subset_limit():
    parser = run_imagenet_sensitivity.build_argparser()
    args = parser.parse_args(
        ["--formal-full-data", "--limit", "2048", "--max-drift-layers", "none"]
    )

    with pytest.raises(ValueError, match="subset"):
        run_imagenet_sensitivity.validate_data_protocol(args, dataset_size=50_000)


def test_formal_full_data_requires_complete_imagenet_validation():
    parser = run_imagenet_sensitivity.build_argparser()
    args = parser.parse_args(
        ["--formal-full-data", "--limit", "none", "--max-drift-layers", "none"]
    )

    with pytest.raises(ValueError, match="50,000"):
        run_imagenet_sensitivity.validate_data_protocol(args, dataset_size=49_999)

    assert (
        run_imagenet_sensitivity.validate_data_protocol(args, dataset_size=50_000)
        == "formal_full"
    )


def test_formal_full_data_requires_all_layer_drift():
    parser = run_imagenet_sensitivity.build_argparser()
    args = parser.parse_args(["--formal-full-data", "--limit", "none"])

    with pytest.raises(ValueError, match="all eligible layers"):
        run_imagenet_sensitivity.validate_data_protocol(args, dataset_size=50_000)


def test_formal_coverage_rejects_unwrapped_operator():
    with pytest.raises(ValueError, match="100%"):
        run_imagenet_sensitivity.validate_formal_coverage(
            {
                "quantizable_modules": 2,
                "wrapped_modules": 1,
                "unwrapped_modules": 1,
                "wrapped_module_ratio": 0.5,
            },
            formal_full_data=True,
        )
