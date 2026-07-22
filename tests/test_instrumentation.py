import torch
from torch import nn

from imc_challenge.backends import AIMCConfig, AIMCBackend
from imc_challenge.instrumentation import (
    NonIdealWrapper,
    coverage_profile,
    module_coverage,
    wrap_model,
)
from imc_challenge.qat import QATConfig, QATWrapper, wrap_qat_model


def test_nonideal_wrapper_distorts_module_input_not_weight():
    linear = nn.Linear(3, 1, bias=False)
    with torch.no_grad():
        linear.weight.fill_(1.0)
    backend = AIMCBackend(AIMCConfig(alpha=0.5, adc_bits=None))
    wrapped = NonIdealWrapper(linear, backend, layer_name="fc")

    x = torch.tensor([[0.0, 1.0, 2.0]])
    y = wrapped(x)

    expected_input = backend.apply_input(x, layer_name="fc")
    assert torch.allclose(y, expected_input.sum(dim=1, keepdim=True))
    assert torch.allclose(linear.weight, torch.ones_like(linear.weight))
    assert wrapped.weight is linear.weight


def test_wrap_model_replaces_linear_and_conv_modules():
    model = nn.Sequential(
        nn.Conv2d(1, 2, kernel_size=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(8, 2),
    )
    backend = AIMCBackend(AIMCConfig(alpha=0.1))

    wrapped = wrap_model(model, backend)

    wrappers = [m for m in wrapped.modules() if isinstance(m, NonIdealWrapper)]
    assert len(wrappers) == 2


def test_formal_default_targets_exclude_conv_transpose():
    model = nn.Sequential(nn.ConvTranspose2d(2, 2, 3), nn.Conv2d(2, 2, 1))
    backend = AIMCBackend(AIMCConfig(alpha=0.1))

    wrap_model(model, backend)
    coverage = module_coverage(model)

    assert isinstance(model[0], nn.ConvTranspose2d)
    assert isinstance(model[1], NonIdealWrapper)
    assert coverage["quantizable_modules"] == 1
    assert coverage["wrapped_modules"] == 1


def test_wrap_model_include_and_exclude_patterns_filter_layer_names():
    model = nn.Sequential(
        nn.Linear(4, 4),
        nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4)),
    )
    backend = AIMCBackend(AIMCConfig(alpha=0.1))

    wrapped = wrap_model(
        model, backend, include_patterns=[r"1\."], exclude_patterns=[r"1\.1"]
    )

    wrapped_names = [
        module.layer_name
        for module in wrapped.modules()
        if isinstance(module, NonIdealWrapper)
    ]
    assert wrapped_names == ["1.0"]


def test_module_coverage_reports_all_wrapped_targets():
    model = nn.Sequential(
        nn.Conv2d(1, 2, kernel_size=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(8, 2),
    )
    backend = AIMCBackend(AIMCConfig(alpha=0.1))

    wrap_model(model, backend)
    coverage = module_coverage(model)

    assert coverage["quantizable_modules"] == 2
    assert coverage["wrapped_modules"] == 2
    assert coverage["unwrapped_modules"] == 0
    assert coverage["wrapped_module_ratio"] == 1.0
    assert coverage["unwrapped_module_names"] == []


def test_module_coverage_reports_protected_unwrapped_targets():
    model = nn.Sequential(
        nn.Linear(4, 4),
        nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4)),
    )
    backend = AIMCBackend(AIMCConfig(alpha=0.1))

    wrap_model(model, backend, include_patterns=[r"1\."], exclude_patterns=[r"1\.1"])
    coverage = module_coverage(model)

    assert coverage["quantizable_modules"] == 3
    assert coverage["wrapped_modules"] == 1
    assert coverage["unwrapped_modules"] == 2
    assert coverage["wrapped_module_ratio"] == 1 / 3
    assert coverage["wrapped_module_names"] == ["1.0"]
    assert coverage["unwrapped_module_names"] == ["0", "1.1"]


def test_coverage_profile_reports_module_parameter_and_mac_weighting():
    model = nn.Sequential(nn.Linear(4, 2), nn.Linear(2, 8))
    wrap_qat_model(
        model,
        QATConfig(backend="fake", input_bits=4, weight_bits=4, fast_ops=False),
        include_name_patterns=(r"^0$",),
    )

    profile = coverage_profile(
        model,
        example_args=(torch.randn(3, 4),),
        wrapper_types=(QATWrapper,),
        target_types=(nn.Linear,),
    )

    assert profile["quantizable_modules"] == 2
    assert profile["wrapped_modules"] == 1
    assert profile["wrapped_module_ratio"] == 0.5
    assert profile["quantizable_parameters"] == 34
    assert profile["wrapped_parameters"] == 10
    assert profile["wrapped_parameter_ratio"] == 10 / 34
    assert profile["profiled_macs"] == 72
    assert profile["wrapped_macs"] == 24
    assert profile["wrapped_mac_ratio"] == 1 / 3
    assert [row["layer_name"] for row in profile["layers"]] == ["0", "1"]
    assert [row["macs"] for row in profile["layers"]] == [24, 48]
    assert all(not module._forward_hooks for module in model.modules())
