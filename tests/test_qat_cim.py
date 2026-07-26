import copy
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import imc_challenge.cim_simulator as cim_simulator
import imc_challenge.qat as qat_module
from imc_challenge.cim_simulator import (
    CIMConfig,
    analog_tile_conv2d,
    analog_tile_linear,
    analog_tile_linear_reference,
    analog_tile_linear_vectorized,
    digital_bitserial_linear,
)
from imc_challenge.nonlinearity import cubic_nonlinearity
from imc_challenge.qat import (
    QATConfig,
    QATLoRALinear,
    QATWrapper,
    activation_quantizer_contract,
    disable_adc_observers,
    enable_adc_observers,
    finish_input_range_calibration,
    finish_smoothquant_calibration,
    merge_qat_lora_adapters,
    set_qat_config,
    set_qat_lora_enabled,
    start_input_range_calibration,
    start_smoothquant_calibration,
    wrap_qat_lora_adapters,
    wrap_qat_model,
)
from imc_challenge import quantization
from imc_challenge.quantization import fake_quantize, quantize_symmetric
from imc_challenge.quantization import adc_fake_quantize


def test_fake_quantize_uses_ste_gradient():
    x = torch.tensor([-1.0, -0.2, 0.2, 1.0], requires_grad=True)

    y = fake_quantize(x, bits=3)
    y.sum().backward()

    assert y.unique().numel() <= 8
    assert torch.allclose(x.grad, torch.ones_like(x))


def test_disable_adc_observers_removes_training_time_telemetry_state():
    model = nn.Sequential(nn.Linear(4, 3))
    wrap_qat_model(
        model,
        QATConfig(backend="aimc", adc_bits=6, adc_mode="fixed", adc_clip=1.0),
    )

    enable_adc_observers(model, max_samples=32)
    assert model[0]._adc_observer is not None

    disable_adc_observers(model)

    assert model[0]._adc_observer is None


def test_quantize_symmetric_returns_integer_codes_and_scale():
    x = torch.tensor([-1.0, 0.0, 1.0])

    q, scale = quantize_symmetric(x, bits=3)

    assert q.dtype == torch.int32
    assert q.min() >= -4
    assert q.max() <= 3
    assert scale > 0


def test_quantize_symmetric_per_row_isolates_activation_outlier():
    x = torch.tensor([[0.1, -0.1], [100.0, 1.0]])

    global_codes, _ = quantize_symmetric(x, bits=8)
    row_codes, row_scales = quantize_symmetric(x, bits=8, per_row=True)

    assert torch.equal(global_codes[0], torch.zeros(2, dtype=torch.int32))
    assert torch.equal(row_codes[0], torch.tensor([127, -127], dtype=torch.int32))
    assert row_scales.shape == (2, 1)


def test_quantize_symmetric_rejects_row_and_channel_granularity_together():
    with pytest.raises(ValueError, match="mutually exclusive"):
        quantize_symmetric(torch.ones(2, 3), bits=8, per_channel_axis=0, per_row=True)


def test_qat_fake_linear_uses_per_row_activation_scale():
    torch.manual_seed(5)
    layer = nn.Linear(3, 2, bias=True)
    wrapper = QATWrapper(
        layer,
        QATConfig(
            input_bits=8,
            weight_bits=8,
            backend="fake",
            linear_input_granularity="row",
            fast_ops=True,
        ),
        "linear",
    )
    x = torch.tensor([[[0.1, -0.1, 0.05], [100.0, 1.0, -2.0]]])

    actual = wrapper(x)
    expected = F.linear(
        fake_quantize(x, bits=8, per_row=True),
        fake_quantize(layer.weight, bits=8, per_channel_axis=0),
        layer.bias,
    )

    assert torch.equal(actual, expected)


def test_qat_linear_supports_raoq_per_tensor_weight_quantization():
    layer = nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[0.01, -0.01, 0.02], [1.0, -0.5, 0.25]]))
    wrapper = QATWrapper(
        layer,
        QATConfig(
            backend="fake",
            input_bits=8,
            weight_bits=4,
            weight_quantization_granularity="tensor",
            fast_ops=False,
        ),
        "linear",
    )
    x = torch.tensor([[1.0, -1.0, 0.5]])

    actual = wrapper(x)
    expected = F.linear(
        fake_quantize(x, bits=8),
        fake_quantize(layer.weight, bits=4),
    )

    assert torch.equal(actual, expected)


def test_float_backend_and_disabled_adapter_replay_original_base_model():
    torch.manual_seed(7)
    model = wrap_qat_model(
        nn.Sequential(nn.Linear(3, 2, bias=True)),
        QATConfig(backend="float"),
    )
    base = model[0].module
    assert wrap_qat_lora_adapters(model, rank=2, alpha=2.0) == 1
    adapter = model[0]
    assert isinstance(adapter, QATLoRALinear)
    with torch.no_grad():
        adapter.lora_b.fill_(0.5)
    x = torch.randn(4, 3)

    adapted = model(x)
    assert set_qat_lora_enabled(model, False) == 1
    teacher = model(x)
    assert set_qat_lora_enabled(model, True) == 1

    assert torch.equal(teacher, F.linear(x, base.weight, base.bias))
    assert not torch.equal(adapted, teacher)


def test_raoq_activation_shift_preserves_affine_quantized_linear_without_adc():
    layer = nn.Linear(4, 2, bias=True)
    with torch.no_grad():
        layer.weight.copy_(
            torch.tensor([[1.0, -0.5, 0.25, 0.75], [-0.25, 0.5, 1.0, -1.0]])
        )
        layer.bias.copy_(torch.tensor([0.1, -0.2]))
    wrapper = QATWrapper(
        layer,
        QATConfig(
            input_bits=8,
            weight_bits=8,
            backend="aimc",
            tile_rows=2,
            linear_input_granularity="row",
            raoq_a_shift=True,
            fast_ops=False,
        ),
        "linear",
    )
    x = torch.tensor([[[0.0, 0.05, 0.1, 4.0], [-0.2, 0.0, 0.3, 1.5]]])

    actual = wrapper(x)
    shifted, correction = quantization.raoq_activation_shift(x, bits=8, per_row=True)
    affine_quantized = shifted + correction
    weight = fake_quantize(layer.weight, bits=8, per_channel_axis=0)
    expected = F.linear(affine_quantized, weight, layer.bias)

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_raoq_clean_affine_quantizer_matches_adc_off_shift_contract():
    layer = nn.Linear(4, 2, bias=True)
    with torch.no_grad():
        layer.weight.copy_(
            torch.tensor([[1.0, -0.5, 0.25, 0.75], [-0.25, 0.5, 1.0, -1.0]])
        )
        layer.bias.copy_(torch.tensor([0.1, -0.2]))
    wrapper = QATWrapper(
        layer,
        QATConfig(
            input_bits=4,
            weight_bits=8,
            backend="fake",
            linear_input_granularity="static",
            raoq_affine_activation=True,
            fast_ops=False,
        ),
        "linear",
    )
    calibration = torch.tensor([[-1.0, 0.0, 1.0, 3.0]])
    start_input_range_calibration(wrapper, std_alpha=0.01)
    wrapper(calibration)
    finish_input_range_calibration(wrapper)
    x = torch.tensor([[-2.0, 0.5, 2.0, 5.0]])

    clean_contract = activation_quantizer_contract(wrapper)
    clean_output = wrapper(x)
    wrapper.config = replace(
        wrapper.config,
        backend="aimc",
        raoq_a_shift=True,
        tile_rows=2,
    )
    shifted_contract = activation_quantizer_contract(wrapper)
    shifted_output = wrapper(x)

    assert clean_contract["sha256"] == shifted_contract["sha256"]
    assert clean_contract["rows"][0]["quantizer"] == "raoq_affine"
    assert torch.allclose(shifted_output, clean_output, atol=1e-5, rtol=1e-5)


def test_raoq_lsq_affine_quantizer_matches_paper_ste_gradients():
    x = torch.tensor([-2.0, 0.2, 1.6, 5.0], requires_grad=True)
    scale = torch.tensor(1.0, requires_grad=True)
    offset = torch.tensor(0.0, requires_grad=True)

    shifted, correction = quantization.raoq_activation_shift(
        x,
        bits=2,
        scale=scale,
        offset=offset,
    )
    affine = shifted + correction
    affine.sum().backward()

    assert torch.equal(affine, torch.tensor([0.0, 0.0, 2.0, 3.0]))
    assert torch.allclose(x.grad, torch.tensor([0.0, 1.0, 1.0, 0.0]))
    assert scale.grad == pytest.approx(3.2)
    assert offset.grad == pytest.approx(2.0)


def test_raoq_lsq_gradient_scale_preserves_forward_and_scales_qparams_only():
    x = torch.tensor([-2.0, 0.2, 1.6, 5.0], requires_grad=True)
    scale = torch.tensor(1.0, requires_grad=True)
    offset = torch.tensor(0.0, requires_grad=True)

    shifted, correction = quantization.raoq_activation_shift(
        x,
        bits=2,
        scale=scale,
        offset=offset,
        parameter_gradient_scale=0.25,
    )
    affine = shifted + correction
    affine.sum().backward()

    assert torch.equal(affine, torch.tensor([0.0, 0.0, 2.0, 3.0]))
    assert torch.allclose(x.grad, torch.tensor([0.0, 1.0, 1.0, 0.0]))
    assert scale.grad == pytest.approx(0.8)
    assert offset.grad == pytest.approx(0.5)


def test_lsq_plus_weight_quantizer_matches_paper_ste_gradients():
    weight = torch.tensor([-3.0, -0.2, 0.6, 2.0], requires_grad=True)
    scale = torch.tensor(1.0, requires_grad=True)

    quantized = quantization.lsq_weight_fake_quantize(
        weight,
        bits=2,
        scale=scale,
        parameter_gradient_scale=0.25,
    )
    quantized.sum().backward()

    assert torch.equal(quantized, torch.tensor([-2.0, 0.0, 1.0, 1.0]))
    assert torch.allclose(weight.grad, torch.tensor([0.0, 1.0, 1.0, 0.0]))
    assert scale.grad == pytest.approx(-0.1)


def test_lsq_plus_weight_scale_uses_gaussian_initialization_and_enters_contract():
    layer = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[-2.0, 0.0], [1.0, 3.0]]))
    wrapper = QATWrapper(
        layer,
        QATConfig(
            backend="fake",
            weight_bits=4,
            weight_quantization_granularity="tensor",
            weight_quantizer="lsq_plus",
            fast_ops=False,
        ),
        "linear",
    )
    weight = layer.weight.detach().float()
    mean = weight.mean()
    std = weight.std(unbiased=False)
    expected = torch.maximum((mean - 3.0 * std).abs(), (mean + 3.0 * std).abs())
    expected = expected / 8

    output = wrapper(torch.tensor([[1.0, -1.0]]))
    output.sum().backward()
    contract = activation_quantizer_contract(wrapper)

    assert wrapper.get_lsq_weight_scale().item() == pytest.approx(expected.item())
    assert wrapper._lsq_weight_scale.grad is not None
    assert contract["rows"][0]["weight_quantizer"] == "lsq_plus"
    assert contract["rows"][0]["weight_scale"] == pytest.approx(expected.item())


def test_log_parameterization_preserves_lsq_scale_and_positive_feasible_set():
    layer = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[-2.0, 0.0], [1.0, 3.0]]))
    wrapper = QATWrapper(
        layer,
        QATConfig(
            backend="fake",
            weight_bits=4,
            weight_quantization_granularity="tensor",
            weight_quantizer="lsq_plus",
            scale_parameterization="log",
            fast_ops=False,
        ),
        "linear",
    )
    weight = layer.weight.detach().float()
    mean = weight.mean()
    std = weight.std(unbiased=False)
    expected = torch.maximum((mean - 3.0 * std).abs(), (mean + 3.0 * std).abs()) / 8

    torch.testing.assert_close(wrapper.get_lsq_weight_scale(), expected)
    torch.testing.assert_close(wrapper._lsq_weight_scale.detach(), expected.log())

    optimizer = torch.optim.SGD([wrapper._lsq_weight_scale], lr=2.5e-4)
    wrapper._lsq_weight_scale.grad = torch.full_like(
        wrapper._lsq_weight_scale, 10_000.0
    )
    optimizer.step()

    effective = wrapper.get_lsq_weight_scale()
    assert torch.isfinite(effective).all()
    assert torch.all(effective > 0.0)


def test_scale_parameterization_is_checkpointed_and_mismatch_is_rejected():
    log_config = QATConfig(
        backend="fake",
        weight_quantizer="lsq_plus",
        scale_parameterization="log",
    )
    source = QATWrapper(nn.Linear(3, 2), log_config, "linear")
    state = source.state_dict()
    replay = QATWrapper(nn.Linear(3, 2), log_config, "linear")

    replay.load_state_dict(state, strict=True)

    torch.testing.assert_close(
        replay.get_lsq_weight_scale(), source.get_lsq_weight_scale()
    )
    contract = activation_quantizer_contract(replay)
    assert contract["rows"][0]["scale_parameterization"] == "log"

    incompatible = QATWrapper(
        nn.Linear(3, 2),
        replace(log_config, scale_parameterization="direct"),
        "linear",
    )
    with pytest.raises(RuntimeError, match="scale parameterization"):
        incompatible.load_state_dict(state, strict=True)


def test_raoq_hardware_k_uses_nominal_lsq_weight_full_scale(monkeypatch):
    layer = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[-1.0, 1.0]]))
    wrapper = QATWrapper(
        layer,
        QATConfig(
            backend="aimc",
            input_bits=8,
            weight_bits=4,
            weight_quantization_granularity="tensor",
            weight_quantizer="lsq_plus",
            linear_input_granularity="static",
            adc_bits=8,
            adc_mode="fixed",
            adc_rounding="floor",
            adc_hardware_k=4.0,
            adc_range_model="mapped",
            tile_rows=2,
            fast_ops=False,
        ),
        "linear",
    )
    with torch.no_grad():
        wrapper._input_range.fill_(1.0)
        wrapper._lsq_weight_scale.fill_(0.5)
    observed = {}

    def capture_config(x, weight, bias, config, **kwargs):
        observed["weight_range"] = config.adc_weight_range
        return F.linear(x, weight, bias)

    monkeypatch.setattr(qat_module, "analog_tile_linear", capture_config)

    wrapper(torch.tensor([[0.25, -0.5]]))

    assert torch.as_tensor(observed["weight_range"]).item() == pytest.approx(3.5)


def test_raoq_wrapper_uses_lsq_activation_gradient_scale(monkeypatch):
    wrapper = QATWrapper(
        nn.Linear(3, 2, bias=False),
        QATConfig(
            backend="fake",
            input_bits=4,
            linear_input_granularity="static",
            raoq_affine_activation=True,
            raoq_affine_learnable=True,
        ),
        layer_name="linear",
    )
    with torch.no_grad():
        wrapper._raoq_affine_scale.fill_(0.25)
        wrapper._raoq_affine_offset.zero_()
    observed = {}
    original = quantization.raoq_activation_shift

    def capture_gradient_scale(*args, **kwargs):
        observed["value"] = kwargs["parameter_gradient_scale"]
        return original(*args, **kwargs)

    monkeypatch.setattr(qat_module, "raoq_activation_shift", capture_gradient_scale)

    wrapper(torch.randn(2, 3))

    assert observed["value"] == pytest.approx(1.0 / (2 * 3 * 15) ** 0.5)


def test_boundary_layers_remain_quantized_but_use_the_digital_path():
    hardware = QATConfig(
        backend="aimc",
        adc_bits=6,
        adc_mode="fixed",
        adc_clip=1.0,
        weight_quantizer="lsq_plus",
    )
    model = wrap_qat_model(
        nn.Sequential(
            nn.Linear(3, 4),
            nn.ReLU(),
            nn.Linear(4, 2),
            nn.Linear(2, 1),
        ),
        hardware,
    )

    marked = qat_module.mark_boundary_layers_digital(model)
    set_qat_config(model, hardware)
    contract = activation_quantizer_contract(model)

    assert marked == ("0", "3")
    assert isinstance(model[0], QATWrapper)
    assert isinstance(model[3], QATWrapper)
    assert model[0].config.backend == "fake"
    assert model[0].config.adc_bits is None
    assert model[2].config.backend == "aimc"
    assert model[2].config.adc_bits == 6
    assert model[3].config.backend == "fake"
    assert [row["execution_path"] for row in contract["rows"]] == [
        "digital",
        "mapped",
        "digital",
    ]
    assert all(row["weight_quantizer"] == "lsq_plus" for row in contract["rows"])
    assert contract["schema_version"] == 4
    assert all(
        row["adc_placement"] == "physical_partial_sum" for row in contract["rows"]
    )


def test_raoq_learnable_affine_parameters_initialize_and_enter_contract():
    wrapper = QATWrapper(
        nn.Linear(3, 2, bias=False),
        QATConfig(
            backend="fake",
            input_bits=4,
            weight_bits=8,
            linear_input_granularity="static",
            raoq_affine_activation=True,
            raoq_affine_learnable=True,
            fast_ops=False,
        ),
        "fc",
    )
    calibration = torch.tensor([[-1.0, 0.0, 3.0]])
    start_input_range_calibration(wrapper, std_alpha=0.01)
    wrapper(calibration)
    finish_input_range_calibration(wrapper)

    scale, offset = wrapper.get_raoq_affine_parameters()
    output = wrapper(torch.tensor([[-0.5, 0.5, 2.0]]))
    output.sum().backward()
    contract = activation_quantizer_contract(wrapper)

    assert scale.item() == pytest.approx(4.0 / 15.0)
    assert offset.item() == pytest.approx(-1.0)
    assert wrapper._raoq_affine_scale.grad is not None
    assert wrapper._raoq_affine_offset.grad is not None
    assert contract["rows"][0]["affine_scale"] == pytest.approx(4.0 / 15.0)
    assert contract["rows"][0]["affine_offset"] == pytest.approx(-1.0)


def test_log_parameterization_stores_effective_affine_calibration_scale():
    wrapper = QATWrapper(
        nn.Linear(3, 2, bias=False),
        QATConfig(
            backend="fake",
            input_bits=4,
            linear_input_granularity="static",
            raoq_affine_activation=True,
            raoq_affine_learnable=True,
            scale_parameterization="log",
            fast_ops=False,
        ),
        "fc",
    )
    calibration = torch.tensor([[-1.0, 0.0, 3.0]])

    start_input_range_calibration(wrapper, std_alpha=0.01)
    wrapper(calibration)
    finish_input_range_calibration(wrapper)

    scale, offset = wrapper.get_raoq_affine_parameters()
    assert scale.item() == pytest.approx(4.0 / 15.0)
    assert offset.item() == pytest.approx(-1.0)
    assert wrapper._raoq_affine_scale.item() == pytest.approx(
        torch.tensor(4.0 / 15.0).log().item()
    )


def test_raoq_mse_grid_initialization_reduces_outlier_quantization_error():
    calibration = torch.tensor(
        [[-1.0, -0.5, 0.0, 0.5, 1.0] * 32 + [50.0]],
        dtype=torch.float32,
    )
    minmax = QATWrapper(
        nn.Linear(calibration.shape[-1], 1, bias=False),
        QATConfig(
            backend="fake",
            input_bits=4,
            linear_input_granularity="static",
            raoq_affine_activation=True,
            raoq_affine_learnable=True,
            raoq_affine_init="minmax",
        ),
        "minmax",
    )
    mse_grid = QATWrapper(
        nn.Linear(calibration.shape[-1], 1, bias=False),
        replace(minmax.config, raoq_affine_init="mse_grid"),
        "mse_grid",
    )
    for wrapper in (minmax, mse_grid):
        start_input_range_calibration(wrapper, std_alpha=0.01)
        wrapper(calibration)
        finish_input_range_calibration(wrapper)

    def reconstruction_mse(wrapper):
        scale, offset = wrapper.get_raoq_affine_parameters()
        shifted, correction = quantization.raoq_activation_shift(
            calibration,
            bits=4,
            scale=scale,
            offset=offset,
        )
        return F.mse_loss(shifted + correction, calibration)

    assert reconstruction_mse(mse_grid) < reconstruction_mse(minmax)
    assert (
        mse_grid.get_raoq_affine_parameters()[0]
        < minmax.get_raoq_affine_parameters()[0]
    )


def test_raoq_activation_shift_rejects_jia_bpbs_semantics():
    wrapper = QATWrapper(
        nn.Linear(4, 2),
        QATConfig(
            backend="aimc",
            aimc_datapath="jia_bpbs",
            raoq_a_shift=True,
        ),
        "linear",
    )

    with pytest.raises(ValueError, match="generic AIMC tiles"):
        wrapper(torch.ones(1, 4))


def test_raoq_activation_shift_can_target_only_nonlinear_projection_inputs():
    layer = nn.Linear(4, 2, bias=False)
    config = QATConfig(
        input_bits=8,
        weight_bits=8,
        backend="fake",
        linear_input_granularity="row",
        raoq_a_shift=True,
        raoq_a_shift_patterns=(r"mlp\.down_proj$",),
        fast_ops=False,
    )
    selected = QATWrapper(layer, config, "model.layers.0.mlp.down_proj")
    unselected = QATWrapper(layer, config, "model.layers.0.self_attn.q_proj")
    x = torch.tensor([[[0.0, 0.05, 0.1, 4.0]]])

    selected_output = selected(x)
    unselected_output = unselected(x)
    symmetric_expected = F.linear(
        fake_quantize(x, bits=8, per_row=True),
        fake_quantize(layer.weight, bits=8, per_channel_axis=0),
    )

    assert not torch.allclose(selected_output, symmetric_expected)
    assert torch.equal(unselected_output, symmetric_expected)


def test_static_raoq_activation_shift_reuses_calibrated_affine_range():
    layer = nn.Linear(3, 1, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.0, -0.5, 0.25]]))
    wrapper = QATWrapper(
        layer,
        QATConfig(
            input_bits=4,
            weight_bits=8,
            backend="fake",
            linear_input_granularity="static",
            raoq_a_shift=True,
            fast_ops=False,
        ),
        "mlp.fc2",
    )
    calibration = torch.tensor([[-1.0, 0.0, 3.0]])
    start_input_range_calibration(wrapper, std_alpha=0.01)
    wrapper(calibration)
    finish_input_range_calibration(wrapper)

    actual = wrapper(torch.tensor([[-2.0, 1.0, 5.0]]))
    shifted, correction = quantization.raoq_activation_shift(
        torch.tensor([[-2.0, 1.0, 5.0]]),
        bits=4,
        minimum=-1.0,
        maximum=3.0,
    )
    expected = F.linear(
        shifted + correction,
        fake_quantize(layer.weight, bits=8, per_channel_axis=0),
    )

    assert wrapper.get_raoq_a_shift_range() == pytest.approx((-1.0, 3.0))
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)


def test_raoq_only_calibration_preserves_checkpoint_input_range():
    wrapper = QATWrapper(
        nn.Linear(3, 2, bias=False),
        QATConfig(
            backend="fake",
            input_bits=8,
            weight_bits=8,
            linear_input_granularity="static",
            raoq_a_shift=True,
            fast_ops=False,
        ),
        "fc",
    )
    wrapper._input_range.fill_(3.25)

    calibrated = start_input_range_calibration(
        wrapper,
        std_alpha=18.0,
        preserve_input_range=True,
        raoq_only=True,
    )
    wrapper(torch.tensor([[-1.0, 0.0, 2.0], [0.5, 1.0, 3.0]]))
    finished = finish_input_range_calibration(wrapper, raoq_only=True)

    assert calibrated == 1
    assert finished == 1
    assert wrapper.get_input_range() == pytest.approx(3.25)
    assert wrapper.get_raoq_a_shift_range() == pytest.approx((-1.0, 3.0))


def test_static_raoq_mapped_range_uses_shifted_dac_magnitude():
    wrapper = QATWrapper(
        nn.Linear(3, 1, bias=False),
        QATConfig(
            input_bits=4,
            backend="aimc",
            linear_input_granularity="static",
            raoq_a_shift=True,
            adc_bits=6,
            adc_mode="fixed",
            adc_clip=4.0,
            adc_range_model="mapped",
        ),
        "mlp.fc2",
    )
    start_input_range_calibration(wrapper, std_alpha=0.01)
    wrapper(torch.tensor([[-1.0, 0.0, 3.0]]))
    finish_input_range_calibration(wrapper)

    mapped_range = wrapper._cim_config().adc_input_range

    assert torch.as_tensor(mapped_range).item() == pytest.approx(32.0 / 15.0)


def test_raoq_hardware_k_derives_paper_adc_full_scale():
    wrapper = QATWrapper(
        nn.Linear(8, 1, bias=False),
        QATConfig(
            input_bits=4,
            weight_bits=4,
            backend="aimc",
            tile_rows=8,
            linear_input_granularity="static",
            raoq_affine_activation=True,
            raoq_a_shift=True,
            adc_bits=6,
            adc_mode="fixed",
            adc_hardware_k=4.0,
            adc_range_model="mapped",
        ),
        "linear",
    )
    start_input_range_calibration(wrapper, std_alpha=0.01)
    wrapper(torch.tensor([[-1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, 3.0]]))
    finish_input_range_calibration(wrapper)
    weight = torch.ones(1, 8)

    clip = cim_simulator._adc_clip_for_weight_mapping(
        wrapper._cim_config(weight),
        weight,
    )

    assert torch.as_tensor(clip).item() == pytest.approx(7.75)


def test_raoq_hardware_k_rejects_absolute_range_api():
    cfg = CIMConfig(
        adc_bits=8,
        adc_mode="fixed",
        adc_range_model="absolute",
        adc_hardware_k=4.0,
    )

    with pytest.raises(ValueError, match="mapped ADC range"):
        cim_simulator._adc_clip_for_weight_mapping(cfg, torch.ones(1, 8))


def test_raoq_hardware_k_uses_physical_rows_for_partial_last_tile():
    cfg = CIMConfig(
        tile_rows=8,
        input_bits=4,
        adc_bits=6,
        adc_mode="fixed",
        adc_range_model="mapped",
        adc_input_range=32.0 / 15.0,
        adc_weight_range=1.0,
        adc_hardware_k=4.0,
        adc_input_code_ratio=15.0 / 8.0,
    )
    weight_tiles = torch.ones(1, 2, 8)
    weight_tiles[:, 1].mul_(0.25)

    clip = cim_simulator._adc_clip_for_weight_mapping(
        cfg,
        weight_tiles,
        tile_axis=1,
    )

    assert torch.as_tensor(clip).item() == pytest.approx(7.75)


def test_raoq_hardware_k_vectorized_path_matches_reference():
    torch.manual_seed(44)
    x = torch.randn(2, 10)
    weight = torch.randn(3, 10)
    config = CIMConfig(
        tile_rows=8,
        input_bits=4,
        weight_bits=4,
        adc_bits=6,
        adc_mode="fixed",
        adc_rounding="floor",
        adc_range_model="mapped",
        adc_input_range=2.0,
        adc_weight_range=weight.abs().amax(),
        adc_hardware_k=4.0,
        adc_input_code_ratio=15.0 / 8.0,
    )

    reference = analog_tile_linear_reference(x, weight, None, config)
    vectorized = analog_tile_linear_vectorized(x, weight, None, config)

    assert torch.equal(vectorized, reference)


def test_static_raoq_activation_shift_preserves_quantized_conv2d_without_adc():
    layer = nn.Conv2d(1, 2, kernel_size=2, bias=True)
    with torch.no_grad():
        layer.weight.copy_(
            torch.tensor(
                [
                    [[[1.0, -0.5], [0.25, 0.75]]],
                    [[[-0.25, 0.5], [1.0, -1.0]]],
                ]
            )
        )
        layer.bias.copy_(torch.tensor([0.1, -0.2]))
    wrapper = QATWrapper(
        layer,
        QATConfig(
            input_bits=4,
            weight_bits=8,
            backend="aimc",
            tile_rows=2,
            linear_input_granularity="static",
            raoq_a_shift=True,
            fast_ops=False,
        ),
        "stage.0.conv",
    )
    x = torch.tensor([[[[-1.0, 0.0], [1.0, 3.0]]]])
    start_input_range_calibration(wrapper, std_alpha=0.01)
    wrapper(x)
    finish_input_range_calibration(wrapper)

    actual = wrapper(x)
    shifted, correction = quantization.raoq_activation_shift(
        x,
        bits=4,
        minimum=-1.0,
        maximum=3.0,
    )
    weight = fake_quantize(layer.weight, bits=8, per_channel_axis=0)
    expected = F.conv2d(shifted + correction, weight, layer.bias)

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_static_raoq_conv2d_offset_correction_respects_zero_padding():
    layer = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=True)
    with torch.no_grad():
        layer.weight.copy_(
            torch.tensor([[[[1.0, -0.5, 0.25], [0.75, -1.0, 0.5], [0.2, 0.4, -0.3]]]])
        )
        layer.bias.fill_(0.1)
    wrapper = QATWrapper(
        layer,
        QATConfig(
            input_bits=4,
            weight_bits=8,
            backend="aimc",
            tile_rows=4,
            linear_input_granularity="static",
            raoq_a_shift=True,
            fast_ops=False,
        ),
        "stage.0.padded_conv",
    )
    x = torch.tensor([[[[-1.0, 0.0], [1.0, 3.0]]]])
    start_input_range_calibration(wrapper, std_alpha=0.01)
    wrapper(x)
    finish_input_range_calibration(wrapper)

    actual = wrapper(x)
    shifted, correction = quantization.raoq_activation_shift(
        x,
        bits=4,
        minimum=-1.0,
        maximum=3.0,
    )
    weight = fake_quantize(layer.weight, bits=8, per_channel_axis=0)
    expected = F.conv2d(
        shifted + correction,
        weight,
        layer.bias,
        padding=layer.padding,
    )

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_legacy_non_raoq_checkpoint_loads_without_new_shift_buffers():
    config = QATConfig(backend="fake", linear_input_granularity="static")
    source = QATWrapper(nn.Linear(3, 2), config, "linear")
    state = source.state_dict()
    state.pop("_raoq_a_shift_min")
    state.pop("_raoq_a_shift_max")
    replay = QATWrapper(nn.Linear(3, 2), config, "linear")

    replay.load_state_dict(state, strict=True)

    assert torch.isnan(replay._raoq_a_shift_min)
    assert torch.isnan(replay._raoq_a_shift_max)


def test_raoq_checkpoint_rejects_missing_lsq_plus_weight_scales():
    config = QATConfig(
        backend="fake",
        weight_quantization_granularity="tensor",
        weight_quantizer="lsq_plus",
    )
    source = QATWrapper(nn.Linear(3, 2), config, "linear")
    state = source.state_dict()
    state.pop("_lsq_weight_scale")
    replay = QATWrapper(nn.Linear(3, 2), config, "linear")
    replay.load_state_dict(state, strict=True)

    with pytest.raises(ValueError, match="missing LSQ\\+ weight scales"):
        qat_module.validate_lsq_weight_scale_checkpoint(replay)


def test_fixed_adc_quantization_uses_configured_clip_not_tensor_absmax():
    x = torch.tensor([-1.0, -0.2, 0.2, 1.0])

    y = adc_fake_quantize(x, bits=3, mode="fixed", clip=1.0)
    y_scaled = adc_fake_quantize(x * 2.0, bits=3, mode="fixed", clip=1.0)

    assert y.min() >= -4.0 / 3.0
    assert y.max() <= 1.0
    assert y_scaled.max() == y.max()
    assert y_scaled.min() == torch.tensor(-4.0 / 3.0)


def test_fixed_adc_floor_rounding_matches_raoq_codebook():
    x = torch.tensor([-1.2, -0.2, 0.2, 1.2])

    nearest = quantization.adc_quantize(
        x,
        bits=3,
        mode="fixed",
        step=1.0,
        rounding="nearest",
        ste=False,
    )
    floor = quantization.adc_quantize(
        x,
        bits=3,
        mode="fixed",
        step=1.0,
        rounding="floor",
        ste=False,
    )

    assert torch.equal(nearest.codes, torch.tensor([-1, 0, 0, 1]))
    assert torch.equal(floor.codes, torch.tensor([-2, -1, 0, 1]))


def test_fixed_adc_quantization_requires_hardware_range():
    x = torch.tensor([0.0])

    try:
        adc_fake_quantize(x, bits=3, mode="fixed")
    except ValueError as exc:
        assert "requires clip or step" in str(exc)
    else:
        raise AssertionError("fixed ADC quantization should require clip or step")


def test_analog_tile_linear_matches_linear_when_ideal():
    x = torch.randn(3, 7)
    weight = torch.randn(5, 7)
    bias = torch.randn(5)
    cfg = CIMConfig(tile_rows=3, alpha=0.0, noise_std=0.0, adc_bits=None)

    y = analog_tile_linear(x, weight, bias, cfg)

    assert torch.allclose(y, F.linear(x, weight, bias), atol=1e-5, rtol=1e-5)


def test_analog_tile_linear_fixed_adc_uses_same_levels_across_batches():
    weight = torch.eye(3)
    cfg = CIMConfig(tile_rows=3, alpha=0.0, adc_bits=3, adc_mode="fixed", adc_clip=1.0)

    y_small = analog_tile_linear(torch.tensor([[0.2, 0.4, 0.6]]), weight, None, cfg)
    y_large = analog_tile_linear(torch.tensor([[2.0, 4.0, 6.0]]), weight, None, cfg)

    assert y_large.max() == y_small.new_tensor(1.0)
    assert torch.all(y_large == y_small.new_tensor(1.0))
    assert torch.all(y_small < y_large)


def test_mapped_adc_range_scales_with_dac_and_per_channel_weight_mapping():
    x = torch.tensor([[1.0, 1.0]])
    weight = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    cfg = CIMConfig(
        tile_rows=2,
        adc_bits=3,
        adc_mode="fixed",
        adc_clip=1.0,
        adc_range_model="mapped",
        adc_input_range=1.0,
    )

    output = analog_tile_linear(x, weight, None, cfg)

    assert torch.equal(output, torch.tensor([[1.0, 2.0]]))


def test_mapped_adc_range_is_equivariant_to_weight_mapping_scale():
    x = torch.tensor([[0.4, -0.2, 0.1, 0.3]])
    weight = torch.tensor([[0.5, -0.3, 0.2, 0.4]])
    cfg = CIMConfig(
        tile_rows=2,
        adc_bits=4,
        adc_mode="fixed",
        adc_clip=2.0,
        adc_range_model="mapped",
        adc_input_range=0.5,
    )

    base = analog_tile_linear(x, weight, None, cfg)
    scaled = analog_tile_linear(x, 7.0 * weight, None, cfg)

    assert torch.allclose(scaled, 7.0 * base, atol=1e-6, rtol=1e-6)


def test_mapped_adc_vectorized_path_matches_reference():
    torch.manual_seed(109)
    x = torch.randn(2, 3, 11)
    weight = torch.randn(7, 11)
    cfg = CIMConfig(
        tile_rows=4,
        adc_bits=6,
        adc_mode="fixed",
        adc_clip=12.0,
        adc_range_model="mapped",
        adc_input_range=3.5,
        adc_gain_mismatch_std=0.01,
        adc_offset_mismatch_std_lsb=0.1,
        adc_inl_std_lsb=0.2,
        seed=111,
    )

    reference = analog_tile_linear_reference(x, weight, None, cfg)
    vectorized = analog_tile_linear_vectorized(x, weight, None, cfg)

    assert torch.equal(vectorized, reference)


def test_vectorized_generic_tile_matches_reference_with_fixed_adc_transfer():
    torch.manual_seed(113)
    x = torch.randn(2, 3, 11)
    weight = torch.randn(7, 11)
    bias = torch.randn(7)
    cfg = CIMConfig(
        generic_implementation="vectorized",
        tile_rows=4,
        adc_bits=4,
        adc_mode="fixed",
        adc_step=0.25,
        alpha=0.2,
        ir_drop=0.1,
        adc_gain_mismatch_std=0.01,
        adc_offset_mismatch_std_lsb=0.1,
        adc_inl_std_lsb=0.2,
        seed=127,
    )

    reference = analog_tile_linear_reference(x, weight, bias, cfg)
    vectorized = analog_tile_linear_vectorized(x, weight, bias, cfg)

    assert torch.allclose(vectorized, reference, atol=2e-5, rtol=1e-5)


def test_vectorized_generic_tile_matches_reference_ste_gradients():
    torch.manual_seed(131)
    x_reference = torch.randn(2, 9, requires_grad=True)
    weight_reference = torch.randn(5, 9, requires_grad=True)
    x_vectorized = x_reference.detach().clone().requires_grad_()
    weight_vectorized = weight_reference.detach().clone().requires_grad_()
    cfg = CIMConfig(
        tile_rows=4,
        adc_bits=4,
        adc_mode="fixed",
        adc_step=0.25,
        alpha=0.15,
    )

    reference = analog_tile_linear_reference(x_reference, weight_reference, None, cfg)
    vectorized = analog_tile_linear_vectorized(
        x_vectorized, weight_vectorized, None, cfg
    )
    reference.square().sum().backward()
    vectorized.square().sum().backward()

    assert torch.allclose(vectorized, reference, atol=2e-5, rtol=1e-5)
    assert torch.allclose(x_vectorized.grad, x_reference.grad, atol=2e-5, rtol=1e-5)
    assert torch.allclose(
        weight_vectorized.grad, weight_reference.grad, atol=2e-5, rtol=1e-5
    )


def test_vectorized_generic_tile_chunks_output_lanes_to_partial_budget(monkeypatch):
    torch.manual_seed(133)
    x_reference = torch.randn(2, 3, 11, requires_grad=True)
    weight_reference = torch.randn(7, 11, requires_grad=True)
    x_chunked = x_reference.detach().clone().requires_grad_()
    weight_chunked = weight_reference.detach().clone().requires_grad_()
    einsum_output_lanes = []
    original_einsum = torch.einsum

    def recording_einsum(equation, *operands):
        if equation == "...tm,otm->...to":
            einsum_output_lanes.append(operands[1].shape[0])
        return original_einsum(equation, *operands)

    monkeypatch.setattr(torch, "einsum", recording_einsum)
    cfg = CIMConfig(
        tile_rows=4,
        adc_bits=6,
        adc_mode="fixed",
        adc_clip=1.5,
        adc_range_model="mapped",
        adc_input_range=2.0,
        generic_max_partial_elements=36,
    )

    reference = analog_tile_linear_reference(x_reference, weight_reference, None, cfg)
    chunked = analog_tile_linear_vectorized(x_chunked, weight_chunked, None, cfg)
    reference.square().sum().backward()
    chunked.square().sum().backward()

    assert len(einsum_output_lanes) > 1
    assert max(einsum_output_lanes) <= 2
    assert torch.equal(chunked, reference)
    assert torch.allclose(x_chunked.grad, x_reference.grad, atol=2e-5, rtol=1e-5)
    assert torch.allclose(
        weight_chunked.grad, weight_reference.grad, atol=2e-5, rtol=1e-5
    )


def test_vectorized_generic_tile_replays_reference_dynamic_noise_streams():
    torch.manual_seed(137)
    x = torch.randn(4, 9)
    weight = torch.randn(5, 9)
    cfg = CIMConfig(
        tile_rows=4,
        adc_bits=4,
        adc_mode="fixed",
        adc_step=0.25,
        noise_std=0.02,
        adc_read_noise_std_lsb=0.68,
        seed=139,
    )

    reference = analog_tile_linear_reference(x, weight, None, cfg)
    vectorized = analog_tile_linear_vectorized(x, weight, None, cfg)

    assert torch.equal(vectorized, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_vectorized_generic_tile_cuda_matches_reference():
    torch.manual_seed(149)
    x = torch.randn(4, 17, device="cuda")
    weight = torch.randn(9, 17, device="cuda")
    cfg = CIMConfig(
        tile_rows=6,
        adc_bits=6,
        adc_mode="fixed",
        adc_step=0.125,
        alpha=0.1,
        adc_inl_std_lsb=0.2,
        adc_read_noise_std_lsb=0.68,
        seed=151,
    )

    reference = analog_tile_linear_reference(x, weight, None, cfg)
    vectorized = analog_tile_linear_vectorized(x, weight, None, cfg)

    assert torch.equal(vectorized, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_vectorized_generic_tile_cuda_uses_fused_fixed_adc(monkeypatch):
    torch.manual_seed(153)
    x = torch.randn(4, 17, device="cuda")
    weight = torch.randn(9, 17, device="cuda")
    cfg = CIMConfig(
        tile_rows=6,
        adc_bits=6,
        adc_mode="fixed",
        adc_clip=1.5,
        adc_range_model="mapped",
        adc_input_range=2.0,
    )
    reference = analog_tile_linear_reference(x, weight, None, cfg)

    def reject_unfused_adc(*args, **kwargs):
        raise AssertionError("vectorized CUDA path used the unfused ADC")

    monkeypatch.setattr(cim_simulator, "adc_quantize", reject_unfused_adc)
    actual = analog_tile_linear_vectorized(x, weight, None, cfg)

    assert torch.equal(actual, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_chunked_vectorized_generic_tile_cuda_matches_reference():
    torch.manual_seed(157)
    x = torch.randn(4, 17, device="cuda")
    weight = torch.randn(9, 17, device="cuda")
    cfg = CIMConfig(
        tile_rows=6,
        adc_bits=6,
        adc_mode="fixed",
        adc_clip=1.5,
        adc_range_model="mapped",
        adc_input_range=2.0,
        generic_max_partial_elements=24,
    )

    reference = analog_tile_linear_reference(x, weight, None, cfg)
    chunked = analog_tile_linear_vectorized(x, weight, None, cfg)

    assert torch.equal(chunked, reference)


def test_qat_linear_quantizes_each_tile_once_and_adds_bias_digitally():
    layer = nn.Linear(2, 1, bias=True)
    with torch.no_grad():
        layer.weight.fill_(1.0)
        layer.bias.fill_(0.25)
    wrapper = QATWrapper(
        layer,
        QATConfig(
            input_bits=8,
            weight_bits=8,
            backend="aimc",
            tile_rows=1,
            adc_bits=2,
            adc_mode="fixed",
            adc_step=1.0,
        ),
        "linear",
    ).eval()

    output = wrapper(torch.tensor([[0.8, 0.8]]))

    assert torch.allclose(output, torch.tensor([[2.25]]))
    assert not torch.allclose(output, torch.tensor([[1.0]]))


def test_layer_output_adc_changes_only_conversion_placement_and_keeps_bias_digital():
    physical_layer = nn.Linear(2, 1, bias=True)
    with torch.no_grad():
        physical_layer.weight.fill_(1.0)
        physical_layer.bias.fill_(0.25)
    output_layer = copy.deepcopy(physical_layer)
    common = {
        "input_bits": 8,
        "weight_bits": 8,
        "backend": "aimc",
        "tile_rows": 1,
        "adc_bits": 3,
        "adc_mode": "fixed",
        "adc_step": 1.0,
        "fast_ops": False,
    }
    physical = QATWrapper(
        physical_layer,
        QATConfig(**common, adc_placement="physical_partial_sum"),
        "physical",
    ).eval()
    surrogate = QATWrapper(
        output_layer,
        QATConfig(**common, adc_placement="layer_output"),
        "surrogate",
    ).eval()
    inputs = torch.tensor([[0.8, -0.2]])

    physical_output = physical(inputs)
    surrogate_output = surrogate(inputs)

    assert physical_output.item() == pytest.approx(1.25)
    assert surrogate_output.item() == pytest.approx(0.25)


def test_layer_output_conv_adc_scales_range_by_tile_count_and_keeps_bias_digital():
    physical_layer = nn.Conv2d(2, 1, kernel_size=1, bias=True)
    with torch.no_grad():
        physical_layer.weight.fill_(1.0)
        physical_layer.bias.fill_(0.25)
    output_layer = copy.deepcopy(physical_layer)
    common = {
        "input_bits": 8,
        "weight_bits": 8,
        "backend": "aimc",
        "tile_rows": 1,
        "adc_bits": 3,
        "adc_mode": "fixed",
        "adc_step": 1.0,
        "fast_ops": False,
    }
    physical = QATWrapper(
        physical_layer,
        QATConfig(**common, adc_placement="physical_partial_sum"),
        "physical",
    ).eval()
    surrogate = QATWrapper(
        output_layer,
        QATConfig(**common, adc_placement="layer_output"),
        "surrogate",
    ).eval()
    inputs = torch.tensor([[[[0.8]], [[-0.2]]]])

    physical_output = physical(inputs)
    surrogate_output = surrogate(inputs)

    assert physical_output.item() == pytest.approx(1.25)
    assert surrogate_output.item() == pytest.approx(0.25)


def test_static_input_range_is_calibrated_once_and_reused_across_batches():
    layer = nn.Linear(3, 1, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1.0)
    wrapper = QATWrapper(
        layer,
        QATConfig(
            input_bits=3,
            weight_bits=8,
            backend="fake",
            linear_input_granularity="static",
            fast_ops=False,
        ),
        "linear",
    )

    with pytest.raises(RuntimeError, match="input range"):
        wrapper(torch.ones(1, 3))

    start_input_range_calibration(wrapper, std_alpha=2.0)
    wrapper(torch.tensor([[-1.0, 0.0, 1.0]]))
    finish_input_range_calibration(wrapper)
    calibrated_range = wrapper.get_input_range()
    output = wrapper(torch.tensor([[100.0, 0.0, 0.0]]))

    assert calibrated_range == pytest.approx(2.0)
    assert output.item() == pytest.approx(calibrated_range)


def test_static_input_range_calibration_can_trim_rare_outliers():
    wrapper = QATWrapper(
        nn.Linear(4, 1, bias=False),
        QATConfig(backend="fake", linear_input_granularity="static"),
        "linear",
    )
    start_input_range_calibration(wrapper, std_alpha=0.01, quantile=0.5)

    wrapper(torch.tensor([[0.0, 0.0, 1.0, 100.0]]))
    finish_input_range_calibration(wrapper)

    assert wrapper.get_input_range() < 2.0


def test_static_input_range_quantile_uses_a_bounded_stratified_sample(monkeypatch):
    wrapper = QATWrapper(
        nn.Linear(1024, 1, bias=False),
        QATConfig(backend="fake", linear_input_granularity="static"),
        "linear",
    )
    observed_sizes = []
    original_quantile = torch.quantile

    def recording_quantile(values, quantile):
        observed_sizes.append(values.numel())
        return original_quantile(values, quantile)

    monkeypatch.setattr(torch, "quantile", recording_quantile)
    start_input_range_calibration(
        wrapper,
        std_alpha=0.01,
        quantile=0.999,
        max_samples=128,
    )

    wrapper(torch.linspace(-2.0, 2.0, 1024).reshape(1, -1))
    finish_input_range_calibration(wrapper)

    assert observed_sizes == [128]
    assert torch.isfinite(wrapper._input_range)


def test_static_input_range_exact_max_does_not_sample_away_an_outlier():
    wrapper = QATWrapper(
        nn.Linear(10, 1, bias=False),
        QATConfig(backend="fake", linear_input_granularity="static"),
        "linear",
    )
    start_input_range_calibration(
        wrapper,
        std_alpha=0.01,
        quantile=1.0,
        max_samples=2,
    )
    values = torch.zeros(1, 10)
    values[0, -1] = 100.0

    wrapper(values)
    finish_input_range_calibration(wrapper)

    assert wrapper.get_input_range() == pytest.approx(100.0)


def test_smoothquant_calibration_preserves_linear_operator_exactly():
    layer = nn.Linear(3, 2, bias=True)
    wrapper = QATWrapper(
        layer,
        QATConfig(
            backend="fake",
            linear_input_granularity="row",
            smoothquant_alpha=0.5,
        ),
        "linear",
    )
    x = torch.tensor([[100.0, 1.0, 0.1], [-80.0, 0.5, -0.2]])
    start_smoothquant_calibration(wrapper)
    wrapper(x)
    finish_smoothquant_calibration(wrapper)

    mapped_x, mapped_weight = wrapper.smoothquant_operands(x, layer.weight)

    assert torch.allclose(
        F.linear(mapped_x, mapped_weight, layer.bias),
        F.linear(x, layer.weight, layer.bias),
        atol=1e-5,
        rtol=1e-5,
    )
    assert not torch.equal(wrapper._smoothquant_scale, torch.ones(3))
    assert mapped_x[:, 0].abs().max() < x[:, 0].abs().max()


def test_qat_wrapper_buffers_follow_a_preplaced_module_device():
    layer = nn.Linear(3, 2, device="meta")

    wrapper = QATWrapper(
        layer,
        QATConfig(
            backend="fake",
            linear_input_granularity="static",
            smoothquant_alpha=0.5,
        ),
        "linear",
    )

    assert wrapper._adc_gain_shift.device == layer.weight.device
    assert wrapper._input_range.device == layer.weight.device
    assert wrapper._smoothquant_scale.device == layer.weight.device
    assert wrapper._smoothquant_activation_absmax.device == layer.weight.device
    assert wrapper._smoothquant_ready.device == layer.weight.device


def test_generic_qat_detaches_hardware_graph_and_keeps_linear_ste(monkeypatch):
    observed = {}

    def fake_hardware_forward(x, weight, bias, cfg, **kwargs):
        observed["grad_enabled"] = torch.is_grad_enabled()
        observed["hardware"] = F.linear(x, weight, bias).detach() + 2.0
        return observed["hardware"]

    monkeypatch.setattr(qat_module, "analog_tile_linear", fake_hardware_forward)
    layer = nn.Linear(3, 2, bias=True)
    wrapper = QATWrapper(
        layer,
        QATConfig(
            backend="aimc",
            aimc_datapath="generic_tile",
            adc_bits=6,
            adc_mode="fixed",
            adc_clip=4.0,
            alpha=0.0,
            ir_drop=0.0,
        ),
        "linear",
    )
    x = torch.randn(2, 3, requires_grad=True)

    output = wrapper(x)

    assert torch.equal(output, observed["hardware"])
    assert observed["grad_enabled"] is False
    output.sum().backward()
    assert x.grad is not None and torch.count_nonzero(x.grad) > 0
    assert layer.weight.grad is not None and torch.count_nonzero(layer.weight.grad) > 0


def test_generic_qat_detaches_hardware_graph_and_keeps_conv_ste(monkeypatch):
    observed = {}

    def fake_hardware_forward(x, weight, bias, cfg, **kwargs):
        observed["grad_enabled"] = torch.is_grad_enabled()
        observed["hardware"] = (
            F.conv2d(
                x,
                weight,
                bias,
                kwargs["stride"],
                kwargs["padding"],
                kwargs["dilation"],
                kwargs["groups"],
            ).detach()
            + 2.0
        )
        return observed["hardware"]

    monkeypatch.setattr(qat_module, "analog_tile_conv2d", fake_hardware_forward)
    layer = nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=True)
    wrapper = QATWrapper(
        layer,
        QATConfig(
            backend="aimc",
            aimc_datapath="generic_tile",
            adc_placement="physical_partial_sum",
            adc_bits=6,
            adc_mode="fixed",
            adc_clip=4.0,
            alpha=0.0,
            ir_drop=0.0,
        ),
        "conv",
    )
    inputs = torch.randn(2, 3, 5, 5, requires_grad=True)

    output = wrapper(inputs)

    assert torch.equal(output, observed["hardware"])
    assert observed["grad_enabled"] is False
    output.sum().backward()
    assert inputs.grad is not None and torch.count_nonzero(inputs.grad) > 0
    assert layer.weight.grad is not None and torch.count_nonzero(layer.weight.grad) > 0


def test_raoq_a_shift_linear_detaches_hardware_graph_and_keeps_corrected_ste(
    monkeypatch,
):
    calls = []

    def fake_hardware_forward(x, weight, bias, cfg, **kwargs):
        calls.append(torch.is_grad_enabled())
        base = F.linear(x, weight, bias)
        return base.detach() + 2.0 if not torch.is_grad_enabled() else base

    layer = nn.Linear(3, 2, bias=True)
    wrapper = QATWrapper(
        layer,
        QATConfig(
            backend="fake",
            linear_input_granularity="static",
            raoq_affine_activation=True,
            raoq_affine_learnable=True,
        ),
        "linear",
    )
    start_input_range_calibration(wrapper, std_alpha=0.01)
    wrapper(torch.tensor([[-1.0, 0.0, 3.0]]))
    finish_input_range_calibration(wrapper)
    wrapper.config = replace(
        wrapper.config,
        backend="aimc",
        aimc_datapath="generic_tile",
        adc_placement="physical_partial_sum",
        adc_bits=6,
        adc_mode="fixed",
        adc_range_model="mapped",
        raoq_a_shift=True,
    )
    monkeypatch.setattr(qat_module, "analog_tile_linear", fake_hardware_forward)
    inputs = torch.randn(2, 3)
    with torch.no_grad():
        expected = wrapper(inputs)
    calls.clear()
    inputs = inputs.detach().requires_grad_()

    output = wrapper(inputs)

    assert calls == [False]
    assert torch.equal(output, expected)
    output.sum().backward()
    assert inputs.grad is not None and torch.count_nonzero(inputs.grad) > 0
    assert layer.weight.grad is not None and torch.count_nonzero(layer.weight.grad) > 0


def test_raoq_a_shift_conv_detaches_hardware_graph_and_keeps_corrected_ste(
    monkeypatch,
):
    calls = []

    def fake_hardware_forward(x, weight, bias, cfg, **kwargs):
        calls.append(torch.is_grad_enabled())
        base = F.conv2d(
            x,
            weight,
            bias,
            kwargs["stride"],
            kwargs["padding"],
            kwargs["dilation"],
            kwargs["groups"],
        )
        return base.detach() + 2.0 if not torch.is_grad_enabled() else base

    layer = nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=True)
    wrapper = QATWrapper(
        layer,
        QATConfig(
            backend="fake",
            linear_input_granularity="static",
            raoq_affine_activation=True,
            raoq_affine_learnable=True,
        ),
        "conv",
    )
    start_input_range_calibration(wrapper, std_alpha=0.01)
    wrapper(torch.randn(1, 3, 5, 5))
    finish_input_range_calibration(wrapper)
    wrapper.config = replace(
        wrapper.config,
        backend="aimc",
        aimc_datapath="generic_tile",
        adc_placement="physical_partial_sum",
        adc_bits=6,
        adc_mode="fixed",
        adc_range_model="mapped",
        raoq_a_shift=True,
    )
    monkeypatch.setattr(qat_module, "analog_tile_conv2d", fake_hardware_forward)
    inputs = torch.randn(2, 3, 5, 5)
    with torch.no_grad():
        expected = wrapper(inputs)
    calls.clear()
    inputs = inputs.detach().requires_grad_()

    output = wrapper(inputs)

    assert calls == [False]
    assert torch.equal(output, expected)
    output.sum().backward()
    assert inputs.grad is not None and torch.count_nonzero(inputs.grad) > 0
    assert layer.weight.grad is not None and torch.count_nonzero(layer.weight.grad) > 0


def test_noisy_continuous_linear_uses_detached_hardware_and_adc_free_surrogate(
    monkeypatch,
):
    calls = []
    hardware_output = None

    def fake_hardware_forward(x, weight, bias, cfg, **kwargs):
        nonlocal hardware_output
        calls.append(
            (
                torch.is_grad_enabled(),
                cfg.adc_bits,
                cfg.alpha,
                cfg.ir_drop,
                cfg.adc_inl_std_lsb,
                cfg.noise_std,
            )
        )
        base = F.linear(x, weight, bias)
        if not torch.is_grad_enabled():
            hardware_output = base.detach() + 2.0
            return hardware_output
        return base

    monkeypatch.setattr(qat_module, "analog_tile_linear", fake_hardware_forward)
    layer = nn.Linear(3, 2, bias=True)
    wrapper = QATWrapper(
        layer,
        QATConfig(
            backend="aimc",
            aimc_datapath="generic_tile",
            adc_placement="physical_partial_sum",
            adc_bits=6,
            adc_mode="fixed",
            adc_clip=4.0,
            alpha=0.05,
            ir_drop=0.03,
            noise_std=0.02,
            adc_inl_std_lsb=0.5,
        ),
        "linear",
    )
    inputs = torch.randn(2, 3, requires_grad=True)

    output = wrapper(inputs)

    assert calls == [
        (False, 6, 0.05, 0.03, 0.5, 0.02),
        (True, None, 0.05, 0.03, 0.0, 0.0),
    ]
    assert torch.equal(output, hardware_output)
    output.sum().backward()
    assert inputs.grad is not None and torch.count_nonzero(inputs.grad) > 0
    assert layer.weight.grad is not None and torch.count_nonzero(layer.weight.grad) > 0


def test_noisy_continuous_conv_uses_detached_hardware_and_adc_free_surrogate(
    monkeypatch,
):
    calls = []
    hardware_output = None

    def fake_hardware_forward(x, weight, bias, cfg, **kwargs):
        nonlocal hardware_output
        calls.append((torch.is_grad_enabled(), cfg.adc_bits, cfg.alpha, cfg.ir_drop))
        base = F.conv2d(
            x,
            weight,
            bias,
            kwargs["stride"],
            kwargs["padding"],
            kwargs["dilation"],
            kwargs["groups"],
        )
        if not torch.is_grad_enabled():
            hardware_output = base.detach() + 2.0
            return hardware_output
        return base

    monkeypatch.setattr(qat_module, "analog_tile_conv2d", fake_hardware_forward)
    layer = nn.Conv2d(3, 4, kernel_size=3, padding=1, bias=True)
    wrapper = QATWrapper(
        layer,
        QATConfig(
            backend="aimc",
            aimc_datapath="generic_tile",
            adc_placement="physical_partial_sum",
            adc_bits=6,
            adc_mode="fixed",
            adc_clip=4.0,
            alpha=0.05,
            ir_drop=0.03,
            adc_inl_std_lsb=0.5,
            adc_read_noise_std_lsb=0.68,
        ),
        "conv",
    )
    inputs = torch.randn(2, 3, 5, 5, requires_grad=True)

    output = wrapper(inputs)

    assert calls == [
        (False, 6, 0.05, 0.03),
        (True, None, 0.05, 0.03),
    ]
    assert torch.equal(output, hardware_output)
    output.sum().backward()
    assert inputs.grad is not None and torch.count_nonzero(inputs.grad) > 0
    assert layer.weight.grad is not None and torch.count_nonzero(layer.weight.grad) > 0


def test_qat_wrapper_serializes_per_layer_adc_gain_shift():
    layer = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1.0)
    config = QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        input_bits=8,
        weight_bits=8,
        adc_bits=3,
        adc_mode="fixed",
        adc_step=1.0,
        tile_rows=2,
        fast_ops=False,
    )
    wrapper = QATWrapper(layer, config, "fc").eval()
    wrapper.set_adc_gain_shift(1)
    expected = wrapper(torch.tensor([[0.6, 0.6]]))

    replay = QATWrapper(nn.Linear(2, 1, bias=False), config, "fc").eval()
    replay.load_state_dict(wrapper.state_dict())

    assert replay.get_adc_gain_shift() == 1
    assert torch.equal(replay(torch.tensor([[0.6, 0.6]])), expected)


def test_analog_tile_conv2d_adc_precedes_digital_tile_sum():
    x = torch.tensor([[[[0.8]], [[0.8]]]])
    weight = torch.ones(1, 2, 1, 1)
    bias = torch.tensor([0.25])
    cfg = CIMConfig(
        tile_rows=1,
        input_bits=8,
        weight_bits=8,
        adc_bits=2,
        adc_mode="fixed",
        adc_step=1.0,
    )

    actual = analog_tile_conv2d(x, weight, bias, cfg)

    assert torch.allclose(actual, torch.tensor([[[[2.25]]]]))


def test_analog_tile_conv2d_matches_grouped_conv_when_ideal():
    torch.manual_seed(4)
    x = torch.randn(2, 4, 7, 8)
    weight = torch.randn(6, 2, 3, 2)
    bias = torch.randn(6)
    cfg = CIMConfig(tile_rows=5, alpha=0.0, noise_std=0.0, adc_bits=None)
    kwargs = {
        "stride": (2, 1),
        "padding": (2, 1),
        "dilation": (2, 1),
        "groups": 2,
    }

    actual = analog_tile_conv2d(x, weight, bias, cfg, **kwargs)
    expected = F.conv2d(x, weight, bias, **kwargs)

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_analog_tile_linear_can_model_aimc_code_bit_faults():
    x = torch.tensor([[0.25, -0.5, 0.75]])
    weight = torch.tensor([[1.0, -0.5, 0.25]])
    ideal_cfg = CIMConfig(tile_rows=3, alpha=0.0, bit_flip_prob=0.0, seed=11)
    fault_cfg = CIMConfig(
        tile_rows=3, alpha=0.0, input_bits=4, weight_bits=4, bit_flip_prob=1.0, seed=11
    )

    ideal = analog_tile_linear(x, weight, None, ideal_cfg)
    faulted_1 = analog_tile_linear(x, weight, None, fault_cfg)
    faulted_2 = analog_tile_linear(x, weight, None, fault_cfg)

    assert torch.equal(faulted_1, faulted_2)
    assert not torch.allclose(faulted_1, ideal)


def test_weight_programming_noise_is_mapping_static_and_seeded():
    layer = nn.Linear(6, 3, bias=False)
    config = QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        tile_rows=3,
        weight_programming_noise_std=0.1,
        weight_programming_noise_granularity="row_tile",
        seed=17,
    )
    wrapper = QATWrapper(layer, config, "linear")
    x = torch.randn(2, 6)

    first = wrapper(x)
    second = wrapper(x)
    wrapper.config = replace(config, seed=19)
    different_state = wrapper(x)

    assert torch.equal(first, second)
    assert not torch.equal(first, different_state)


def test_channel_weight_clipping_is_materialized_when_lora_is_merged():
    layer = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        layer.weight.copy_(
            torch.tensor([[10.0, 0.0, 0.0, 0.0], [1.0, -1.0, 1.0, -1.0]])
        )
    config = QATConfig(backend="fake", weight_clip_sigma=1.0)
    model = wrap_qat_model(nn.Sequential(layer), config)
    original = layer.weight.detach().clone()
    threshold = original.float().std(dim=1, keepdim=True) * config.weight_clip_sigma
    expected = original.clamp(-threshold, threshold)
    assert wrap_qat_lora_adapters(model, rank=2, alpha=2.0) == 1

    assert merge_qat_lora_adapters(model) == 1

    assert torch.equal(model[0].module.weight, expected)


def test_jia_bpbs_rejects_nvm_weight_programming_noise_semantics():
    wrapper = QATWrapper(
        nn.Linear(4, 2),
        QATConfig(
            backend="aimc",
            aimc_datapath="jia_bpbs",
            weight_programming_noise_std=0.02,
        ),
        "linear",
    )

    with pytest.raises(ValueError, match="programming noise"):
        wrapper(torch.ones(1, 4))


def test_analog_tile_linear_compensation_recovers_deterministic_cubic_path():
    x = torch.randn(3, 7)
    weight = torch.randn(5, 7)
    bias = torch.randn(5)
    distorted_cfg = CIMConfig(tile_rows=3, alpha=0.35, noise_std=0.0, adc_bits=None)
    compensated_cfg = CIMConfig(
        tile_rows=3, alpha=0.35, noise_std=0.0, adc_bits=None, compensate=True
    )

    ideal = F.linear(x, weight, bias)
    distorted = analog_tile_linear(x, weight, bias, distorted_cfg)
    compensated = analog_tile_linear(x, weight, bias, compensated_cfg)

    distorted_mse = torch.mean((distorted - ideal).pow(2))
    compensated_mse = torch.mean((compensated - ideal).pow(2))
    assert compensated_mse < distorted_mse * 1e-4


def test_analog_tile_linear_supports_channel_granularity_for_hidden_states():
    x = torch.tensor([[1.0, 0.1], [0.5, -0.2]])
    weight = torch.eye(2)
    cfg = CIMConfig(tile_rows=2, alpha=0.35, granularity="channel", channel_axis=-1)

    y = analog_tile_linear(x, weight, None, cfg)

    expected = cubic_nonlinearity(x, alpha=0.35, granularity="channel", channel_axis=-1)
    tensor_scaled = analog_tile_linear(
        x,
        weight,
        None,
        CIMConfig(tile_rows=2, alpha=0.35, granularity="tensor", channel_axis=-1),
    )
    assert torch.allclose(y, expected)
    assert not torch.allclose(y, tensor_scaled)


def test_digital_bitserial_linear_matches_dequantized_codes_without_faults():
    x = torch.tensor([[0.0, 0.5, -0.75]])
    weight = torch.tensor([[1.0, -0.5, 0.25]])
    cfg = CIMConfig(input_bits=4, weight_bits=4, bit_flip_prob=0.0, seed=7)

    y = digital_bitserial_linear(x, weight, None, cfg)
    qx, sx = quantize_symmetric(x, bits=4)
    qw, sw = quantize_symmetric(weight, bits=4, per_channel_axis=0)
    expected = F.linear(qx.float() * sx, qw.float() * sw)

    assert torch.allclose(y, expected, atol=1e-6)


def test_digital_bitserial_linear_supports_per_row_activation_scale():
    x = torch.tensor([[[0.1, -0.1, 0.05], [100.0, 1.0, -2.0]]])
    weight = torch.tensor([[1.0, -0.5, 0.25]])
    cfg = CIMConfig(
        input_bits=8,
        weight_bits=8,
        linear_input_granularity="row",
    )

    actual = digital_bitserial_linear(x, weight, None, cfg)
    qx, sx = quantize_symmetric(x, bits=8, per_row=True)
    qw, sw = quantize_symmetric(weight, bits=8, per_channel_axis=0)
    expected = F.linear(qx.float() * sx, qw.float() * sw)

    assert torch.allclose(actual, expected, atol=1e-6)


def test_dimc_qat_training_injects_same_fault_semantics_with_ste_gradient():
    torch.manual_seed(91)
    layer = nn.Linear(4, 3, bias=False)
    config = QATConfig(
        backend="dimc",
        input_bits=4,
        weight_bits=4,
        bit_flip_prob=1.0,
        seed=97,
        fast_ops=False,
    )
    train_wrapper = QATWrapper(layer, config, "fc").train()
    eval_wrapper = QATWrapper(layer, config, "fc").eval()
    x_train = torch.randn(2, 4, requires_grad=True)
    x_eval = x_train.detach().clone()

    train_output = train_wrapper(x_train)
    eval_output = eval_wrapper(x_eval)
    train_output.sum().backward()

    assert torch.equal(train_output.detach(), eval_output)
    assert x_train.grad is not None and torch.isfinite(x_train.grad).all()
    assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()


def test_dimc_qat_conv_injects_code_faults_during_training():
    torch.manual_seed(101)
    conv = nn.Conv2d(2, 3, kernel_size=3, padding=1, bias=False)
    clean = QATWrapper(
        conv,
        QATConfig(backend="dimc", input_bits=4, weight_bits=4, fast_ops=False),
        "conv",
    ).train()
    faulted = QATWrapper(
        conv,
        QATConfig(
            backend="dimc",
            input_bits=4,
            weight_bits=4,
            bit_flip_prob=1.0,
            seed=103,
            fast_ops=False,
        ),
        "conv",
    ).train()
    x = torch.randn(2, 2, 5, 5, requires_grad=True)

    clean_output = clean(x)
    faulted_output = faulted(x)
    faulted_output.sum().backward()

    assert not torch.allclose(faulted_output, clean_output)
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_qat_wrapper_replaces_linear_and_conv2d():
    model = nn.Sequential(nn.Conv2d(1, 2, 1), nn.Flatten(), nn.Linear(8, 2))

    wrapped = wrap_qat_model(
        model, QATConfig(input_bits=4, weight_bits=4, backend="aimc")
    )

    wrappers = [m for m in wrapped.modules() if isinstance(m, QATWrapper)]
    assert len(wrappers) == 2


def test_unwrap_qat_model_restores_full_precision_modules_and_weights():
    model = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2))
    wrap_qat_model(model, QATConfig(backend="fake"))
    first_weight = model[0].module.weight.detach().clone()

    result = qat_module.unwrap_qat_model(model)

    assert result is model
    assert isinstance(model[0], nn.Linear)
    assert isinstance(model[2], nn.Linear)
    assert not any(isinstance(module, QATWrapper) for module in model.modules())
    assert torch.equal(model[0].weight, first_weight)


def test_qat_wrapper_default_targets_exclude_conv_transpose():
    model = nn.Sequential(nn.ConvTranspose2d(2, 2, 3), nn.Conv2d(2, 2, 1))

    wrap_qat_model(model, QATConfig(input_bits=4, weight_bits=4, backend="aimc"))

    assert isinstance(model[0], nn.ConvTranspose2d)
    assert isinstance(model[1], QATWrapper)


def test_conv_transpose_adc_fails_closed_until_tile_mapping_exists():
    wrapper = QATWrapper(
        nn.ConvTranspose2d(2, 2, 3),
        QATConfig(backend="aimc", adc_bits=6, adc_mode="fixed", adc_clip=4.0),
        "decoder",
    )

    with pytest.raises(NotImplementedError, match="tile-faithful ConvTranspose2d"):
        wrapper(torch.randn(1, 2, 4, 4))


def test_qat_wrapper_can_exclude_name_patterns_for_sensitive_layers():
    class ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv2d(1, 2, 1)
            self.body = nn.Linear(8, 4)
            self.head = nn.Linear(4, 2)

    model = ToyModel()

    wrap_qat_model(
        model,
        QATConfig(input_bits=4, weight_bits=4, backend="aimc"),
        exclude_name_patterns=("stem", "head"),
    )

    assert not isinstance(model.stem, QATWrapper)
    assert isinstance(model.body, QATWrapper)
    assert not isinstance(model.head, QATWrapper)


def test_qat_wrapper_can_limit_wrapping_to_include_patterns():
    class ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Linear(4, 4)
            self.second = nn.Linear(4, 4)

    model = ToyModel()

    wrap_qat_model(
        model,
        QATConfig(input_bits=4, weight_bits=4, backend="aimc"),
        include_name_patterns=("second",),
    )

    assert isinstance(model.first, nn.Linear)
    assert isinstance(model.second, QATWrapper)


def test_qat_compensated_aimc_linear_matches_fake_quant_baseline():
    x = torch.randn(4, 7)
    linear = nn.Linear(7, 5)
    fake = QATWrapper(
        linear,
        QATConfig(input_bits=8, weight_bits=8, backend="fake", fast_ops=False),
        "linear",
    )
    compensated = QATWrapper(
        linear,
        QATConfig(
            input_bits=8,
            weight_bits=8,
            backend="aimc",
            alpha=0.35,
            compensate=True,
            tile_rows=3,
            fast_ops=False,
        ),
        "linear",
    )

    assert torch.allclose(compensated(x), fake(x), atol=1e-5, rtol=1e-5)


def test_qat_compensated_aimc_conv_matches_fake_quant_baseline():
    x = torch.randn(2, 3, 8, 8)
    conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
    fake = QATWrapper(
        conv,
        QATConfig(input_bits=8, weight_bits=8, backend="fake", fast_ops=False),
        "conv",
    )
    compensated = QATWrapper(
        conv,
        QATConfig(
            input_bits=8,
            weight_bits=8,
            backend="aimc",
            alpha=0.35,
            compensate=True,
            fast_ops=False,
        ),
        "conv",
    )

    assert torch.allclose(compensated(x), fake(x), atol=1e-5, rtol=1e-5)


def test_qat_compensated_aimc_conv_fast_path_matches_fake_quant_baseline():
    x = torch.randn(2, 3, 8, 8)
    conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
    fake = QATWrapper(
        conv, QATConfig(input_bits=8, weight_bits=8, backend="fake"), "conv"
    )
    compensated = QATWrapper(
        conv,
        QATConfig(
            input_bits=8, weight_bits=8, backend="aimc", alpha=0.35, compensate=True
        ),
        "conv",
    )

    assert torch.allclose(compensated(x), fake(x), atol=1e-5, rtol=1e-5)


def test_qat_aimc_conv_code_faults_change_output():
    x = torch.randn(2, 3, 8, 8)
    conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
    clean = QATWrapper(
        conv,
        QATConfig(input_bits=4, weight_bits=4, backend="aimc", alpha=0.1, seed=7),
        "conv",
    )
    faulted = QATWrapper(
        conv,
        QATConfig(
            input_bits=4,
            weight_bits=4,
            backend="aimc",
            alpha=0.1,
            bit_flip_prob=1.0,
            seed=7,
        ),
        "conv",
    )

    y_clean = clean(x)
    y_faulted = faulted(x)

    assert y_faulted.shape == y_clean.shape
    assert not torch.allclose(y_faulted, y_clean)
