import copy

import torch

from imc_challenge.qat import (
    QATConfig,
    QATLoRALinear,
    QATWrapper,
    merge_qat_lora_adapters,
    wrap_qat_lora_adapters,
    wrap_qat_model,
)


def test_qat_lora_forward_matches_explicit_merged_weight():
    torch.manual_seed(3)
    config = QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        generic_implementation="vectorized",
        input_bits=8,
        weight_bits=8,
        adc_bits=5,
        adc_mode="fixed",
        adc_clip=2.0,
        tile_rows=3,
        fast_ops=False,
    )
    linear = torch.nn.Linear(5, 4)
    qat = QATWrapper(copy.deepcopy(linear), config, "fc")
    adapter = QATLoRALinear(qat, rank=2, alpha=4.0)
    with torch.no_grad():
        adapter.lora_b.normal_(std=0.02)
    x = torch.randn(2, 3, 5)

    actual = adapter(x)
    merged = copy.deepcopy(linear)
    with torch.no_grad():
        merged.weight.add_(adapter.delta_weight())
    expected = QATWrapper(merged, config, "fc")(x)

    assert torch.allclose(actual, expected, atol=0.0, rtol=0.0)


def test_qat_lora_backpropagates_through_hardware_weight_path():
    config = QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        input_bits=4,
        weight_bits=4,
        adc_bits=3,
        adc_mode="fixed",
        adc_step=0.25,
        tile_rows=2,
        fast_ops=False,
    )
    qat = QATWrapper(torch.nn.Linear(4, 3), config, "fc")
    for parameter in qat.parameters():
        parameter.requires_grad = False
    adapter = QATLoRALinear(qat, rank=2, alpha=2.0)

    adapter(torch.randn(5, 4)).square().mean().backward()

    assert adapter.lora_b.grad is not None
    assert torch.isfinite(adapter.lora_b.grad).all()
    assert adapter.qat_layer.module.weight.grad is None


def test_merge_qat_lora_removes_adapters_and_preserves_hardware_output():
    class ToyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(4, 4)
            self.fc2 = torch.nn.Linear(4, 2)

        def forward(self, x):
            return self.fc2(torch.relu(self.fc1(x)))

    config = QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        input_bits=8,
        weight_bits=8,
        adc_bits=5,
        adc_mode="fixed",
        adc_clip=2.0,
        tile_rows=2,
        fast_ops=False,
    )
    model = wrap_qat_model(ToyModel(), config)
    wrapped = wrap_qat_lora_adapters(model, rank=2, alpha=4.0)
    assert wrapped == 2
    for module in model.modules():
        if isinstance(module, QATLoRALinear):
            with torch.no_grad():
                module.lora_b.normal_(std=0.01)
    x = torch.randn(3, 4)
    before = model(x)

    merged = merge_qat_lora_adapters(model)
    after = model(x)

    assert merged == 2
    assert not any(isinstance(module, QATLoRALinear) for module in model.modules())
    assert sum(isinstance(module, QATWrapper) for module in model.modules()) == 2
    assert torch.allclose(before, after, atol=0.0, rtol=0.0)
