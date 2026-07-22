import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_generic_qat

from imc_challenge.cim_simulator import CIMConfig


def test_generic_detached_ste_matches_full_adc_graph_forward_and_gradients():
    torch.manual_seed(17)
    x = torch.randn(2, 3, requires_grad=True)
    weight = torch.randn(4, 3, requires_grad=True)
    config = CIMConfig(
        tile_rows=2,
        adc_bits=3,
        adc_mode="fixed",
        adc_step=0.5,
        alpha=0.0,
        ir_drop=0.0,
    )

    full = benchmark_generic_qat.full_graph_forward(x, weight, config)
    full_grads = torch.autograd.grad(full.square().mean(), (x, weight))
    detached = benchmark_generic_qat.detached_ste_forward(x, weight, config)
    detached_grads = torch.autograd.grad(detached.square().mean(), (x, weight))

    assert torch.equal(detached, full)
    assert torch.allclose(detached_grads[0], full_grads[0], atol=1e-6, rtol=1e-6)
    assert torch.allclose(detached_grads[1], full_grads[1], atol=1e-6, rtol=1e-6)
