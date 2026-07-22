import torch
import pytest
from torch import nn

from imc_challenge.adc_transfer import ADCTransferState
from imc_challenge.bpbs import (
    bpbs_adc_quantize_counts,
    bpbs_integer_matmul_reference,
    bpbs_integer_matmul_vectorized,
)
from imc_challenge.qat import QATConfig, QATWrapper
from imc_challenge.random_state import LayerRandomStream


def test_adc_transfer_static_terms_repeat_and_dynamic_noise_advances():
    ideal_codes = torch.linspace(0.0, 15.0, 128).reshape(128, 1)

    def sequence():
        stream = LayerRandomStream(41, "blocks.0.attn.q_proj")
        state = ADCTransferState.sample(
            random_stream=stream,
            lane_shape=(1,),
            adc_bits=4,
            device=torch.device("cpu"),
            dtype=torch.float32,
            tag="adc",
            gain_mismatch_std=0.05,
            offset_mismatch_std_lsb=0.25,
            inl_std_lsb=0.5,
        )
        first = state.apply(
            ideal_codes,
            qmin=0,
            qmax=15,
            lane_axes=(-1,),
            random_stream=stream,
            dynamic_tag="read",
            read_noise_std_lsb=0.5,
        )
        second = state.apply(
            ideal_codes,
            qmin=0,
            qmax=15,
            lane_axes=(-1,),
            random_stream=stream,
            dynamic_tag="read",
            read_noise_std_lsb=0.5,
        )
        return state, first, second

    state_a, first_a, second_a = sequence()
    state_b, first_b, second_b = sequence()

    assert torch.equal(state_a.gain_error, state_b.gain_error)
    assert torch.equal(state_a.offset_lsb, state_b.offset_lsb)
    assert torch.equal(state_a.inl_coefficients_lsb, state_b.inl_coefficients_lsb)
    assert not torch.equal(first_a, second_a)
    assert torch.equal(first_a, first_b)
    assert torch.equal(second_a, second_b)


def test_residual_inl_is_endpoint_corrected_and_nonzero_inside_range():
    stream = LayerRandomStream(43, "fc")
    state = ADCTransferState.sample(
        random_stream=stream,
        lane_shape=(1,),
        adc_bits=4,
        device=torch.device("cpu"),
        dtype=torch.float32,
        tag="adc",
        inl_std_lsb=1.0,
    )
    ideal_codes = torch.arange(16, dtype=torch.float32).reshape(16, 1)

    transformed = state.apply(
        ideal_codes,
        qmin=0,
        qmax=15,
        lane_axes=(-1,),
    )
    error = transformed - ideal_codes

    assert torch.equal(error[0], torch.zeros_like(error[0]))
    assert torch.equal(error[-1], torch.zeros_like(error[-1]))
    assert torch.count_nonzero(error[1:-1]) > 0


def test_bpbs_adc_applies_code_transfer_before_rounding():
    counts = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    stream = LayerRandomStream(47, "fc")
    state = ADCTransferState.sample(
        random_stream=stream,
        lane_shape=(1,),
        adc_bits=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
        tag="adc",
        offset_mismatch_std_lsb=2.0,
    )

    clean = bpbs_adc_quantize_counts(counts, bits=2, full_scale_rows=3, ste=False)
    nonideal = bpbs_adc_quantize_counts(
        counts,
        bits=2,
        full_scale_rows=3,
        transfer_state=state,
        transfer_lane_axes=(-1,),
        ste=False,
    )

    assert not torch.equal(nonideal.codes, clean.codes)


def test_generic_tile_uses_static_adc_transfer_state():
    layer = nn.Linear(8, 4, bias=False)
    config = QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        adc_bits=3,
        adc_mode="fixed",
        adc_step=0.25,
        tile_rows=4,
        adc_offset_mismatch_std_lsb=1.0,
        seed=53,
        fast_ops=False,
    )
    x = torch.randn(16, 8)

    def sequence(layer_name: str):
        wrapper = QATWrapper(layer, config, layer_name).eval()
        return wrapper(x), wrapper(x)

    first = sequence("fc")
    replay = sequence("fc")
    different_layer = sequence("other_fc")

    assert torch.equal(first[0], first[1])
    assert torch.equal(first[0], replay[0])
    assert not torch.equal(first[0], different_layer[0])


def test_jia_bpbs_uses_static_adc_transfer_and_dynamic_read_noise():
    layer = nn.Linear(8, 4, bias=False)
    config = QATConfig(
        backend="aimc",
        aimc_datapath="jia_bpbs",
        input_bits=4,
        weight_bits=4,
        adc_bits=3,
        tile_rows=4,
        bpbs_full_scale_rows=4,
        adc_gain_mismatch_std=0.05,
        adc_offset_mismatch_std_lsb=0.25,
        adc_inl_std_lsb=0.5,
        adc_read_noise_std_lsb=0.5,
        seed=59,
        fast_ops=False,
    )
    x = torch.randn(16, 8)

    def sequence():
        wrapper = QATWrapper(layer, config, "fc").eval()
        return wrapper(x), wrapper(x)

    first = sequence()
    replay = sequence()

    assert not torch.equal(first[0], first[1])
    assert torch.equal(first[0], replay[0])
    assert torch.equal(first[1], replay[1])


def test_bpbs_reference_and_vectorized_paths_share_static_adc_state():
    torch.manual_seed(61)
    qx = torch.randint(-8, 8, (3, 7), dtype=torch.int32)
    qw = torch.randint(-8, 8, (5, 7), dtype=torch.int32)
    kwargs = {
        "input_bits": 4,
        "weight_bits": 4,
        "adc_bits": 3,
        "tile_rows": 4,
        "full_scale_rows": 4,
        "adc_gain_mismatch_std": 0.05,
        "adc_offset_mismatch_std_lsb": 0.25,
        "adc_inl_std_lsb": 0.5,
    }

    reference = bpbs_integer_matmul_reference(
        qx,
        qw,
        random_stream=LayerRandomStream(67, "fc"),
        **kwargs,
    )
    vectorized = bpbs_integer_matmul_vectorized(
        qx,
        qw,
        random_stream=LayerRandomStream(67, "fc"),
        **kwargs,
    )

    assert torch.equal(vectorized, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_bpbs_static_adc_transfer_reference_vectorized_cuda_parity():
    torch.manual_seed(73)
    qx = torch.randint(-8, 8, (4, 11), dtype=torch.int32, device="cuda")
    qw = torch.randint(-8, 8, (7, 11), dtype=torch.int32, device="cuda")
    kwargs = {
        "input_bits": 4,
        "weight_bits": 4,
        "adc_bits": 3,
        "tile_rows": 6,
        "full_scale_rows": 6,
        "adc_gain_mismatch_std": 0.05,
        "adc_offset_mismatch_std_lsb": 0.25,
        "adc_inl_std_lsb": 0.5,
    }

    reference = bpbs_integer_matmul_reference(
        qx,
        qw,
        random_stream=LayerRandomStream(79, "fc"),
        **kwargs,
    )
    vectorized = bpbs_integer_matmul_vectorized(
        qx,
        qw,
        random_stream=LayerRandomStream(79, "fc"),
        **kwargs,
    )

    assert torch.equal(vectorized, reference)
