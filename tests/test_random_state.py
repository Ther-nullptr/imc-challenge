import torch
from torch import nn

from imc_challenge.backends import AIMCBackend, AIMCConfig
from imc_challenge.qat import QATConfig, QATWrapper
from imc_challenge.random_state import LayerRandomStream


def test_layer_stream_reuses_static_state_but_advances_dynamic_state():
    stream = LayerRandomStream(base_seed=7, layer_name="block.0.fc1")

    static_a = stream.randn_static(
        (32,), device=torch.device("cpu"), dtype=torch.float32, tag="gain"
    )
    static_b = stream.randn_static(
        (32,), device=torch.device("cpu"), dtype=torch.float32, tag="gain"
    )
    dynamic_a = stream.randn_dynamic(
        (32,), device=torch.device("cpu"), dtype=torch.float32, tag="read"
    )
    dynamic_b = stream.randn_dynamic(
        (32,), device=torch.device("cpu"), dtype=torch.float32, tag="read"
    )

    assert torch.equal(static_a, static_b)
    assert static_a.data_ptr() == static_b.data_ptr()
    assert not torch.equal(dynamic_a, dynamic_b)


def test_layer_name_is_part_of_each_random_stream():
    first = LayerRandomStream(base_seed=11, layer_name="block.0.fc1")
    second = LayerRandomStream(base_seed=11, layer_name="block.1.fc1")

    first_static = first.randn_static(
        (64,), device=torch.device("cpu"), dtype=torch.float32, tag="gain"
    )
    second_static = second.randn_static(
        (64,), device=torch.device("cpu"), dtype=torch.float32, tag="gain"
    )
    first_dynamic = first.randn_dynamic(
        (64,), device=torch.device("cpu"), dtype=torch.float32, tag="read"
    )
    second_dynamic = second.randn_dynamic(
        (64,), device=torch.device("cpu"), dtype=torch.float32, tag="read"
    )

    assert not torch.equal(first_static, second_static)
    assert not torch.equal(first_dynamic, second_dynamic)


def test_recreated_layer_stream_replays_static_and_dynamic_sequences():
    def draw_sequence():
        stream = LayerRandomStream(base_seed=19, layer_name="decoder.proj")
        static = stream.rand_static(
            (17,), device=torch.device("cpu"), dtype=torch.float32, tag="mismatch"
        )
        dynamic = [
            stream.randn_dynamic(
                (17,), device=torch.device("cpu"), dtype=torch.float32, tag="read"
            )
            for _ in range(3)
        ]
        return static, dynamic

    static_a, dynamic_a = draw_sequence()
    static_b, dynamic_b = draw_sequence()

    assert torch.equal(static_a, static_b)
    assert all(torch.equal(a, b) for a, b in zip(dynamic_a, dynamic_b, strict=True))


def test_legacy_aimc_backend_keeps_mismatch_static_and_read_noise_dynamic():
    x = torch.linspace(-1.0, 1.0, 257)
    static_backend = AIMCBackend(AIMCConfig(gain_std=0.2, seed=23))

    static_a = static_backend.apply_input(x, layer_name="encoder.fc")
    static_b = static_backend.apply_input(x, layer_name="encoder.fc")

    assert torch.equal(static_a, static_b)

    def noisy_sequence():
        backend = AIMCBackend(AIMCConfig(noise_std=0.2, seed=23))
        return (
            backend.apply_input(x, layer_name="encoder.fc"),
            backend.apply_input(x, layer_name="encoder.fc"),
        )

    noisy_a = noisy_sequence()
    noisy_b = noisy_sequence()

    assert not torch.equal(noisy_a[0], noisy_a[1])
    assert torch.equal(noisy_a[0], noisy_b[0])
    assert torch.equal(noisy_a[1], noisy_b[1])


def test_bpbs_wrapper_advances_read_noise_and_replays_after_recreation():
    torch.manual_seed(29)
    layer = nn.Linear(16, 8, bias=False)
    state_dict = layer.state_dict()
    config = QATConfig(
        backend="aimc",
        aimc_datapath="jia_bpbs",
        input_bits=4,
        weight_bits=4,
        adc_bits=3,
        tile_rows=8,
        bpbs_full_scale_rows=8,
        adc_read_noise_std_lsb=1.0,
        seed=31,
        fast_ops=False,
    )
    x = torch.randn(16, 16)

    def run_sequence():
        recreated = nn.Linear(16, 8, bias=False)
        recreated.load_state_dict(state_dict)
        wrapper = QATWrapper(recreated, config, "blocks.0.mlp.fc1").eval()
        return wrapper(x), wrapper(x)

    first = run_sequence()
    replay = run_sequence()

    assert not torch.equal(first[0], first[1])
    assert torch.equal(first[0], replay[0])
    assert torch.equal(first[1], replay[1])


def test_zero_noise_qat_path_is_bitwise_deterministic():
    layer = nn.Linear(7, 5)
    wrapper = QATWrapper(
        layer,
        QATConfig(
            backend="aimc",
            aimc_datapath="jia_bpbs",
            input_bits=4,
            weight_bits=4,
            adc_bits=3,
            tile_rows=4,
            bpbs_full_scale_rows=4,
            adc_read_noise_std_lsb=0.0,
            seed=37,
            fast_ops=False,
        ),
        "head",
    ).eval()
    x = torch.randn(3, 7)

    first = wrapper(x)
    second = wrapper(x)

    assert torch.equal(first, second)


def test_qat_wrapper_random_state_can_be_replayed_after_shape_profiling():
    wrapper = QATWrapper(
        nn.Linear(8, 4, bias=False),
        QATConfig(
            backend="aimc",
            aimc_datapath="jia_bpbs",
            input_bits=4,
            weight_bits=4,
            adc_bits=3,
            tile_rows=4,
            bpbs_full_scale_rows=4,
            adc_read_noise_std_lsb=0.68,
            seed=83,
            fast_ops=False,
        ),
        "fc",
    ).eval()
    x = torch.randn(4, 8)

    first = wrapper(x)
    wrapper(x)
    wrapper.reset_hardware_random_state()
    replay = wrapper(x)

    assert torch.equal(first, replay)


def test_qat_wrapper_preserves_dynamic_progress_for_multiple_hardware_seeds():
    layer = nn.Linear(8, 4, bias=False)
    base = QATConfig(
        backend="aimc",
        aimc_datapath="jia_bpbs",
        input_bits=4,
        weight_bits=4,
        adc_bits=3,
        tile_rows=4,
        bpbs_full_scale_rows=4,
        adc_read_noise_std_lsb=0.68,
        seed=89,
        fast_ops=False,
    )
    x = torch.randn(4, 8)

    def sequence():
        wrapper = QATWrapper(layer, base, "fc").eval()
        seed_a_first = wrapper(x)
        wrapper.config = QATConfig(**{**base.__dict__, "seed": 97})
        wrapper(x)
        wrapper.config = base
        seed_a_second = wrapper(x)
        return seed_a_first, seed_a_second

    first = sequence()
    replay = sequence()

    assert not torch.equal(first[0], first[1])
    assert torch.equal(first[0], replay[0])
    assert torch.equal(first[1], replay[1])
