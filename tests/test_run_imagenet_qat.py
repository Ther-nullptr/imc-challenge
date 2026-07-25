# ruff: noqa: E402
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_imagenet_qat


def test_compute_qat_loss_matches_cross_entropy_without_teacher():
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    labels = torch.tensor([0, 1])

    loss = run_imagenet_qat.compute_qat_loss(logits, labels)

    assert torch.allclose(loss, F.cross_entropy(logits, labels))


def test_compute_qat_loss_adds_temperature_scaled_teacher_kl():
    student = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    teacher = torch.tensor([[1.5, -0.5], [-0.5, 1.5]])
    labels = torch.tensor([0, 1])
    temperature = 2.0
    distill_weight = 0.25

    loss = run_imagenet_qat.compute_qat_loss(
        student,
        labels,
        teacher_logits=teacher,
        distill_weight=distill_weight,
        temperature=temperature,
    )
    expected_kl = F.kl_div(
        F.log_softmax(student / temperature, dim=-1),
        F.softmax(teacher / temperature, dim=-1),
        reduction="batchmean",
    ) * (temperature**2)
    expected = F.cross_entropy(student, labels) + distill_weight * expected_kl

    assert torch.allclose(loss, expected)


def test_parse_int_list_for_adc_bitaug():
    assert run_imagenet_qat.parse_int_list("5, 7,8") == (5, 7, 8)


def test_parse_float_list_for_adc_clipaug():
    assert run_imagenet_qat.parse_float_list("0.9, 1.0,1.1") == (0.9, 1.0, 1.1)


def test_parse_float_list_rejects_nonpositive_values():
    try:
        run_imagenet_qat.parse_float_list("1.0,0.0")
    except ValueError as exc:
        assert "positive" in str(exc)
    else:
        raise AssertionError("clip augmentation factors must be positive")


def test_make_qat_config_exposes_cubic_granularity():
    parser = run_imagenet_qat.build_argparser()
    args = parser.parse_args(["--cubic-granularity", "channel", "--channel-axis", "-1"])

    cfg = run_imagenet_qat.make_qat_config(args, alpha=0.2)

    assert cfg.cubic_granularity == "channel"
    assert cfg.channel_axis == -1


def test_make_qat_config_exposes_raoq_activation_shift_baseline():
    parser = run_imagenet_qat.build_argparser()
    args = parser.parse_args(
        ["--raoq-a-shift", "--raoq-a-shift-layer-patterns", r"mlp\.fc2$"]
    )

    cfg = run_imagenet_qat.make_qat_config(args, alpha=0.0)

    assert cfg.raoq_a_shift is True
    assert cfg.raoq_a_shift_patterns == (r"mlp\.fc2$",)


def test_make_qat_config_exposes_raoq_clean_affine_quantizer():
    parser = run_imagenet_qat.build_argparser()
    args = parser.parse_args(
        [
            "--backend",
            "fake",
            "--raoq-affine-activation",
            "--raoq-learnable-affine",
            "--raoq-affine-init",
            "mse_grid",
            "--raoq-a-shift-layer-patterns",
            r"mlp\.fc2$",
        ]
    )

    cfg = run_imagenet_qat.make_qat_config(args, alpha=0.0)

    assert cfg.raoq_affine_activation is True
    assert cfg.raoq_affine_learnable is True
    assert cfg.raoq_affine_init == "mse_grid"
    assert cfg.raoq_a_shift is False
    assert cfg.raoq_a_shift_patterns == (r"mlp\.fc2$",)


def test_make_qat_config_exposes_weight_quantization_granularity():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--weight-quantization-granularity",
            "tensor",
            "--weight-quantizer",
            "lsq_plus",
            "--digital-boundary-layers",
        ]
    )

    cfg = run_imagenet_qat.make_qat_config(args, alpha=0.0)

    assert cfg.weight_quantization_granularity == "tensor"
    assert cfg.weight_quantizer == "lsq_plus"
    assert args.digital_boundary_layers is True


def test_raoq_clean_protocol_requires_affine_quantization_without_shift():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--raoq-protocol-stage",
            "clean",
            "--mode",
            "qat_finetune",
            "--backend",
            "fake",
            "--linear-input-granularity",
            "static",
            "--weight-quantization-granularity",
            "tensor",
            "--weight-quantizer",
            "lsq_plus",
            "--digital-boundary-layers",
            "--raoq-affine-activation",
            "--raoq-learnable-affine",
            "--raoq-affine-init",
            "mse_grid",
        ]
    )

    run_imagenet_qat.validate_raoq_protocol(args)


def test_raoq_coverage_matched_protocol_requires_all_eligible_mapping():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--raoq-protocol-stage",
            "clean",
            "--raoq-protocol-variant",
            "coverage_matched",
            "--mode",
            "qat_finetune",
            "--backend",
            "fake",
            "--linear-input-granularity",
            "static",
            "--weight-quantization-granularity",
            "tensor",
            "--weight-quantizer",
            "lsq_plus",
            "--raoq-affine-activation",
            "--raoq-learnable-affine",
            "--raoq-affine-init",
            "mse_grid",
        ]
    )

    run_imagenet_qat.validate_raoq_protocol(args)


def test_raoq_coverage_matched_protocol_rejects_digital_boundary_exceptions():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--raoq-protocol-stage",
            "clean",
            "--raoq-protocol-variant",
            "coverage_matched",
            "--mode",
            "qat_finetune",
            "--backend",
            "fake",
            "--linear-input-granularity",
            "static",
            "--weight-quantization-granularity",
            "tensor",
            "--weight-quantizer",
            "lsq_plus",
            "--digital-boundary-layers",
            "--raoq-affine-activation",
            "--raoq-learnable-affine",
            "--raoq-affine-init",
            "mse_grid",
        ]
    )

    with pytest.raises(ValueError, match="all eligible layers mapped"):
        run_imagenet_qat.validate_raoq_protocol(args)


@pytest.mark.parametrize(
    ("extra_args", "message"),
    [
        (["--raoq-a-shift"], "without A-shift"),
        (["--backend", "aimc"], "backend=fake"),
    ],
)
def test_raoq_clean_protocol_rejects_quantizer_contract_mismatch(extra_args, message):
    base = [
        "--raoq-protocol-stage",
        "clean",
        "--mode",
        "qat_finetune",
        "--backend",
        "fake",
        "--linear-input-granularity",
        "static",
        "--weight-quantization-granularity",
        "tensor",
        "--weight-quantizer",
        "lsq_plus",
        "--digital-boundary-layers",
        "--raoq-affine-activation",
        "--raoq-learnable-affine",
        "--raoq-affine-init",
        "mse_grid",
    ]
    if extra_args == ["--backend", "aimc"]:
        base[base.index("fake")] = "aimc"
        extra_args = []
    args = run_imagenet_qat.build_argparser().parse_args(base + extra_args)

    with pytest.raises(ValueError, match=message):
        run_imagenet_qat.validate_raoq_protocol(args)


def test_raoq_clean_protocol_rejects_missing_affine_quantizer():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--raoq-protocol-stage",
            "clean",
            "--mode",
            "qat_finetune",
            "--backend",
            "fake",
            "--linear-input-granularity",
            "static",
        ]
    )

    with pytest.raises(ValueError, match="affine activation"):
        run_imagenet_qat.validate_raoq_protocol(args)


def test_raoq_clean_protocol_rejects_fixed_affine_quantizer():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--raoq-protocol-stage",
            "clean",
            "--mode",
            "qat_finetune",
            "--backend",
            "fake",
            "--linear-input-granularity",
            "static",
            "--raoq-affine-activation",
        ]
    )

    with pytest.raises(ValueError, match="learnable"):
        run_imagenet_qat.validate_raoq_protocol(args)


def test_raoq_clean_protocol_rejects_minmax_affine_initialization():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--raoq-protocol-stage",
            "clean",
            "--mode",
            "qat_finetune",
            "--backend",
            "fake",
            "--linear-input-granularity",
            "static",
            "--raoq-affine-activation",
            "--raoq-learnable-affine",
        ]
    )

    with pytest.raises(ValueError, match="MSE"):
        run_imagenet_qat.validate_raoq_protocol(args)


def test_raoq_protocol_rejects_per_channel_cnn_weights():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--raoq-protocol-stage",
            "clean",
            "--mode",
            "qat_finetune",
            "--backend",
            "fake",
            "--linear-input-granularity",
            "static",
            "--raoq-affine-activation",
            "--raoq-learnable-affine",
            "--raoq-affine-init",
            "mse_grid",
            "--weight-quantization-granularity",
            "channel",
        ]
    )

    with pytest.raises(ValueError, match="per-tensor weights"):
        run_imagenet_qat.validate_raoq_protocol(args)


@pytest.mark.parametrize(
    ("extra_args", "message"),
    [
        (["--digital-boundary-layers"], "LSQ\\+ weight quantization"),
        (["--weight-quantizer", "lsq_plus"], "digital boundary layers"),
    ],
)
def test_raoq_protocol_rejects_missing_weight_or_boundary_contract(extra_args, message):
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--raoq-protocol-stage",
            "clean",
            "--mode",
            "qat_finetune",
            "--backend",
            "fake",
            "--linear-input-granularity",
            "static",
            "--weight-quantization-granularity",
            "tensor",
            "--raoq-affine-activation",
            "--raoq-learnable-affine",
            "--raoq-affine-init",
            "mse_grid",
            *extra_args,
        ]
    )

    with pytest.raises(ValueError, match=message):
        run_imagenet_qat.validate_raoq_protocol(args)


def test_raoq_adc_protocol_locks_clean_checkpoint_quantizer():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--raoq-protocol-stage",
            "adc",
            "--mode",
            "qat_finetune",
            "--backend",
            "aimc",
            "--linear-input-granularity",
            "static",
            "--weight-quantization-granularity",
            "tensor",
            "--weight-quantizer",
            "lsq_plus",
            "--digital-boundary-layers",
            "--raoq-affine-activation",
            "--raoq-learnable-affine",
            "--raoq-affine-init",
            "mse_grid",
            "--raoq-a-shift",
            "--static-input-range-source",
            "checkpoint",
            "--initial-model-state",
            "clean-raoq.pt",
            "--adc-bits",
            "6",
            "--adc-mode",
            "fixed",
            "--adc-rounding",
            "floor",
            "--adc-hardware-k",
            "4.0",
            "--adc-range-model",
            "mapped",
            "--tile-rows",
            "512",
        ]
    )

    run_imagenet_qat.validate_raoq_protocol(args)


def test_raoq_adc_eval_protocol_replays_without_training():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--raoq-protocol-stage",
            "adc_eval",
            "--mode",
            "ptq_eval",
            "--backend",
            "aimc",
            "--linear-input-granularity",
            "static",
            "--weight-quantization-granularity",
            "tensor",
            "--weight-quantizer",
            "lsq_plus",
            "--digital-boundary-layers",
            "--raoq-affine-activation",
            "--raoq-learnable-affine",
            "--raoq-affine-init",
            "mse_grid",
            "--raoq-a-shift",
            "--static-input-range-source",
            "checkpoint",
            "--initial-model-state",
            "clean-raoq.pt",
            "--adc-bits",
            "6",
            "--adc-mode",
            "fixed",
            "--adc-rounding",
            "floor",
            "--adc-hardware-k",
            "4.0",
            "--adc-range-model",
            "mapped",
            "--tile-rows",
            "512",
        ]
    )

    run_imagenet_qat.validate_raoq_protocol(args)


def test_raoq_adc_protocol_rejects_range_recalibration():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--raoq-protocol-stage",
            "adc",
            "--mode",
            "qat_finetune",
            "--backend",
            "aimc",
            "--linear-input-granularity",
            "static",
            "--weight-quantization-granularity",
            "tensor",
            "--weight-quantizer",
            "lsq_plus",
            "--digital-boundary-layers",
            "--raoq-affine-activation",
            "--raoq-learnable-affine",
            "--raoq-affine-init",
            "mse_grid",
            "--raoq-a-shift",
            "--static-input-range-source",
            "checkpoint",
            "--calibrate-raoq-a-shift-ranges",
            "--initial-model-state",
            "clean-raoq.pt",
            "--adc-bits",
            "6",
            "--adc-mode",
            "fixed",
            "--adc-rounding",
            "floor",
            "--adc-hardware-k",
            "4.0",
            "--adc-range-model",
            "mapped",
        ]
    )

    with pytest.raises(ValueError, match="must not recalibrate"):
        run_imagenet_qat.validate_raoq_protocol(args)


def test_raoq_published_adc_protocol_requires_512_physical_rows():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--raoq-protocol-stage",
            "adc",
            "--mode",
            "qat_finetune",
            "--backend",
            "aimc",
            "--linear-input-granularity",
            "static",
            "--weight-quantization-granularity",
            "tensor",
            "--weight-quantizer",
            "lsq_plus",
            "--digital-boundary-layers",
            "--raoq-affine-activation",
            "--raoq-learnable-affine",
            "--raoq-affine-init",
            "mse_grid",
            "--raoq-a-shift",
            "--static-input-range-source",
            "checkpoint",
            "--initial-model-state",
            "clean-raoq.pt",
            "--adc-bits",
            "8",
            "--adc-mode",
            "fixed",
            "--adc-rounding",
            "floor",
            "--adc-hardware-k",
            "4.0",
            "--adc-range-model",
            "mapped",
            "--tile-rows",
            "128",
        ]
    )

    with pytest.raises(ValueError, match="512 physical rows"):
        run_imagenet_qat.validate_raoq_protocol(args)


def test_raoq_published_adc_protocol_rejects_nonpublished_hardware_k():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--raoq-protocol-stage",
            "adc",
            "--mode",
            "qat_finetune",
            "--backend",
            "aimc",
            "--linear-input-granularity",
            "static",
            "--weight-quantization-granularity",
            "tensor",
            "--weight-quantizer",
            "lsq_plus",
            "--digital-boundary-layers",
            "--raoq-affine-activation",
            "--raoq-learnable-affine",
            "--raoq-affine-init",
            "mse_grid",
            "--raoq-a-shift",
            "--static-input-range-source",
            "checkpoint",
            "--initial-model-state",
            "clean-raoq.pt",
            "--adc-bits",
            "8",
            "--adc-mode",
            "fixed",
            "--adc-rounding",
            "floor",
            "--adc-hardware-k",
            "3.0",
            "--adc-range-model",
            "mapped",
            "--tile-rows",
            "512",
        ]
    )

    with pytest.raises(ValueError, match="hardware k=4"):
        run_imagenet_qat.validate_raoq_protocol(args)


def test_raoq_coverage_matched_adc_allows_declared_generic_rows():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--raoq-protocol-stage",
            "adc",
            "--raoq-protocol-variant",
            "coverage_matched",
            "--mode",
            "qat_finetune",
            "--backend",
            "aimc",
            "--linear-input-granularity",
            "static",
            "--weight-quantization-granularity",
            "tensor",
            "--weight-quantizer",
            "lsq_plus",
            "--raoq-affine-activation",
            "--raoq-learnable-affine",
            "--raoq-affine-init",
            "mse_grid",
            "--raoq-a-shift",
            "--static-input-range-source",
            "checkpoint",
            "--initial-model-state",
            "clean-raoq.pt",
            "--adc-bits",
            "6",
            "--adc-mode",
            "fixed",
            "--adc-rounding",
            "nearest",
            "--adc-clip",
            "4.0",
            "--adc-range-model",
            "mapped",
            "--tile-rows",
            "128",
        ]
    )

    run_imagenet_qat.validate_raoq_protocol(args)


def test_make_qat_config_supports_unquantized_float_baseline():
    parser = run_imagenet_qat.build_argparser()
    args = parser.parse_args(["--backend", "float"])

    cfg = run_imagenet_qat.make_qat_config(args, alpha=0.0)

    assert cfg.backend == "float"


def test_make_qat_config_exposes_jia_bpbs_datapath():
    parser = run_imagenet_qat.build_argparser()
    args = parser.parse_args(
        [
            "--aimc-datapath",
            "jia_bpbs",
            "--bpbs-implementation",
            "reference",
            "--bpbs-full-scale-rows",
            "64",
            "--adc-read-noise-std-lsb",
            "0.68",
            "--adc-gain-mismatch-std",
            "0.01",
            "--adc-offset-mismatch-std-lsb",
            "0.2",
            "--adc-inl-std-lsb",
            "0.5",
        ]
    )

    cfg = run_imagenet_qat.make_qat_config(args, alpha=0.0)

    assert cfg.aimc_datapath == "jia_bpbs"
    assert cfg.bpbs_implementation == "reference"
    assert cfg.bpbs_full_scale_rows == 64
    assert cfg.adc_read_noise_std_lsb == 0.68
    assert cfg.adc_gain_mismatch_std == 0.01
    assert cfg.adc_offset_mismatch_std_lsb == 0.2
    assert cfg.adc_inl_std_lsb == 0.5


def test_make_qat_config_rejects_generic_hardware_k_for_jia_bpbs():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--aimc-datapath",
            "jia_bpbs",
            "--adc-hardware-k",
            "4.0",
        ]
    )

    with pytest.raises(ValueError, match="hardware k"):
        run_imagenet_qat.make_qat_config(args, alpha=0.0)


def test_make_qat_config_rejects_hardware_k_outside_mapped_range():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--adc-hardware-k",
            "4.0",
        ]
    )

    with pytest.raises(ValueError, match="mapped ADC ranges"):
        run_imagenet_qat.make_qat_config(args, alpha=0.0)


def test_make_qat_config_exposes_mapped_range_contract():
    parser = run_imagenet_qat.build_argparser()
    args = parser.parse_args(
        [
            "--linear-input-granularity",
            "static",
            "--adc-range-model",
            "mapped",
            "--adc-mode",
            "fixed",
            "--adc-clip",
            "4.0",
            "--generic-max-partial-elements",
            "12345",
        ]
    )

    cfg = run_imagenet_qat.make_qat_config(args, alpha=0.0)

    assert cfg.linear_input_granularity == "static"
    assert cfg.adc_range_model == "mapped"
    assert cfg.adc_clip == 4.0
    assert cfg.generic_max_partial_elements == 12345


def test_make_qat_config_exposes_adc_rounding_semantics():
    args = run_imagenet_qat.build_argparser().parse_args(["--adc-rounding", "floor"])

    cfg = run_imagenet_qat.make_qat_config(args, alpha=0.0)

    assert cfg.adc_rounding == "floor"


def test_make_qat_config_rejects_mapped_range_without_static_input():
    parser = run_imagenet_qat.build_argparser()
    args = parser.parse_args(
        ["--adc-range-model", "mapped", "--adc-mode", "fixed", "--adc-clip", "4.0"]
    )

    with pytest.raises(ValueError, match="static input range"):
        run_imagenet_qat.make_qat_config(args, alpha=0.0)


def test_weight_kurtosis_loss_is_finite_for_wrapped_model():
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 3), torch.nn.ReLU(), torch.nn.Linear(3, 2)
    )
    run_imagenet_qat.wrap_qat_model(
        model,
        run_imagenet_qat.QATConfig(input_bits=4, weight_bits=4, backend="aimc"),
    )

    loss = run_imagenet_qat.weight_kurtosis_loss(model)

    assert torch.isfinite(loss)
    assert loss.ndim == 0


def test_weight_kurtosis_loss_supports_raoq_layer_sum():
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 3), torch.nn.ReLU(), torch.nn.Linear(3, 2)
    )
    run_imagenet_qat.wrap_qat_model(
        model,
        run_imagenet_qat.QATConfig(input_bits=4, weight_bits=4, backend="aimc"),
    )

    mean_loss = run_imagenet_qat.weight_kurtosis_loss(model, reduction="mean")
    summed_loss = run_imagenet_qat.weight_kurtosis_loss(model, reduction="sum")

    torch.testing.assert_close(summed_loss, 2.0 * mean_loss)


def test_weight_kurtosis_loss_uses_active_lsq_quantizer_and_population_std():
    model = torch.nn.Sequential(torch.nn.Linear(4, 1, bias=False))
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[-1.5, -0.5, 0.5, 1.5]]))
    run_imagenet_qat.wrap_qat_model(
        model,
        run_imagenet_qat.QATConfig(
            input_bits=4,
            weight_bits=3,
            weight_quantization_granularity="tensor",
            weight_quantizer="lsq_plus",
            backend="fake",
            fast_ops=False,
        ),
    )
    wrapper = model[0]
    with torch.no_grad():
        wrapper._lsq_weight_scale.fill_(0.4)
    quantized = wrapper._quantize_weight(wrapper.module.weight)
    centered = quantized - quantized.mean()
    expected = (centered / centered.std(unbiased=False)).pow(4).mean()

    actual = run_imagenet_qat.weight_kurtosis_loss(model)
    actual.backward()

    torch.testing.assert_close(actual, expected)
    assert wrapper._lsq_weight_scale.grad is not None
    assert torch.isfinite(wrapper._lsq_weight_scale.grad).all()


def test_raoq_bitaug_cosine_weight_reaches_zero_at_last_step():
    assert run_imagenet_qat.scheduled_auxiliary_weight(1.0, "cosine", 0, 5) == 1.0
    assert run_imagenet_qat.scheduled_auxiliary_weight(
        1.0, "cosine", 2, 5
    ) == pytest.approx(0.5)
    assert run_imagenet_qat.scheduled_auxiliary_weight(1.0, "cosine", 4, 5) == 0.0


def test_raoq_bitaug_uniform_sampling_is_seed_reproducible():
    first = torch.Generator().manual_seed(17)
    second = torch.Generator().manual_seed(17)

    first_sequence = [
        run_imagenet_qat.select_bitaug_bit((5, 7, 8), step, "uniform", first)
        for step in range(8)
    ]
    second_sequence = [
        run_imagenet_qat.select_bitaug_bit((5, 7, 8), step, "uniform", second)
        for step in range(8)
    ]

    assert first_sequence == second_sequence
    assert set(first_sequence) <= {5, 7, 8}


def test_parser_exposes_staged_raoq_protocol(tmp_path):
    checkpoint = tmp_path / "clean_qat.pt"
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--initial-model-state",
            str(checkpoint),
            "--w-reshape-reduction",
            "sum",
            "--adc-bitaug-sampling",
            "uniform",
            "--adc-bitaug-schedule",
            "cosine",
        ]
    )

    assert args.initial_model_state == checkpoint
    assert args.w_reshape_reduction == "sum"
    assert args.adc_bitaug_sampling == "uniform"
    assert args.adc_bitaug_schedule == "cosine"


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--adc-bitaug-weight", "1.0"], "requires auxiliary ADC bits"),
        (
            ["--adc-bitaug-weight", "1.0", "--adc-bitaug-bits", "0,7"],
            "must be positive",
        ),
        (
            [
                "--backend",
                "fake",
                "--adc-bitaug-weight",
                "1.0",
                "--adc-bitaug-bits",
                "5,7",
            ],
            "requires backend=aimc",
        ),
        (["--w-reshape-weight", "-0.1"], "must be nonnegative"),
    ],
)
def test_validate_training_auxiliaries_rejects_silent_raoq_misconfiguration(
    arguments, message
):
    args = run_imagenet_qat.build_argparser().parse_args(arguments)
    bits = run_imagenet_qat.parse_int_list(args.adc_bitaug_bits)

    with pytest.raises(ValueError, match=message):
        run_imagenet_qat.validate_training_auxiliaries(args, bits)


def test_initial_model_state_round_trip_is_strict_and_hashed(tmp_path):
    config = run_imagenet_qat.QATConfig(backend="fake")
    source = torch.nn.Sequential(torch.nn.Linear(4, 3))
    run_imagenet_qat.wrap_qat_model(source, config)
    checkpoint = tmp_path / "model_state.pt"
    torch.save(source.state_dict(), checkpoint)
    replay = torch.nn.Sequential(torch.nn.Linear(4, 3))
    run_imagenet_qat.wrap_qat_model(replay, config)

    provenance = run_imagenet_qat.load_initial_model_state(replay, checkpoint)

    assert provenance["initial_model_state"] == str(checkpoint.resolve())
    assert len(provenance["initial_model_state_sha256"]) == 64
    for name, value in source.state_dict().items():
        torch.testing.assert_close(value, replay.state_dict()[name], equal_nan=True)

    incompatible = torch.nn.Sequential(torch.nn.Linear(4, 2))
    run_imagenet_qat.wrap_qat_model(incompatible, config)
    with pytest.raises(RuntimeError, match="size mismatch"):
        run_imagenet_qat.load_initial_model_state(incompatible, checkpoint)


def test_hardware_state_configs_keep_one_adc_precision():
    primary = run_imagenet_qat.QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        adc_bits=6,
        adc_mode="fixed",
        adc_clip=10.0,
        seed=1,
    )

    configs = run_imagenet_qat.build_hardware_state_configs(
        primary,
        states_per_batch=3,
        hardware_seeds=(2, 3),
        range_jitter=0.1,
        global_step=0,
    )

    assert [config.adc_bits for config in configs] == [6, 6, 6]
    assert [config.seed for config in configs] == [2, 3, 2]
    assert [config.adc_clip for config in configs] == [9.0, 10.0, 11.0]


def test_clean_qat_config_keeps_operand_quantization_but_removes_hardware_error():
    hardware = run_imagenet_qat.QATConfig(
        input_bits=6,
        weight_bits=7,
        backend="aimc",
        aimc_datapath="jia_bpbs",
        adc_bits=6,
        adc_inl_std_lsb=0.5,
        adc_read_noise_std_lsb=0.68,
        bit_flip_prob=0.01,
    )

    clean = run_imagenet_qat.clean_qat_config(hardware)

    assert clean.input_bits == 6
    assert clean.weight_bits == 7
    assert clean.backend == "fake"
    assert clean.adc_bits is None
    assert clean.adc_inl_std_lsb == 0.0
    assert clean.adc_read_noise_std_lsb == 0.0
    assert clean.bit_flip_prob == 0.0


def test_full_precision_qat_config_disables_operand_and_hardware_quantization():
    hardware = run_imagenet_qat.QATConfig(
        input_bits=6,
        weight_bits=7,
        backend="aimc",
        adc_bits=6,
        adc_inl_std_lsb=0.5,
        adc_read_noise_std_lsb=0.68,
    )

    full_precision = run_imagenet_qat.full_precision_qat_config(hardware)

    assert full_precision.backend == "float"
    assert full_precision.adc_bits is None
    assert full_precision.adc_inl_std_lsb == 0.0
    assert full_precision.adc_read_noise_std_lsb == 0.0


def test_range_calibration_config_keeps_adc_and_deterministic_response_only():
    primary = run_imagenet_qat.QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        adc_bits=6,
        adc_mode="fixed",
        adc_clip=4.0,
        adc_placement="layer_output",
        alpha=0.2,
        ir_drop=0.03,
        noise_std=0.1,
        bit_flip_prob=0.01,
        stuck_at_prob=0.02,
        adc_gain_mismatch_std=0.03,
        adc_offset_mismatch_std_lsb=0.2,
        adc_inl_std_lsb=0.4,
        adc_read_noise_std_lsb=0.68,
    )

    calibration = run_imagenet_qat.range_calibration_hardware_config(
        primary,
        adc_placement="physical_partial_sum",
    )

    assert calibration.adc_bits == 6
    assert calibration.adc_clip == 4.0
    assert calibration.adc_placement == "physical_partial_sum"
    assert calibration.alpha == 0.2
    assert calibration.ir_drop == 0.03
    assert calibration.noise_std == 0.0
    assert calibration.bit_flip_prob == 0.0
    assert calibration.stuck_at_prob == 0.0
    assert calibration.adc_gain_mismatch_std == 0.0
    assert calibration.adc_offset_mismatch_std_lsb == 0.0
    assert calibration.adc_inl_std_lsb == 0.0
    assert calibration.adc_read_noise_std_lsb == 0.0


def test_parser_exposes_range_reconstruction_weight():
    parser = run_imagenet_qat.build_argparser()

    args = parser.parse_args(["--range-reconstruction-weight", "0.25"])

    assert args.range_reconstruction_weight == 0.25


def test_parser_can_calibrate_the_physical_graph_for_an_output_qat_control():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--adc-placement",
            "layer_output",
            "--range-calibration-adc-placement",
            "physical_partial_sum",
        ]
    )

    assert args.adc_placement == "layer_output"
    assert args.range_calibration_adc_placement == "physical_partial_sum"


def test_parser_exposes_dimensionless_range_score_controls():
    parser = run_imagenet_qat.build_argparser()

    args = parser.parse_args(
        [
            "--range-projected-weight",
            "0.5",
            "--range-score-normalization",
            "candidate_span",
        ]
    )

    assert args.range_projected_weight == 0.5
    assert args.range_score_normalization == "candidate_span"


def test_parser_exposes_feasible_projected_range_controls():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--range-selection-mode",
            "feasible_projected",
            "--range-local-nmse-budget",
            "0.01",
            "--range-saturation-budget",
            "0.001",
        ]
    )

    run_imagenet_qat.validate_range_selection(args)

    assert args.range_selection_mode == "feasible_projected"
    assert args.range_local_nmse_budget == 0.01
    assert args.range_saturation_budget == 0.001


@pytest.mark.parametrize(
    "arguments",
    [
        ["--range-selection-mode", "feasible_projected"],
        [
            "--range-selection-mode",
            "feasible_projected",
            "--range-local-nmse-budget",
            "0",
            "--range-saturation-budget",
            "0.001",
        ],
    ],
)
def test_feasible_projected_range_requires_positive_budgets(arguments):
    args = run_imagenet_qat.build_argparser().parse_args(arguments)

    with pytest.raises(ValueError, match="positive.*budgets"):
        run_imagenet_qat.validate_range_selection(args)


def test_weighted_range_selection_does_not_require_feasibility_budgets():
    args = run_imagenet_qat.build_argparser().parse_args([])

    run_imagenet_qat.validate_range_selection(args)


def test_parser_exposes_frozen_training_module_mode():
    args = run_imagenet_qat.build_argparser().parse_args(
        ["--training-module-mode", "eval"]
    )

    assert args.training_module_mode == "eval"


def test_parser_exposes_global_replay_range_controls():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--range-selection-mode",
            "global_replay",
            "--range-global-min-improvement",
            "0.001",
        ]
    )

    run_imagenet_qat.validate_range_selection(args)

    assert args.range_selection_mode == "global_replay"
    assert args.range_global_min_improvement == 0.001


def test_global_replay_range_rejects_negative_minimum_improvement():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--range-selection-mode",
            "global_replay",
            "--range-global-min-improvement",
            "-0.001",
        ]
    )

    with pytest.raises(ValueError, match="nonnegative"):
        run_imagenet_qat.validate_range_selection(args)


def test_parser_exposes_coordinate_global_replay_controls():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--range-selection-mode",
            "global_replay",
            "--range-global-search",
            "coordinate",
            "--range-global-baseline",
            "checkpoint",
            "--range-global-guard-batches",
            "2",
            "--range-global-max-sweeps",
            "3",
        ]
    )

    run_imagenet_qat.validate_range_selection(args)

    assert args.range_global_search == "coordinate"
    assert args.range_global_baseline == "checkpoint"
    assert args.range_global_guard_batches == 2
    assert args.range_global_max_sweeps == 3


def test_coordinate_global_replay_requires_positive_sweep_budget():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--range-selection-mode",
            "global_replay",
            "--range-global-search",
            "coordinate",
            "--range-global-max-sweeps",
            "0",
        ]
    )

    with pytest.raises(ValueError, match="max sweeps"):
        run_imagenet_qat.validate_range_selection(args)


def test_global_replay_rejects_negative_guard_batch_count():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--range-selection-mode",
            "global_replay",
            "--range-global-guard-batches",
            "-1",
        ]
    )

    with pytest.raises(ValueError, match="guard batches"):
        run_imagenet_qat.validate_range_selection(args)


def test_parser_exposes_bounded_input_range_observer_size():
    parser = run_imagenet_qat.build_argparser()

    args = parser.parse_args(["--input-range-observer-max-samples", "12345"])

    assert args.input_range_observer_max_samples == 12345


def test_parser_exposes_checkpoint_static_input_range_source():
    args = run_imagenet_qat.build_argparser().parse_args(
        ["--static-input-range-source", "checkpoint"]
    )

    assert args.static_input_range_source == "checkpoint"


def test_checkpoint_static_input_ranges_require_initial_model_state():
    args = run_imagenet_qat.build_argparser().parse_args(
        ["--static-input-range-source", "checkpoint"]
    )
    config = run_imagenet_qat.QATConfig(
        backend="fake", linear_input_granularity="static"
    )
    model = torch.nn.Sequential(torch.nn.Linear(4, 3))
    run_imagenet_qat.wrap_qat_model(model, config)

    with pytest.raises(ValueError, match="initial-model-state"):
        run_imagenet_qat.checkpoint_input_range_rows(model, args, config)


def test_checkpoint_static_input_ranges_preserve_loaded_wrapper_state(tmp_path):
    checkpoint = tmp_path / "clean_qat.pt"
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--initial-model-state",
            str(checkpoint),
            "--static-input-range-source",
            "checkpoint",
        ]
    )
    config = run_imagenet_qat.QATConfig(
        backend="fake", linear_input_granularity="static"
    )
    model = torch.nn.Sequential(torch.nn.Linear(4, 3))
    run_imagenet_qat.wrap_qat_model(model, config)
    wrapper = next(
        module
        for module in model.modules()
        if isinstance(module, run_imagenet_qat.QATWrapper)
    )
    wrapper._input_range.fill_(3.25)

    rows = run_imagenet_qat.checkpoint_input_range_rows(model, args, config)

    assert rows == [{"layer_name": "0", "input_range": 3.25}]
    assert wrapper.get_input_range() == 3.25


def test_checkpoint_ranges_allow_explicit_raoq_only_calibration(tmp_path):
    checkpoint = tmp_path / "clean_qat.pt"
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--initial-model-state",
            str(checkpoint),
            "--static-input-range-source",
            "checkpoint",
            "--calibrate-raoq-a-shift-ranges",
        ]
    )
    config = run_imagenet_qat.QATConfig(
        backend="aimc",
        linear_input_granularity="static",
        raoq_a_shift=True,
        adc_bits=6,
        adc_mode="fixed",
        adc_clip=4.0,
    )
    model = torch.nn.Sequential(torch.nn.Linear(4, 3))
    run_imagenet_qat.wrap_qat_model(model, config)
    wrapper = next(
        module
        for module in model.modules()
        if isinstance(module, run_imagenet_qat.QATWrapper)
    )
    wrapper._input_range.fill_(3.25)

    rows = run_imagenet_qat.checkpoint_input_range_rows(model, args, config)

    assert rows == [{"layer_name": "0", "input_range": 3.25}]
    assert wrapper.get_input_range() == pytest.approx(3.25)
    with pytest.raises(RuntimeError, match="A-shift range"):
        wrapper.get_raoq_a_shift_range()


def test_parser_exposes_full_precision_preservation_weight():
    parser = run_imagenet_qat.build_argparser()

    args = parser.parse_args(["--fp-preservation-weight", "0.75"])

    assert args.fp_preservation_weight == 0.75


def test_parser_exposes_clean_quant_objective_weight():
    parser = run_imagenet_qat.build_argparser()

    args = parser.parse_args(["--clean-quant-weight", "0.5"])

    assert args.clean_quant_weight == 0.5


def test_parser_exposes_matched_logit_weight():
    parser = run_imagenet_qat.build_argparser()

    args = parser.parse_args(["--matched-logit-weight", "0.75"])

    assert args.matched_logit_weight == 0.75


def test_parser_exposes_explicit_adc_placement_contract():
    parser = run_imagenet_qat.build_argparser()

    args = parser.parse_args(["--adc-placement", "layer_output"])
    config = run_imagenet_qat.make_qat_config(args, alpha=0.0)

    assert args.adc_placement == "layer_output"
    assert config.adc_placement == "layer_output"


def test_validation_schedule_always_runs_final_epoch_and_can_skip_intermediate():
    assert (
        run_imagenet_qat.should_run_validation(epoch=0, epochs=3, frequency=0) is False
    )
    assert (
        run_imagenet_qat.should_run_validation(epoch=2, epochs=3, frequency=0) is True
    )
    assert (
        run_imagenet_qat.should_run_validation(epoch=1, epochs=3, frequency=2) is True
    )
    assert (
        run_imagenet_qat.should_run_validation(epoch=2, epochs=3, frequency=2) is True
    )
    with pytest.raises(ValueError, match="frequency"):
        run_imagenet_qat.should_run_validation(epoch=0, epochs=3, frequency=-1)


def test_parser_exposes_final_only_validation_schedule():
    args = run_imagenet_qat.build_argparser().parse_args(
        ["--validation-frequency", "0"]
    )

    assert args.validation_frequency == 0


def test_training_amp_contract_supports_bfloat16_without_changing_default():
    parser = run_imagenet_qat.build_argparser()

    default_args = parser.parse_args([])
    bf16_args = parser.parse_args(["--training-amp-dtype", "bfloat16"])

    assert default_args.training_amp_dtype == "none"
    assert run_imagenet_qat.resolve_training_amp_dtype("none") is None
    assert (
        run_imagenet_qat.resolve_training_amp_dtype(bf16_args.training_amp_dtype)
        == torch.bfloat16
    )
    with pytest.raises(ValueError, match="training AMP"):
        run_imagenet_qat.resolve_training_amp_dtype("float16")


def test_calibration_batch_size_is_independent_from_training_batch_size():
    parser = run_imagenet_qat.build_argparser()

    inherited = parser.parse_args(["--batch-size", "192"])
    explicit = parser.parse_args(
        ["--batch-size", "192", "--calibration-batch-size", "32"]
    )

    assert (
        run_imagenet_qat.resolve_calibration_batch_size(
            inherited.batch_size,
            inherited.calibration_batch_size,
        )
        == 192
    )
    assert (
        run_imagenet_qat.resolve_calibration_batch_size(
            explicit.batch_size,
            explicit.calibration_batch_size,
        )
        == 32
    )
    with pytest.raises(ValueError, match="calibration batch size"):
        run_imagenet_qat.resolve_calibration_batch_size(192, 0)


def test_parser_exposes_adaptive_path_dual_controls():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--adaptive-path-dual",
            "--path-dual-lr",
            "0.05",
            "--path-dual-initial-weight",
            "0.25",
            "--path-dual-max-weight",
            "4.0",
            "--path-constraint-metric",
            "loss_excess",
            "--path-margin-floor",
            "1.0",
            "--path-fp-target",
            "0.01",
            "--path-clean-target",
            "0.02",
            "--path-graph-target",
            "0.03",
        ]
    )

    assert args.adaptive_path_dual is True
    assert args.path_dual_lr == 0.05
    assert args.path_dual_initial_weight == 0.25
    assert args.path_dual_max_weight == 4.0
    assert args.path_constraint_metric == "loss_excess"
    assert args.path_margin_floor == 1.0
    assert args.path_fp_target == 0.01
    assert args.path_clean_target == 0.02
    assert args.path_graph_target == 0.03


def test_parser_accepts_legacy_path_kl_target_aliases():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--path-fp-kl-target",
            "0.01",
            "--path-clean-kl-target",
            "0.02",
            "--path-graph-kl-target",
            "0.03",
        ]
    )

    assert args.path_fp_target == 0.01
    assert args.path_clean_target == 0.02
    assert args.path_graph_target == 0.03


def test_parser_accepts_hybrid_path_constraint_metric():
    args = run_imagenet_qat.build_argparser().parse_args(
        ["--path-constraint-metric", "hybrid"]
    )

    assert args.path_constraint_metric == "hybrid"


def test_parser_accepts_decision_flip_path_constraint_metric():
    args = run_imagenet_qat.build_argparser().parse_args(
        ["--path-constraint-metric", "decision_flip"]
    )

    assert args.path_constraint_metric == "decision_flip"


def test_adaptive_path_dual_rejects_fixed_path_penalties():
    args = run_imagenet_qat.build_argparser().parse_args(
        [
            "--mode",
            "qat_finetune",
            "--adaptive-path-dual",
            "--clean-quant-weight",
            "0.5",
        ]
    )

    with pytest.raises(ValueError, match="fixed path penalties"):
        run_imagenet_qat.validate_adaptive_path_dual(args)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--adaptive-path-dual"], "qat_finetune"),
        (
            [
                "--mode",
                "qat_finetune",
                "--backend",
                "fake",
                "--adaptive-path-dual",
            ],
            "backend=aimc",
        ),
        (
            [
                "--mode",
                "qat_finetune",
                "--adaptive-path-dual",
                "--path-dual-initial-weight",
                "5",
                "--path-dual-max-weight",
                "4",
            ],
            "initial weight",
        ),
        (
            [
                "--mode",
                "qat_finetune",
                "--adaptive-path-dual",
                "--path-graph-target",
                "-0.1",
            ],
            "targets",
        ),
        (
            [
                "--mode",
                "qat_finetune",
                "--adaptive-path-dual",
                "--path-margin-floor",
                "0",
            ],
            "margin floor",
        ),
    ],
)
def test_adaptive_path_dual_validates_protocol(arguments, message):
    args = run_imagenet_qat.build_argparser().parse_args(arguments)

    with pytest.raises(ValueError, match=message):
        run_imagenet_qat.validate_adaptive_path_dual(args)


def test_parser_exposes_matched_margin_weight():
    parser = run_imagenet_qat.build_argparser()

    args = parser.parse_args(["--matched-margin-weight", "0.75"])

    assert args.matched_margin_weight == 0.75


def test_matched_margin_surrogate_upper_bounds_clean_to_hardware_flip():
    clean_logits = torch.tensor([[3.0, 1.0, -1.0]])
    hardware_logits = torch.tensor([[0.0, 1.0, -1.0]], requires_grad=True)
    labels = torch.tensor([0])

    loss = run_imagenet_qat.matched_margin_flip_surrogate(
        hardware_logits,
        clean_logits,
        labels,
    )

    assert loss.item() >= 1.0
    loss.backward()
    assert hardware_logits.grad is not None
    assert torch.count_nonzero(hardware_logits.grad).item() > 0


def test_matched_margin_surrogate_ignores_clean_quant_errors():
    clean_logits = torch.tensor([[0.0, 2.0]])
    hardware_logits = torch.tensor([[2.0, 0.0]], requires_grad=True)
    labels = torch.tensor([0])

    loss = run_imagenet_qat.matched_margin_flip_surrogate(
        hardware_logits,
        clean_logits,
        labels,
    )

    assert loss.item() == pytest.approx(0.0)
    loss.backward()
    assert torch.equal(hardware_logits.grad, torch.zeros_like(hardware_logits))


def test_matched_margin_surrogate_bounds_flip_from_zero_margin_source():
    source_logits = torch.tensor([[1.0, 1.0]], requires_grad=True)
    destination_logits = torch.tensor([[0.0, 2.0]], requires_grad=True)
    labels = torch.tensor([0])

    loss = run_imagenet_qat.matched_margin_flip_surrogate(
        destination_logits,
        source_logits,
        labels,
    )

    assert loss.item() >= 1.0
    loss.backward()
    assert source_logits.grad is None
    assert destination_logits.grad is not None
    assert torch.count_nonzero(destination_logits.grad).item() > 0


def test_matched_margin_surrogate_uses_a_bounded_unit_margin_floor():
    source_logits = torch.tensor([[1.0, 1.0]])
    destination_logits = torch.tensor([[0.0, 2.0]], requires_grad=True)
    labels = torch.tensor([0])

    loss = run_imagenet_qat.matched_margin_flip_surrogate(
        destination_logits,
        source_logits,
        labels,
    )
    loss.backward()

    assert loss.item() == pytest.approx(3.0)
    assert destination_logits.grad is not None
    assert destination_logits.grad.abs().max().item() <= 1.0


def test_adjacent_margin_surrogates_upper_bound_hardware_error_chain():
    labels = torch.tensor([0, 0, 0])
    base_logits = torch.tensor([[3.0, 0.0], [3.0, 0.0], [0.0, 3.0]])
    adapted_logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [0.0, 2.0]])
    clean_logits = torch.tensor([[1.5, 0.0], [0.0, 1.5], [2.0, 0.0]])
    hardware_logits = torch.tensor([[0.0, 1.0], [0.0, 1.0], [0.0, 2.0]])

    base_error = base_logits.argmax(dim=-1).ne(labels).float().mean()
    hardware_error = hardware_logits.argmax(dim=-1).ne(labels).float().mean()
    transition_bound = sum(
        (
            run_imagenet_qat.matched_margin_flip_surrogate(
                adapted_logits, base_logits, labels
            ),
            run_imagenet_qat.matched_margin_flip_surrogate(
                clean_logits, adapted_logits, labels
            ),
            run_imagenet_qat.matched_margin_flip_surrogate(
                hardware_logits, clean_logits, labels
            ),
        )
    )

    assert hardware_error <= base_error + transition_bound


def test_parser_exposes_matched_kl_global_replay_objective():
    parser = run_imagenet_qat.build_argparser()

    args = parser.parse_args(
        [
            "--range-global-objective",
            "matched_kl",
            "--range-global-temperature",
            "2.5",
        ]
    )

    assert args.range_global_objective == "matched_kl"
    assert args.range_global_temperature == 2.5


def test_range_global_replay_loss_matches_clean_quant_kl():
    hardware_logits = torch.tensor([[1.0, -0.5], [0.25, 0.75]])
    clean_logits = torch.tensor([[1.5, -1.0], [0.0, 1.0]])
    labels = torch.tensor([0, 1])

    loss = run_imagenet_qat.range_global_replay_loss(
        hardware_logits,
        labels,
        objective="matched_kl",
        clean_logits=clean_logits,
        temperature=2.0,
    )

    expected = run_imagenet_qat.distillation_kl(
        hardware_logits,
        clean_logits,
        temperature=2.0,
    )
    assert torch.allclose(loss, expected)


def test_range_global_replay_loss_requires_clean_logits_for_matched_kl():
    with pytest.raises(ValueError, match="clean logits"):
        run_imagenet_qat.range_global_replay_loss(
            torch.zeros(1, 2),
            torch.tensor([0]),
            objective="matched_kl",
        )


def test_multi_state_qat_loss_has_finite_gradients_and_restores_primary_config():
    class ToyClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(4, 3)

        def forward(self, pixel_values):
            return SimpleNamespace(logits=self.fc(pixel_values))

    primary = run_imagenet_qat.QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        input_bits=4,
        weight_bits=4,
        adc_bits=3,
        adc_mode="fixed",
        adc_step=0.25,
        tile_rows=2,
        noise_std=0.01,
        seed=107,
        fast_ops=False,
    )
    model = ToyClassifier()
    run_imagenet_qat.wrap_qat_model(model, primary)
    states = run_imagenet_qat.build_hardware_state_configs(
        primary,
        states_per_batch=2,
        hardware_seeds=(107, 109),
        range_jitter=0.0,
        global_step=0,
    )

    loss = run_imagenet_qat.compute_multi_state_qat_loss(
        model,
        {"pixel_values": torch.randn(5, 4)},
        torch.tensor([0, 1, 2, 0, 1]),
        primary_config=primary,
        hardware_configs=states,
        cvar_weight=0.2,
        cvar_tau=0.8,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert model.fc.module.weight.grad is not None
    assert torch.isfinite(model.fc.module.weight.grad).all()
    assert model.fc.config == primary


def test_multi_state_qat_loss_backpropagates_full_precision_preservation():
    class ToyClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(4, 3)

        def forward(self, pixel_values):
            return SimpleNamespace(logits=self.fc(pixel_values))

    primary = run_imagenet_qat.QATConfig(
        backend="aimc",
        adc_bits=3,
        adc_mode="fixed",
        adc_step=0.25,
        tile_rows=2,
        fast_ops=False,
    )
    model = ToyClassifier()
    run_imagenet_qat.wrap_qat_model(model, primary)
    inputs = {"pixel_values": torch.randn(5, 4)}
    labels = torch.tensor([0, 1, 2, 0, 1])
    teacher_logits = torch.tensor(
        [[4.0, -2.0, -2.0], [-2.0, 4.0, -2.0], [-2.0, -2.0, 4.0]]
    )[labels]

    loss = run_imagenet_qat.compute_multi_state_qat_loss(
        model,
        inputs,
        labels,
        primary_config=primary,
        hardware_configs=(primary,),
        teacher_logits=teacher_logits,
        ce_weight=0.0,
        distill_weight=0.0,
        fp_preservation_weight=1.0,
    )
    run_imagenet_qat.set_qat_config(
        model, run_imagenet_qat.full_precision_qat_config(primary)
    )
    adapted_logits = model(**inputs).logits
    expected = run_imagenet_qat.distillation_kl(
        adapted_logits,
        teacher_logits.detach(),
        temperature=2.0,
    )
    run_imagenet_qat.set_qat_config(model, primary)

    torch.testing.assert_close(loss, expected)
    loss.backward()

    assert loss.item() > 0.0
    assert model.fc.module.weight.grad is not None
    assert torch.count_nonzero(model.fc.module.weight.grad).item() > 0
    assert model.fc.config == primary


def test_multi_state_qat_loss_adds_matched_clean_quant_objective():
    class ToyClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(4, 3)

        def forward(self, pixel_values):
            return SimpleNamespace(logits=self.fc(pixel_values))

    primary = run_imagenet_qat.QATConfig(
        backend="aimc",
        adc_bits=3,
        adc_mode="fixed",
        adc_step=0.25,
        tile_rows=2,
        fast_ops=False,
    )
    model = ToyClassifier()
    run_imagenet_qat.wrap_qat_model(model, primary)
    inputs = {"pixel_values": torch.randn(5, 4)}
    labels = torch.tensor([0, 1, 2, 0, 1])

    hardware_only = run_imagenet_qat.compute_multi_state_qat_loss(
        model,
        inputs,
        labels,
        primary_config=primary,
        hardware_configs=(primary,),
    )
    combined = run_imagenet_qat.compute_multi_state_qat_loss(
        model,
        inputs,
        labels,
        primary_config=primary,
        hardware_configs=(primary,),
        clean_quant_weight=0.5,
    )
    run_imagenet_qat.set_qat_config(model, run_imagenet_qat.clean_qat_config(primary))
    clean_loss = torch.nn.functional.cross_entropy(model(**inputs).logits, labels)
    run_imagenet_qat.set_qat_config(model, primary)

    torch.testing.assert_close(combined, hardware_only + 0.5 * clean_loss)
    combined.backward()
    assert model.fc.module.weight.grad is not None
    assert torch.count_nonzero(model.fc.module.weight.grad).item() > 0
    assert model.fc.config == primary


def test_multi_state_qat_loss_rejects_negative_clean_quant_weight():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    primary = run_imagenet_qat.QATConfig(
        backend="aimc", adc_bits=3, adc_mode="fixed", adc_step=0.25
    )
    run_imagenet_qat.wrap_qat_model(model, primary)

    with pytest.raises(ValueError, match="clean_quant_weight"):
        run_imagenet_qat.compute_multi_state_qat_loss(
            model,
            {"input": torch.randn(3, 2)},
            torch.tensor([0, 1, 0]),
            primary_config=primary,
            hardware_configs=(primary,),
            clean_quant_weight=-0.1,
        )


def test_multi_state_qat_loss_adds_detached_matched_logit_kl():
    class ToyClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(4, 3)

        def forward(self, pixel_values):
            return SimpleNamespace(logits=self.fc(pixel_values))

    primary = run_imagenet_qat.QATConfig(
        backend="aimc",
        input_bits=4,
        weight_bits=4,
        adc_bits=3,
        adc_mode="fixed",
        adc_step=0.25,
        tile_rows=2,
        fast_ops=False,
    )
    model = ToyClassifier()
    run_imagenet_qat.wrap_qat_model(model, primary)
    inputs = {"pixel_values": torch.randn(5, 4)}
    labels = torch.tensor([0, 1, 2, 0, 1])
    temperature = 1.5
    hardware_only = run_imagenet_qat.compute_multi_state_qat_loss(
        model,
        inputs,
        labels,
        primary_config=primary,
        hardware_configs=(primary,),
    )
    combined = run_imagenet_qat.compute_multi_state_qat_loss(
        model,
        inputs,
        labels,
        primary_config=primary,
        hardware_configs=(primary,),
        matched_logit_weight=0.75,
        temperature=temperature,
    )
    run_imagenet_qat.set_qat_config(model, run_imagenet_qat.clean_qat_config(primary))
    clean_logits = model(**inputs).logits
    run_imagenet_qat.set_qat_config(model, primary)
    hardware_logits = model(**inputs).logits
    expected_kl = run_imagenet_qat.distillation_kl(
        hardware_logits,
        clean_logits.detach(),
        temperature,
    )
    run_imagenet_qat.set_qat_config(model, primary)

    torch.testing.assert_close(combined, hardware_only + 0.75 * expected_kl)
    combined.backward()
    assert model.fc.module.weight.grad is not None
    assert torch.count_nonzero(model.fc.module.weight.grad).item() > 0
    assert model.fc.config == primary


def test_multi_state_qat_loss_adds_matched_margin_flip_surrogate():
    class ToyClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(4, 3)

        def forward(self, pixel_values):
            return SimpleNamespace(logits=self.fc(pixel_values))

    primary = run_imagenet_qat.QATConfig(
        backend="aimc",
        input_bits=4,
        weight_bits=4,
        adc_bits=3,
        adc_mode="fixed",
        adc_step=0.25,
        tile_rows=2,
        fast_ops=False,
    )
    model = ToyClassifier()
    run_imagenet_qat.wrap_qat_model(model, primary)
    inputs = {"pixel_values": torch.randn(5, 4)}
    labels = torch.tensor([0, 1, 2, 0, 1])

    hardware_only = run_imagenet_qat.compute_multi_state_qat_loss(
        model,
        inputs,
        labels,
        primary_config=primary,
        hardware_configs=(primary,),
    )
    combined = run_imagenet_qat.compute_multi_state_qat_loss(
        model,
        inputs,
        labels,
        primary_config=primary,
        hardware_configs=(primary,),
        matched_margin_weight=0.75,
    )
    run_imagenet_qat.set_qat_config(model, run_imagenet_qat.clean_qat_config(primary))
    clean_logits = model(**inputs).logits
    run_imagenet_qat.set_qat_config(model, primary)
    hardware_logits = model(**inputs).logits
    expected_margin = run_imagenet_qat.matched_margin_flip_surrogate(
        hardware_logits,
        clean_logits,
        labels,
    )
    run_imagenet_qat.set_qat_config(model, primary)

    torch.testing.assert_close(combined, hardware_only + 0.75 * expected_margin)
    combined.backward()
    assert model.fc.module.weight.grad is not None
    assert model.fc.config == primary


def test_multi_state_qat_loss_returns_three_path_lagrangian_terms():
    class ToyClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(4, 3)

        def forward(self, pixel_values):
            return SimpleNamespace(logits=self.fc(pixel_values))

    primary = run_imagenet_qat.QATConfig(
        backend="aimc",
        input_bits=4,
        weight_bits=4,
        adc_bits=3,
        adc_mode="fixed",
        adc_step=0.25,
        tile_rows=2,
        fast_ops=False,
    )
    model = ToyClassifier()
    run_imagenet_qat.wrap_qat_model(model, primary)
    inputs = {"pixel_values": torch.randn(5, 4)}
    labels = torch.tensor([0, 1, 2, 0, 1])
    teacher_logits = torch.randn(5, 3)
    dual_weights = torch.tensor([0.5, 0.75, 1.25])

    output = run_imagenet_qat.compute_multi_state_qat_loss(
        model,
        inputs,
        labels,
        primary_config=primary,
        hardware_configs=(primary,),
        teacher_logits=teacher_logits,
        temperature=1.5,
        path_dual_weights=dual_weights,
    )

    assert isinstance(output, run_imagenet_qat.PathConstrainedQATOutput)
    constraints = torch.stack(
        (
            output.fp_constraint,
            output.clean_constraint,
            output.graph_constraint,
        )
    )
    torch.testing.assert_close(
        output.loss,
        output.hardware_task_loss + torch.dot(dual_weights, constraints),
    )
    assert torch.isfinite(constraints).all()
    base_task_loss = torch.nn.functional.cross_entropy(teacher_logits, labels)
    torch.testing.assert_close(
        constraints.sum(),
        output.hardware_task_loss - base_task_loss,
    )
    assert output.constraint_metric == "loss_excess"
    output.loss.backward()
    assert model.fc.module.weight.grad is not None
    assert torch.isfinite(model.fc.module.weight.grad).all()
    assert model.fc.config == primary


def test_equal_loss_excess_duals_telescope_in_value_and_gradient():
    class ToyClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(4, 3)

        def forward(self, pixel_values):
            return SimpleNamespace(logits=self.fc(pixel_values))

    primary = run_imagenet_qat.QATConfig(
        backend="aimc",
        input_bits=4,
        weight_bits=4,
        adc_bits=3,
        adc_mode="fixed",
        adc_step=0.25,
        tile_rows=2,
        fast_ops=False,
    )
    model = ToyClassifier()
    run_imagenet_qat.wrap_qat_model(model, primary)
    inputs = {"pixel_values": torch.randn(5, 4)}
    labels = torch.tensor([0, 1, 2, 0, 1])
    dual_weight = 0.75

    output = run_imagenet_qat.compute_multi_state_qat_loss(
        model,
        inputs,
        labels,
        primary_config=primary,
        hardware_configs=(primary,),
        teacher_logits=torch.randn(5, 3),
        path_dual_weights=torch.full((3,), dual_weight),
        path_constraint_metric="loss_excess",
    )

    assert isinstance(output, run_imagenet_qat.PathConstrainedQATOutput)
    parameter = model.fc.module.weight
    lagrangian_gradient = torch.autograd.grad(
        output.loss,
        parameter,
        retain_graph=True,
    )[0]
    hardware_gradient = torch.autograd.grad(
        output.hardware_task_loss,
        parameter,
    )[0]
    torch.testing.assert_close(
        lagrangian_gradient,
        (1.0 + dual_weight) * hardware_gradient,
    )


def test_multi_state_qat_loss_retains_kl_constraint_ablation():
    class ToyClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(4, 3)

        def forward(self, pixel_values):
            return SimpleNamespace(logits=self.fc(pixel_values))

    primary = run_imagenet_qat.QATConfig(
        backend="aimc",
        input_bits=4,
        weight_bits=4,
        adc_bits=3,
        adc_mode="fixed",
        adc_step=0.25,
        tile_rows=2,
        fast_ops=False,
    )
    model = ToyClassifier()
    run_imagenet_qat.wrap_qat_model(model, primary)

    output = run_imagenet_qat.compute_multi_state_qat_loss(
        model,
        {"pixel_values": torch.randn(5, 4)},
        torch.tensor([0, 1, 2, 0, 1]),
        primary_config=primary,
        hardware_configs=(primary,),
        teacher_logits=torch.randn(5, 3),
        path_dual_weights=torch.ones(3),
        path_constraint_metric="kl",
    )

    assert isinstance(output, run_imagenet_qat.PathConstrainedQATOutput)
    assert output.constraint_metric == "kl"
    constraints = torch.stack(
        (
            output.fp_constraint,
            output.clean_constraint,
            output.graph_constraint,
        )
    )
    assert torch.isfinite(constraints).all()
    assert torch.all(constraints >= -1e-6)


def test_hybrid_path_constraints_use_task_excess_then_path_kl():
    class ToyClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(4, 3)

        def forward(self, pixel_values):
            return SimpleNamespace(logits=self.fc(pixel_values))

    primary = run_imagenet_qat.QATConfig(
        backend="aimc",
        input_bits=4,
        weight_bits=4,
        adc_bits=3,
        adc_mode="fixed",
        adc_step=0.25,
        tile_rows=2,
        fast_ops=False,
    )
    model = ToyClassifier()
    run_imagenet_qat.wrap_qat_model(model, primary)
    inputs = {"pixel_values": torch.randn(5, 4)}
    labels = torch.tensor([0, 1, 2, 0, 1])
    run_imagenet_qat.set_qat_config(
        model, run_imagenet_qat.full_precision_qat_config(primary)
    )
    model.eval()
    with torch.no_grad():
        teacher_logits = model(**inputs).logits
    run_imagenet_qat.set_qat_config(model, primary)
    dual_weights = torch.tensor([0.5, 0.75, 1.25])

    output = run_imagenet_qat.compute_multi_state_qat_loss(
        model,
        inputs,
        labels,
        primary_config=primary,
        hardware_configs=(primary,),
        teacher_logits=teacher_logits,
        path_dual_weights=dual_weights,
        path_constraint_metric="hybrid",
    )

    assert isinstance(output, run_imagenet_qat.PathConstrainedQATOutput)
    assert output.constraint_metric == "hybrid"
    torch.testing.assert_close(
        output.fp_constraint,
        torch.zeros_like(output.fp_constraint),
    )
    assert output.clean_constraint >= -1e-6
    assert output.graph_constraint >= -1e-6
    constraints = torch.stack(
        (
            output.fp_constraint,
            output.clean_constraint,
            output.graph_constraint,
        )
    )
    torch.testing.assert_close(
        output.loss,
        output.hardware_task_loss + torch.dot(dual_weights, constraints),
    )


def test_decision_flip_path_constraints_bound_each_harmful_transition():
    class ToyClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(2, 2, bias=False)

        def forward(self, pixel_values):
            return SimpleNamespace(logits=self.fc(pixel_values))

    primary = run_imagenet_qat.QATConfig(
        backend="aimc",
        input_bits=2,
        weight_bits=2,
        adc_bits=2,
        adc_mode="fixed",
        adc_step=0.25,
        tile_rows=2,
        fast_ops=False,
    )
    model = ToyClassifier()
    with torch.no_grad():
        model.fc.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
    run_imagenet_qat.wrap_qat_model(model, primary)
    inputs = {"pixel_values": torch.tensor([[1.0, 0.0], [0.0, 1.0]])}
    labels = torch.tensor([0, 1])
    teacher_logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    dual_weights = torch.tensor([0.5, 0.75, 1.25])

    output = run_imagenet_qat.compute_multi_state_qat_loss(
        model,
        inputs,
        labels,
        primary_config=primary,
        hardware_configs=(primary,),
        teacher_logits=teacher_logits,
        path_dual_weights=dual_weights,
        path_constraint_metric="decision_flip",
    )

    assert isinstance(output, run_imagenet_qat.PathConstrainedQATOutput)
    assert output.constraint_metric == "decision_flip"
    constraints = torch.stack(
        (
            output.fp_constraint,
            output.clean_constraint,
            output.graph_constraint,
        )
    )
    assert torch.isfinite(constraints).all()
    assert torch.all(constraints >= 0.0)
    torch.testing.assert_close(
        output.loss,
        output.hardware_task_loss + torch.dot(dual_weights, constraints),
    )
    output.loss.backward()
    assert model.fc.module.weight.grad is not None
    assert torch.isfinite(model.fc.module.weight.grad).all()


def test_path_constraints_do_not_treat_dropout_as_adaptation_drift():
    class FunctionalDropout(torch.nn.Module):
        def forward(self, inputs):
            return torch.nn.functional.dropout(
                inputs,
                p=1.0,
                training=self.training,
            )

    class ToyClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.stochastic = FunctionalDropout()
            self.fc = torch.nn.Linear(4, 3)

        def forward(self, pixel_values):
            return SimpleNamespace(logits=self.fc(self.stochastic(pixel_values)))

    primary = run_imagenet_qat.QATConfig(
        backend="aimc",
        input_bits=8,
        weight_bits=8,
        adc_bits=6,
        adc_mode="fixed",
        adc_step=0.01,
        tile_rows=4,
        fast_ops=False,
    )
    model = ToyClassifier()
    run_imagenet_qat.wrap_qat_model(model, primary)
    inputs = {"pixel_values": torch.randn(5, 4)}
    labels = torch.tensor([0, 1, 2, 0, 1])
    run_imagenet_qat.set_qat_config(
        model, run_imagenet_qat.full_precision_qat_config(primary)
    )
    model.eval()
    with torch.no_grad():
        teacher_logits = model(**inputs).logits
    model.train()
    run_imagenet_qat.set_qat_config(model, primary)

    output = run_imagenet_qat.compute_multi_state_qat_loss(
        model,
        inputs,
        labels,
        primary_config=primary,
        hardware_configs=(primary,),
        teacher_logits=teacher_logits,
        path_dual_weights=torch.ones(3),
    )

    assert isinstance(output, run_imagenet_qat.PathConstrainedQATOutput)
    torch.testing.assert_close(
        output.fp_constraint,
        torch.zeros_like(output.fp_constraint),
    )
    assert model.stochastic.training is True
    assert model.fc.config == primary


def test_path_dual_update_projects_nonnegative_bounded_weights():
    weights = torch.tensor([1.0, 1.0, 0.1])
    constraints = torch.tensor([0.2, 0.05, 0.0])
    targets = torch.tensor([0.1, 0.1, 0.2])

    run_imagenet_qat.update_path_dual_weights(
        weights,
        constraints,
        targets,
        learning_rate=2.0,
        max_weight=1.1,
    )

    torch.testing.assert_close(weights, torch.tensor([1.1, 0.9, 0.0]))


def test_path_dual_loss_rejects_fixed_path_penalties():
    class ToyClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(2, 2)

        def forward(self, pixel_values):
            return SimpleNamespace(logits=self.fc(pixel_values))

    primary = run_imagenet_qat.QATConfig(
        backend="aimc",
        adc_bits=3,
        adc_mode="fixed",
        adc_step=0.25,
        fast_ops=False,
    )
    model = ToyClassifier()
    run_imagenet_qat.wrap_qat_model(model, primary)

    with pytest.raises(ValueError, match="fixed path penalties"):
        run_imagenet_qat.compute_multi_state_qat_loss(
            model,
            {"pixel_values": torch.randn(3, 2)},
            torch.tensor([0, 1, 0]),
            primary_config=primary,
            hardware_configs=(primary,),
            teacher_logits=torch.randn(3, 2),
            clean_quant_weight=0.5,
            path_dual_weights=torch.ones(3),
        )


def test_multi_state_qat_loss_rejects_negative_matched_logit_weight():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    primary = run_imagenet_qat.QATConfig(
        backend="aimc", adc_bits=3, adc_mode="fixed", adc_step=0.25
    )
    run_imagenet_qat.wrap_qat_model(model, primary)

    with pytest.raises(ValueError, match="matched_logit_weight"):
        run_imagenet_qat.compute_multi_state_qat_loss(
            model,
            {"input": torch.randn(3, 2)},
            torch.tensor([0, 1, 0]),
            primary_config=primary,
            hardware_configs=(primary,),
            matched_logit_weight=-0.1,
        )


def test_full_precision_preservation_requires_teacher_logits():
    class ToyClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(2, 2)

        def forward(self, pixel_values):
            return SimpleNamespace(logits=self.fc(pixel_values))

    primary = run_imagenet_qat.QATConfig(
        backend="aimc", adc_bits=3, adc_mode="fixed", adc_step=0.25
    )
    model = ToyClassifier()
    run_imagenet_qat.wrap_qat_model(model, primary)

    with pytest.raises(ValueError, match="teacher logits"):
        run_imagenet_qat.compute_multi_state_qat_loss(
            model,
            {"pixel_values": torch.randn(3, 2)},
            torch.tensor([0, 1, 0]),
            primary_config=primary,
            hardware_configs=(primary,),
            fp_preservation_weight=1.0,
        )


def test_formal_full_data_rejects_subset_limits():
    parser = run_imagenet_qat.build_argparser()
    args = parser.parse_args(
        ["--formal-full-data", "--train-limit", "2048", "--val-limit", "2048"]
    )

    with pytest.raises(ValueError, match="formal-full-data"):
        run_imagenet_qat.validate_data_protocol(args)


def test_build_runtime_row_reports_throughput_and_memory_in_mib():
    row = run_imagenet_qat.build_runtime_row(
        phase="train",
        epoch=2,
        num_items=128,
        elapsed_seconds=4.0,
        peak_allocated_bytes=3 * 1024**2,
        peak_reserved_bytes=5 * 1024**2,
    )

    assert row == {
        "phase": "train",
        "epoch": 2,
        "num_items": 128,
        "elapsed_seconds": 4.0,
        "items_per_second": 32.0,
        "peak_allocated_mib": 3.0,
        "peak_reserved_mib": 5.0,
    }


def test_build_runtime_row_rejects_nonpositive_elapsed_time():
    with pytest.raises(ValueError, match="elapsed_seconds"):
        run_imagenet_qat.build_runtime_row(
            phase="validation",
            epoch=-1,
            num_items=8,
            elapsed_seconds=0.0,
        )


def test_execution_path_coverage_separates_quantized_and_mapped_macs():
    coverage_details = {
        "quantizable_modules": 3,
        "quantizable_parameters": 60,
        "profiled_macs": 600,
        "layers": [
            {
                "layer_name": "first",
                "wrapped": True,
                "parameters": 10,
                "macs": 100,
            },
            {
                "layer_name": "body",
                "wrapped": True,
                "parameters": 40,
                "macs": 480,
            },
            {
                "layer_name": "last",
                "wrapped": True,
                "parameters": 10,
                "macs": 20,
            },
        ],
    }

    result = run_imagenet_qat.execution_path_coverage(
        coverage_details,
        digital_layer_names=("first", "last"),
    )

    assert result == {
        "mapped_modules": 1,
        "mapped_module_ratio": pytest.approx(1 / 3),
        "mapped_parameters": 40,
        "mapped_parameter_ratio": pytest.approx(2 / 3),
        "mapped_macs": 480,
        "mapped_mac_ratio": pytest.approx(0.8),
        "digital_quantized_modules": 2,
        "digital_quantized_parameters": 20,
        "digital_quantized_macs": 120,
    }


def test_make_optimizer_supports_raoq_style_sgd():
    parameter = torch.nn.Parameter(torch.tensor(1.0))

    optimizer = run_imagenet_qat.make_optimizer(
        [parameter],
        name="sgd",
        lr=0.002,
        momentum=0.9,
        weight_decay=1e-4,
    )

    assert isinstance(optimizer, torch.optim.SGD)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.002)
    assert optimizer.param_groups[0]["momentum"] == pytest.approx(0.9)
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(1e-4)


def test_qat_optimizer_groups_separate_positive_scales_from_weight_decay():
    model = torch.nn.Sequential(torch.nn.Linear(4, 3))
    run_imagenet_qat.wrap_qat_model(
        model,
        run_imagenet_qat.QATConfig(
            backend="fake",
            weight_quantizer="lsq_plus",
            scale_parameterization="log",
            linear_input_granularity="static",
            raoq_affine_activation=True,
            raoq_affine_learnable=True,
        ),
    )

    groups = run_imagenet_qat.qat_optimizer_parameter_groups(
        model,
        classifier_only=False,
        base_lr=0.002,
        weight_scale_lr_factor=0.01,
        activation_qparam_lr_factor=2.0,
    )
    optimizer = run_imagenet_qat.make_optimizer(
        groups,
        name="sgd",
        lr=0.002,
        momentum=0.9,
        weight_decay=1e-4,
    )
    by_name = {group["group_name"]: group for group in optimizer.param_groups}

    assert by_name["model"]["lr"] == pytest.approx(0.002)
    assert by_name["model"]["weight_decay"] == pytest.approx(1e-4)
    assert by_name["weight_scale"]["lr"] == pytest.approx(0.00002)
    assert by_name["weight_scale"]["weight_decay"] == 0.0
    assert by_name["activation_qparam"]["lr"] == pytest.approx(0.004)
    assert by_name["activation_qparam"]["weight_decay"] == 0.0


def test_cosine_scheduler_reaches_zero_at_locked_step_budget():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=0.2)
    scheduler = run_imagenet_qat.make_lr_scheduler(
        optimizer, name="cosine", total_steps=4
    )

    observed = []
    for _ in range(4):
        optimizer.step()
        scheduler.step()
        observed.append(optimizer.param_groups[0]["lr"])

    assert observed[0] < 0.2
    assert observed[-1] == pytest.approx(0.0)


def test_optimizer_parser_records_training_policy():
    parser = run_imagenet_qat.build_argparser()

    args = parser.parse_args(
        [
            "--optimizer",
            "sgd",
            "--momentum",
            "0.8",
            "--weight-decay",
            "0.0001",
            "--lr-scheduler",
            "cosine",
        ]
    )

    assert args.optimizer == "sgd"
    assert args.momentum == pytest.approx(0.8)
    assert args.weight_decay == pytest.approx(0.0001)
    assert args.lr_scheduler == "cosine"
