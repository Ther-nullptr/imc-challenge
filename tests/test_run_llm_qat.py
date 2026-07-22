# ruff: noqa: E402
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_llm_qat

from imc_challenge.qat import (
    QATConfig,
    QATLoRALinear,
    finish_input_range_calibration,
    finish_smoothquant_calibration,
    start_input_range_calibration,
    start_smoothquant_calibration,
    wrap_qat_lora_adapters,
    wrap_qat_model,
)


def test_token_block_dataset_covers_each_next_token_once():
    dataset = run_llm_qat.TokenBlockDataset(
        list(range(10)), sequence_length=4, pad_token_id=99
    )

    predicted = []
    for item in dataset:
        valid = item["attention_mask"].bool()
        predicted.extend(item["input_ids"][1:][valid[1:]].tolist())

    assert predicted == list(range(1, 10))


def test_tokenize_file_suppresses_tokenizer_context_warning_without_truncation(
    tmp_path,
):
    class RecordingTokenizer:
        def __init__(self):
            self.kwargs = None

        def __call__(self, text, **kwargs):
            self.kwargs = kwargs
            return {"input_ids": [1, 2, 3]}

    path = tmp_path / "corpus.txt"
    path.write_text("a long training corpus", encoding="utf-8")
    tokenizer = RecordingTokenizer()

    token_ids = run_llm_qat.tokenize_file(tokenizer, path, max_tokens=0)

    assert token_ids == [1, 2, 3]
    assert tokenizer.kwargs == {"add_special_tokens": True, "verbose": False}


def test_causal_token_losses_mask_padding_and_return_individual_tokens():
    logits = torch.tensor(
        [
            [
                [0.0, 4.0, 0.0],
                [0.0, 0.0, 4.0],
                [4.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
            ]
        ]
    )
    input_ids = torch.tensor([[0, 1, 2, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 0]])

    losses = run_llm_qat.causal_token_losses(logits, input_ids, attention_mask)

    assert losses.shape == (2,)
    assert torch.all(losses < 0.1)


def test_causal_teacher_kl_is_zero_for_match_and_positive_for_drift():
    teacher = torch.tensor([[[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]]], requires_grad=False)
    student = teacher.clone().requires_grad_()
    attention_mask = torch.ones(1, 3, dtype=torch.long)

    matched = run_llm_qat.causal_teacher_kl(student, teacher, attention_mask)
    drifted = run_llm_qat.causal_teacher_kl(-student, teacher, attention_mask)

    assert matched.abs() < 1e-6
    assert drifted > 0.5
    drifted.backward()
    assert student.grad is not None


def test_base_full_precision_teacher_is_frozen_and_trains_adapter():
    class ToyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(5, 5, bias=False)

        def forward(self, input_ids, attention_mask=None):
            hidden = torch.nn.functional.one_hot(input_ids, num_classes=5).float()
            return SimpleNamespace(logits=self.proj(hidden))

    primary = QATConfig(backend="float", input_bits=8, weight_bits=8)
    model = wrap_qat_model(ToyLM(), primary)
    for parameter in model.parameters():
        parameter.requires_grad = False
    assert wrap_qat_lora_adapters(model, rank=2, alpha=2.0) == 1
    adapter = next(
        module for module in model.modules() if isinstance(module, QATLoRALinear)
    )
    with torch.no_grad():
        adapter.lora_b.copy_(
            torch.arange(adapter.lora_b.numel(), dtype=adapter.lora_b.dtype).reshape_as(
                adapter.lora_b
            )
            / 10.0
        )
    batch = {
        "input_ids": torch.tensor([[0, 1, 2, 3]]),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
    }

    loss, metrics = run_llm_qat.compute_multi_state_token_loss(
        model,
        batch,
        primary_config=primary,
        hardware_configs=(primary,),
        task_loss_weight=0.0,
        cvar_weight=0.0,
        cvar_tau=0.9,
        teacher_kl_weight=1.0,
        teacher_mode="base_full_precision",
        teacher_temperature=2.0,
    )
    loss.backward()

    assert metrics["teacher_kl"] > 0.0
    assert adapter.lora_b.grad is not None
    assert adapter.qat_layer.module.weight.grad is None
    assert adapter.adapter_enabled is True


def test_base_preservation_kl_penalizes_full_precision_adapter_drift():
    class ToyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(5, 5, bias=False)

        def forward(self, input_ids, attention_mask=None):
            hidden = torch.nn.functional.one_hot(input_ids, num_classes=5).float()
            return SimpleNamespace(logits=self.proj(hidden))

    primary = QATConfig(
        backend="aimc",
        adc_bits=4,
        adc_mode="fixed",
        adc_clip=2.0,
        tile_rows=3,
    )
    model = wrap_qat_model(ToyLM(), primary)
    for parameter in model.parameters():
        parameter.requires_grad = False
    assert wrap_qat_lora_adapters(model, rank=2, alpha=2.0) == 1
    adapter = next(
        module for module in model.modules() if isinstance(module, QATLoRALinear)
    )
    with torch.no_grad():
        adapter.lora_b.copy_(
            torch.arange(adapter.lora_b.numel(), dtype=adapter.lora_b.dtype).reshape_as(
                adapter.lora_b
            )
            / 10.0
        )
    batch = {
        "input_ids": torch.tensor([[0, 1, 2, 3]]),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
    }

    loss, metrics = run_llm_qat.compute_multi_state_token_loss(
        model,
        batch,
        primary_config=primary,
        hardware_configs=(primary,),
        task_loss_weight=0.0,
        cvar_weight=0.0,
        cvar_tau=0.9,
        teacher_kl_weight=0.0,
        teacher_mode="base_full_precision",
        base_preservation_kl_weight=1.0,
    )
    loss.backward()

    assert metrics["base_preservation_kl"] > 0.0
    assert adapter.lora_b.grad is not None
    assert adapter.qat_layer.module.weight.grad is None
    assert adapter.adapter_enabled is True
    assert adapter.qat_layer.config == primary


def test_llm_hardware_states_keep_uniform_adc_precision():
    primary = QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        adc_bits=6,
        adc_mode="fixed",
        adc_clip=4.0,
        seed=3,
    )

    states = run_llm_qat.build_hardware_state_configs(
        primary,
        states_per_batch=3,
        hardware_seeds=(5, 7),
        global_step=1,
    )

    assert [state.adc_bits for state in states] == [6, 6, 6]
    assert [state.seed for state in states] == [7, 5, 7]


def test_range_calibration_state_is_deterministic_but_keeps_transfer_shape():
    primary = QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        adc_bits=6,
        adc_mode="fixed",
        adc_clip=4.0,
        alpha=0.2,
        ir_drop=0.1,
        noise_std=0.3,
        adc_gain_mismatch_std=0.01,
        adc_offset_mismatch_std_lsb=0.2,
        adc_inl_std_lsb=0.4,
        adc_read_noise_std_lsb=0.5,
    )

    calibration = run_llm_qat.range_calibration_hardware_config(primary)

    assert calibration.alpha == primary.alpha
    assert calibration.ir_drop == primary.ir_drop
    assert calibration.adc_bits == primary.adc_bits
    assert calibration.noise_std == 0.0
    assert calibration.adc_gain_mismatch_std == 0.0
    assert calibration.adc_offset_mismatch_std_lsb == 0.0
    assert calibration.adc_inl_std_lsb == 0.0
    assert calibration.adc_read_noise_std_lsb == 0.0


def test_multi_state_token_loss_has_adapter_gradients_and_restores_config():
    class ToyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(5, 5, bias=False)

        def forward(self, input_ids, attention_mask=None):
            hidden = torch.nn.functional.one_hot(input_ids, num_classes=5).float()
            return SimpleNamespace(logits=self.proj(hidden))

    primary = QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        input_bits=8,
        weight_bits=8,
        adc_bits=4,
        adc_mode="fixed",
        adc_clip=2.0,
        tile_rows=3,
        fast_ops=False,
        seed=11,
    )
    model = wrap_qat_model(ToyLM(), primary)
    for parameter in model.parameters():
        parameter.requires_grad = False
    assert wrap_qat_lora_adapters(model, rank=2, alpha=2.0) == 1
    states = run_llm_qat.build_hardware_state_configs(
        primary,
        states_per_batch=2,
        hardware_seeds=(11, 13),
        global_step=0,
    )
    batch = {
        "input_ids": torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]]),
        "attention_mask": torch.ones(2, 4, dtype=torch.long),
    }

    loss, metrics = run_llm_qat.compute_multi_state_token_loss(
        model,
        batch,
        primary_config=primary,
        hardware_configs=states,
        cvar_weight=0.2,
        cvar_tau=0.75,
    )
    loss.backward()

    adapter = next(
        module for module in model.modules() if isinstance(module, QATLoRALinear)
    )
    assert torch.isfinite(loss)
    assert adapter.lora_b.grad is not None
    assert torch.isfinite(adapter.lora_b.grad).all()
    assert metrics["hardware_token_count"] == 12
    assert adapter.qat_layer.config == primary


def test_multi_state_token_loss_adds_matched_clean_quant_objective():
    class ToyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(5, 5, bias=False)

        def forward(self, input_ids, attention_mask=None):
            hidden = torch.nn.functional.one_hot(input_ids, num_classes=5).float()
            return SimpleNamespace(logits=self.proj(hidden))

    primary = QATConfig(
        backend="aimc",
        adc_bits=4,
        adc_mode="fixed",
        adc_clip=2.0,
        tile_rows=3,
        fast_ops=False,
    )
    model = wrap_qat_model(ToyLM(), primary)
    for parameter in model.parameters():
        parameter.requires_grad = False
    assert wrap_qat_lora_adapters(model, rank=2, alpha=2.0) == 1
    batch = {
        "input_ids": torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]]),
        "attention_mask": torch.ones(2, 4, dtype=torch.long),
    }

    hardware_only, _ = run_llm_qat.compute_multi_state_token_loss(
        model,
        batch,
        primary_config=primary,
        hardware_configs=(primary,),
        cvar_weight=0.0,
        cvar_tau=0.9,
    )
    combined, metrics = run_llm_qat.compute_multi_state_token_loss(
        model,
        batch,
        primary_config=primary,
        hardware_configs=(primary,),
        cvar_weight=0.0,
        cvar_tau=0.9,
        clean_quant_weight=0.5,
    )
    run_llm_qat.set_qat_config(model, run_llm_qat.clean_qat_config(primary))
    clean_logits = model(**batch).logits
    clean_loss = run_llm_qat.causal_token_losses(
        clean_logits, batch["input_ids"], batch["attention_mask"]
    ).mean()
    run_llm_qat.set_qat_config(model, primary)

    torch.testing.assert_close(combined, hardware_only + 0.5 * clean_loss)
    assert metrics["clean_quant_loss"] == pytest.approx(clean_loss.item())
    combined.backward()
    adapter = next(
        module for module in model.modules() if isinstance(module, QATLoRALinear)
    )
    assert adapter.lora_b.grad is not None
    assert adapter.qat_layer.config == primary


def test_clean_quant_objective_uses_original_teacher_when_requested():
    class ToyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(5, 5, bias=False)

        def forward(self, input_ids, attention_mask=None):
            hidden = torch.nn.functional.one_hot(input_ids, num_classes=5).float()
            return SimpleNamespace(logits=self.proj(hidden))

    primary = QATConfig(
        backend="aimc", adc_bits=4, adc_mode="fixed", adc_clip=2.0, tile_rows=3
    )
    model = wrap_qat_model(ToyLM(), primary)
    for parameter in model.parameters():
        parameter.requires_grad = False
    assert wrap_qat_lora_adapters(model, rank=2, alpha=2.0) == 1
    adapter = next(
        module for module in model.modules() if isinstance(module, QATLoRALinear)
    )
    with torch.no_grad():
        adapter.lora_b.copy_(torch.ones_like(adapter.lora_b) * 0.2)
    batch = {
        "input_ids": torch.tensor([[0, 1, 2, 3]]),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
    }

    hardware_teacher_only, _ = run_llm_qat.compute_multi_state_token_loss(
        model,
        batch,
        primary_config=primary,
        hardware_configs=(primary,),
        task_loss_weight=0.0,
        cvar_weight=0.0,
        cvar_tau=0.9,
        teacher_kl_weight=1.0,
        teacher_mode="base_full_precision",
    )
    combined, metrics = run_llm_qat.compute_multi_state_token_loss(
        model,
        batch,
        primary_config=primary,
        hardware_configs=(primary,),
        task_loss_weight=0.0,
        clean_quant_weight=1.0,
        cvar_weight=0.0,
        cvar_tau=0.9,
        teacher_kl_weight=1.0,
        teacher_mode="base_full_precision",
    )
    run_llm_qat.set_qat_lora_enabled(model, False)
    run_llm_qat.set_qat_config(model, run_llm_qat.full_precision_qat_config(primary))
    with torch.no_grad():
        base_logits = model(**batch).logits
    run_llm_qat.set_qat_lora_enabled(model, True)
    run_llm_qat.set_qat_config(model, run_llm_qat.clean_qat_config(primary))
    clean_logits = model(**batch).logits
    clean_kl = run_llm_qat.causal_teacher_kl(
        clean_logits, base_logits, batch["attention_mask"]
    )
    run_llm_qat.set_qat_config(model, primary)

    torch.testing.assert_close(combined, hardware_teacher_only + clean_kl)
    assert metrics["clean_quant_teacher_kl"] == pytest.approx(clean_kl.item())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_autocast_multi_state_loss_keeps_adapter_gradient_graph():
    class ToyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(5, 5, bias=False)

        def forward(self, input_ids, attention_mask=None):
            hidden = torch.nn.functional.one_hot(input_ids, num_classes=5).float()
            return SimpleNamespace(logits=self.proj(hidden))

    device = torch.device("cuda")
    primary = QATConfig(
        backend="aimc",
        aimc_datapath="generic_tile",
        input_bits=8,
        weight_bits=8,
        adc_bits=4,
        adc_mode="fixed",
        adc_clip=2.0,
        tile_rows=3,
        seed=11,
    )
    model = wrap_qat_model(ToyLM().to(device), primary)
    for parameter in model.parameters():
        parameter.requires_grad = False
    assert wrap_qat_lora_adapters(model, rank=2, alpha=2.0) == 1
    batch = {
        "input_ids": torch.tensor([[0, 1, 2, 3]], device=device),
        "attention_mask": torch.ones(1, 4, dtype=torch.long, device=device),
    }

    with run_llm_qat.autocast_context(device, torch.bfloat16):
        loss, _ = run_llm_qat.compute_multi_state_token_loss(
            model,
            batch,
            primary_config=primary,
            hardware_configs=(primary,),
            cvar_weight=0.2,
            cvar_tau=0.75,
        )

    assert loss.requires_grad
    loss.backward()
    adapter = next(
        module for module in model.modules() if isinstance(module, QATLoRALinear)
    )
    assert adapter.lora_b.grad is not None


def test_adapter_state_round_trip_restores_selected_checkpoint():
    model = wrap_qat_model(
        torch.nn.Sequential(torch.nn.Linear(4, 3, bias=False)),
        QATConfig(backend="fake"),
    )
    assert wrap_qat_lora_adapters(model, rank=2, alpha=2.0) == 1
    adapter = next(
        module for module in model.modules() if isinstance(module, QATLoRALinear)
    )
    with torch.no_grad():
        adapter.lora_b.fill_(1.0)
    selected = run_llm_qat.qat_lora_state_dict(model)
    with torch.no_grad():
        adapter.lora_b.fill_(2.0)

    run_llm_qat.load_qat_lora_state_dict(model, selected)

    assert torch.equal(adapter.lora_b, torch.ones_like(adapter.lora_b))
    assert all(tensor.device.type == "cpu" for tensor in selected.values())


def test_adapter_state_round_trip_restores_static_input_ranges():
    config = QATConfig(
        backend="fake",
        linear_input_granularity="static",
        raoq_a_shift=True,
    )
    model = wrap_qat_model(
        torch.nn.Sequential(torch.nn.Linear(4, 3, bias=False)), config
    )
    start_input_range_calibration(model, std_alpha=2.0)
    model(torch.tensor([[-1.0, 0.0, 1.0, 0.5]]))
    finish_input_range_calibration(model)
    assert wrap_qat_lora_adapters(model, rank=2, alpha=2.0) == 1
    selected = run_llm_qat.qat_lora_state_dict(model)

    replay = wrap_qat_model(
        torch.nn.Sequential(torch.nn.Linear(4, 3, bias=False)), config
    )
    assert wrap_qat_lora_adapters(replay, rank=2, alpha=2.0) == 1
    run_llm_qat.load_qat_lora_state_dict(replay, selected)

    assert any(name.endswith("_input_range") for name in selected)
    assert any(name.endswith("_raoq_a_shift_min") for name in selected)
    assert any(name.endswith("_raoq_a_shift_max") for name in selected)
    assert torch.equal(
        model[0].qat_layer._input_range, replay[0].qat_layer._input_range
    )
    assert torch.equal(
        model[0].qat_layer._raoq_a_shift_min,
        replay[0].qat_layer._raoq_a_shift_min,
    )
    assert torch.equal(
        model[0].qat_layer._raoq_a_shift_max,
        replay[0].qat_layer._raoq_a_shift_max,
    )


def test_adapter_state_round_trip_restores_smoothquant_mapping():
    config = QATConfig(
        backend="fake", linear_input_granularity="row", smoothquant_alpha=0.5
    )
    model = wrap_qat_model(
        torch.nn.Sequential(torch.nn.Linear(4, 3, bias=False)), config
    )
    start_smoothquant_calibration(model)
    model(torch.tensor([[10.0, 1.0, 0.1, 0.01]]))
    finish_smoothquant_calibration(model)
    assert wrap_qat_lora_adapters(model, rank=2, alpha=2.0) == 1
    selected = run_llm_qat.qat_lora_state_dict(model)

    replay = wrap_qat_model(
        torch.nn.Sequential(torch.nn.Linear(4, 3, bias=False)), config
    )
    assert wrap_qat_lora_adapters(replay, rank=2, alpha=2.0) == 1
    run_llm_qat.load_qat_lora_state_dict(replay, selected)

    assert any(name.endswith("_smoothquant_scale") for name in selected)
    assert torch.equal(
        model[0].qat_layer._smoothquant_scale,
        replay[0].qat_layer._smoothquant_scale,
    )
    assert bool(replay[0].qat_layer._smoothquant_ready.item())


def test_formal_llm_qat_rejects_token_limits():
    parser = run_llm_qat.build_argparser()
    args = parser.parse_args(["--formal-full-data", "--max-train-tokens", "4096"])

    with pytest.raises(ValueError, match="formal-full-data"):
        run_llm_qat.validate_data_protocol(args)


def test_llm_qat_defaults_to_per_row_linear_activation_quantization():
    args = run_llm_qat.build_argparser().parse_args([])

    config = run_llm_qat.build_qat_config(args)

    assert config.linear_input_granularity == "row"


def test_jia_bpbs_config_uses_unsigned_count_range_not_generic_signed_clip():
    args = run_llm_qat.build_argparser().parse_args(
        [
            "--aimc-datapath",
            "jia_bpbs",
            "--alpha",
            "0",
            "--bpbs-full-scale-rows",
            "63",
        ]
    )

    config = run_llm_qat.build_qat_config(args)

    assert config.adc_bits == 6
    assert config.bpbs_full_scale_rows == 63
    assert config.adc_clip is None
    assert config.adc_step is None
    assert run_llm_qat.adc_semantics(config) == "bpbs_unsigned_count"


def test_generic_config_records_signed_partial_sum_adc_semantics():
    args = run_llm_qat.build_argparser().parse_args([])

    config = run_llm_qat.build_qat_config(args)

    assert run_llm_qat.adc_semantics(config) == "generic_signed_partial_sum"


def test_generic_config_exposes_partial_sum_memory_budget():
    args = run_llm_qat.build_argparser().parse_args(
        ["--generic-max-partial-elements", "12345"]
    )

    config = run_llm_qat.build_qat_config(args)

    assert config.generic_max_partial_elements == 12345


def test_generic_mapped_adc_config_uses_static_input_and_normalized_bound():
    args = run_llm_qat.build_argparser().parse_args(
        [
            "--linear-input-granularity",
            "static",
            "--adc-range-model",
            "mapped",
            "--adc-clip",
            "12",
        ]
    )

    config = run_llm_qat.build_qat_config(args)

    assert config.adc_range_model == "mapped"
    assert config.linear_input_granularity == "static"
    assert config.adc_clip == 12.0
    assert run_llm_qat.adc_semantics(config) == "generic_mapped_partial_sum"


def test_generic_mapped_adc_rejects_dynamic_per_token_input_scale():
    args = run_llm_qat.build_argparser().parse_args(
        ["--adc-range-model", "mapped", "--linear-input-granularity", "row"]
    )

    with pytest.raises(ValueError, match="static input range"):
        run_llm_qat.build_qat_config(args)


def test_generic_config_exposes_static_weight_programming_noise():
    args = run_llm_qat.build_argparser().parse_args(
        [
            "--weight-programming-noise-std",
            "0.03",
            "--weight-programming-noise-granularity",
            "row_tile",
        ]
    )

    config = run_llm_qat.build_qat_config(args)

    assert config.weight_programming_noise_std == pytest.approx(0.03)
    assert config.weight_programming_noise_granularity == "row_tile"


def test_jia_config_rejects_nvm_weight_programming_noise():
    args = run_llm_qat.build_argparser().parse_args(
        [
            "--aimc-datapath",
            "jia_bpbs",
            "--alpha",
            "0",
            "--weight-programming-noise-std",
            "0.03",
        ]
    )

    with pytest.raises(ValueError, match="programming noise"):
        run_llm_qat.build_qat_config(args)


def test_generic_config_exposes_mapping_weight_outlier_clipping():
    args = run_llm_qat.build_argparser().parse_args(["--weight-clip-sigma", "2.5"])

    config = run_llm_qat.build_qat_config(args)

    assert config.weight_clip_sigma == pytest.approx(2.5)


def test_generic_config_exposes_smoothquant_outlier_mapping():
    args = run_llm_qat.build_argparser().parse_args(["--smoothquant-alpha", "0.5"])

    config = run_llm_qat.build_qat_config(args)

    assert config.smoothquant_alpha == pytest.approx(0.5)


def test_llm_qat_exposes_raoq_activation_shift_as_opt_in_baseline():
    args = run_llm_qat.build_argparser().parse_args(
        ["--raoq-a-shift", "--raoq-a-shift-layer-patterns", r"mlp\.down_proj$"]
    )

    config = run_llm_qat.build_qat_config(args)

    assert config.raoq_a_shift is True
    assert config.raoq_a_shift_patterns == (r"mlp\.down_proj$",)


def test_llm_qat_exposes_clean_teacher_kl_weight():
    args = run_llm_qat.build_argparser().parse_args(["--teacher-kl-weight", "0.75"])

    assert args.teacher_kl_weight == 0.75


def test_llm_qat_exposes_clean_quant_objective_weight():
    args = run_llm_qat.build_argparser().parse_args(["--clean-quant-weight", "0.5"])

    assert args.clean_quant_weight == 0.5


def test_llm_qat_defaults_teacher_to_original_full_precision_base():
    args = run_llm_qat.build_argparser().parse_args([])

    assert args.teacher_mode == "base_full_precision"
    assert args.teacher_temperature == 1.0
    assert args.task_loss_weight == 1.0


def test_llm_qat_exposes_range_reconstruction_weight():
    args = run_llm_qat.build_argparser().parse_args(
        ["--range-reconstruction-weight", "0.25"]
    )

    assert args.range_reconstruction_weight == 0.25


def test_ppl_control_deltas_decompose_hardware_to_base_gap():
    controls = run_llm_qat.ppl_control_deltas(
        hardware={"nll": 2.0, "ppl": 7.0},
        adapted_clean_quant={"nll": 1.8, "ppl": 6.0},
        adapted_full_precision={"nll": 1.7, "ppl": 5.5},
        base_full_precision={"nll": 1.9, "ppl": 6.5},
    )

    assert controls["adc_nll_delta"] == pytest.approx(0.2)
    assert controls["weight_activation_quant_nll_delta"] == pytest.approx(0.1)
    assert controls["adaptation_nll_delta"] == pytest.approx(-0.2)
    assert controls["baseline_nll_delta"] == pytest.approx(0.1)
    assert controls["adapted_full_precision_nll_delta"] == pytest.approx(0.3)
    assert controls["ppl_ratio"] == pytest.approx(7.0 / 6.5)
    assert controls["adc_ppl_ratio"] == pytest.approx(7.0 / 6.0)
    assert controls["adapted_full_precision_ppl_ratio"] == pytest.approx(7.0 / 5.5)
