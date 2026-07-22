import sys
from pathlib import Path
import math
import pytest
import torch
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_llm_ppl


class RecordingTokenizer:
    def __init__(self):
        self.kwargs = None

    def __call__(self, text, **kwargs):
        self.kwargs = kwargs
        return {"input_ids": text}


class ZeroLogitModel(torch.nn.Module):
    def forward(self, input_ids):
        batch, sequence = input_ids.shape
        return SimpleNamespace(logits=torch.zeros(batch, sequence, 16))


def test_tokenize_text_uses_truncation_for_positive_max_tokens():
    tokenizer = RecordingTokenizer()

    run_llm_ppl.tokenize_text(tokenizer, "abc", max_tokens=128)

    assert tokenizer.kwargs["truncation"] is True
    assert tokenizer.kwargs["max_length"] == 128
    assert tokenizer.kwargs["verbose"] is False


def test_tokenize_text_disables_truncation_for_nonpositive_max_tokens():
    tokenizer = RecordingTokenizer()

    run_llm_ppl.tokenize_text(tokenizer, "abc", max_tokens=0)

    assert "truncation" not in tokenizer.kwargs
    assert "max_length" not in tokenizer.kwargs
    assert tokenizer.kwargs["verbose"] is False


def test_parse_patterns_splits_and_drops_empty_values():
    assert run_llm_ppl.parse_patterns(" lm_head, model.layers.0,, ") == [
        "lm_head",
        "model.layers.0",
    ]


def test_build_aimc_config_exposes_granularity_and_channel_axis():
    parser = run_llm_ppl.build_argparser()
    args = parser.parse_args(["--cubic-granularity", "channel", "--channel-axis", "-1"])

    cfg = run_llm_ppl.build_aimc_config(args)

    assert cfg.granularity == "channel"
    assert cfg.channel_axis == -1


def test_build_qat_config_exposes_jia_bpbs_llm_path():
    parser = run_llm_ppl.build_argparser()
    args = parser.parse_args(
        [
            "--aimc-datapath",
            "jia_bpbs",
            "--alpha",
            "0",
            "--weight-bits",
            "6",
            "--adc-bits",
            "6",
            "--adc-clip",
            "4",
            "--tile-rows",
            "64",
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

    cfg = run_llm_ppl.build_qat_config(args)

    assert cfg.aimc_datapath == "jia_bpbs"
    assert cfg.input_bits == args.activation_bits
    assert cfg.weight_bits == 6
    assert cfg.adc_bits == 6
    assert cfg.tile_rows == 64
    assert cfg.bpbs_full_scale_rows == 64
    assert cfg.adc_read_noise_std_lsb == 0.68
    assert cfg.adc_gain_mismatch_std == 0.01
    assert cfg.adc_offset_mismatch_std_lsb == 0.2
    assert cfg.adc_inl_std_lsb == 0.5
    assert cfg.adc_clip is None
    assert cfg.adc_step is None
    assert run_llm_ppl.adc_semantics(cfg) == "bpbs_unsigned_count"


def test_llm_ppl_defaults_to_per_row_linear_activation_quantization():
    args = run_llm_ppl.build_argparser().parse_args([])

    config = run_llm_ppl.build_qat_config(args)

    assert config.linear_input_granularity == "row"


def test_llm_ppl_generic_config_records_signed_partial_sum_adc_semantics():
    args = run_llm_ppl.build_argparser().parse_args(
        ["--aimc-datapath", "generic_tile", "--alpha", "0"]
    )

    config = run_llm_ppl.build_qat_config(args)

    assert run_llm_ppl.adc_semantics(config) == "generic_signed_partial_sum"


def test_llm_ppl_defaults_to_bfloat16_on_cuda_and_float32_on_cpu():
    args = run_llm_ppl.build_argparser().parse_args([])

    assert args.model_dtype == "bfloat16"
    assert (
        run_llm_ppl.resolve_dtype(args.model_dtype, torch.device("cuda"))
        == torch.bfloat16
    )
    assert (
        run_llm_ppl.resolve_dtype(args.model_dtype, torch.device("cpu"))
        == torch.float32
    )


def test_llm_ppl_exposes_raoq_activation_shift_as_opt_in_baseline():
    args = run_llm_ppl.build_argparser().parse_args(
        ["--raoq-a-shift", "--raoq-a-shift-layer-patterns", r"mlp\.down_proj$"]
    )

    config = run_llm_ppl.build_qat_config(args)

    assert config.raoq_a_shift is True
    assert config.raoq_a_shift_patterns == (r"mlp\.down_proj$",)


def test_summarize_chunks_marks_divergence_without_hiding_finite_diagnostics():
    chunks = [
        {
            "chunk_index": 0,
            "tokens": 10,
            "nll_sum": 20.0,
            "avg_nll": 2.0,
            "is_finite": True,
        },
        {
            "chunk_index": 1,
            "tokens": 10,
            "nll_sum": float("nan"),
            "avg_nll": float("nan"),
            "is_finite": False,
        },
    ]

    metrics = run_llm_ppl.summarize_chunks(
        chunks, trim_fraction=0.0, outlier_iqr_multiplier=3.0
    )

    assert metrics["eval_status"] == "diverged"
    assert metrics["nonfinite_chunk_count"] == 1
    assert math.isnan(metrics["ppl"])
    assert metrics["finite_ppl"] == run_llm_ppl.safe_ppl(2.0)


def test_summarize_chunks_reports_trimmed_and_iqr_outliers():
    chunks = [
        {
            "chunk_index": 0,
            "tokens": 10,
            "nll_sum": 10.0,
            "avg_nll": 1.0,
            "is_finite": True,
        },
        {
            "chunk_index": 1,
            "tokens": 10,
            "nll_sum": 11.0,
            "avg_nll": 1.1,
            "is_finite": True,
        },
        {
            "chunk_index": 2,
            "tokens": 10,
            "nll_sum": 12.0,
            "avg_nll": 1.2,
            "is_finite": True,
        },
        {
            "chunk_index": 3,
            "tokens": 10,
            "nll_sum": 130.0,
            "avg_nll": 13.0,
            "is_finite": True,
        },
    ]

    metrics = run_llm_ppl.summarize_chunks(
        chunks, trim_fraction=0.25, outlier_iqr_multiplier=1.0
    )

    assert metrics["eval_status"] == "ok"
    assert metrics["outlier_chunk_count"] == 1
    assert chunks[-1]["is_outlier"] is True
    assert chunks[-1]["is_trimmed_out"] is True
    assert metrics["trimmed_chunk_count"] == 3
    assert metrics["trimmed_nll"] < metrics["nll"]


def test_perplexity_counts_every_next_token_once_across_chunks():
    input_ids = torch.arange(10).unsqueeze(0)

    metrics, chunks = run_llm_ppl.perplexity(
        ZeroLogitModel(), input_ids, chunk_size=4, trim_fraction=0.0
    )

    assert metrics["tokens"] == input_ids.numel() - 1
    assert sum(int(chunk["tokens"]) for chunk in chunks) == input_ids.numel() - 1
    assert [chunk["start"] for chunk in chunks] == [0, 3, 6]


def test_formal_full_data_rejects_llm_token_truncation():
    parser = run_llm_ppl.build_argparser()
    args = parser.parse_args(["--formal-full-data", "--max-tokens", "512"])

    with pytest.raises(ValueError, match="formal-full-data"):
        run_llm_ppl.validate_data_protocol(args)
