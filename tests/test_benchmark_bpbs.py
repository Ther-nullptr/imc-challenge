import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_bpbs


def test_bpbs_benchmark_declares_case_study_and_counterfactual_adc_semantics():
    args = benchmark_bpbs.build_argparser().parse_args([])

    context = benchmark_bpbs.benchmark_context(args)

    assert args.tile_rows == 63
    assert args.full_scale_rows == 63
    assert context["hardware_instance"] == "jia_bpbs"
    assert context["adc_semantics"] == "bpbs_unsigned_count"
    assert context["benchmark_scope"] == "operator_forward_only"
    assert context["prototype_physical_adc_bits"] == 8
    assert context["counterfactual_low_bit_adc"] is True
    assert context["exact_count_codebook"] is True
