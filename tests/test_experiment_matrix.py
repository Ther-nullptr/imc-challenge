import json

import pytest

from imc_challenge.experiment_matrix import (
    canonical_json,
    deterministic_run_key,
    expand_matrix,
    load_matrix,
    validate_row,
)


def test_canonical_json_is_order_independent_and_strict():
    assert canonical_json({"b": 2, "a": [1, 3]}) == canonical_json(
        {"a": [1, 3], "b": 2}
    )
    with pytest.raises(ValueError):
        canonical_json({"invalid": float("nan")})


def test_expand_matrix_is_deterministic_and_preserves_value_order():
    matrix = {
        "schema_version": 1,
        "matrix_id": "unit",
        "track": "paper",
        "results_root": "results/paper",
        "evidence_stage": "pilot",
        "evidence_scope": "diagnostic",
        "script": "run.py",
        "base": {
            "task": "vision",
            "backend": "aimc",
            "aimc_datapath": "generic_tile",
            "adc_mode": "fixed",
            "compensate": False,
            "protect_layer_patterns": None,
        },
        "axes": {
            "model_id": ["resnet50", "deit_small"],
            "adc_bits": [6, 8],
        },
    }

    first = expand_matrix(matrix)
    second = expand_matrix(matrix)

    assert first == second
    assert [(row["adc_bits"], row["model_id"]) for row in first] == [
        (6, "resnet50"),
        (6, "deit_small"),
        (8, "resnet50"),
        (8, "deit_small"),
    ]
    assert len({row["run_key"] for row in first}) == 4
    assert all(len(row["run_key"]) == 16 for row in first)


def test_mapping_axis_values_override_base_and_record_selection():
    matrix = {
        "schema_version": 1,
        "matrix_id": "mapping-axis",
        "track": "challenge",
        "results_root": "results/challenge",
        "evidence_stage": "pilot",
        "evidence_scope": "diagnostic",
        "script": "run.py",
        "base": {"task": "vision", "backend": "aimc"},
        "axes": {
            "perturbation": [
                {"perturbation_id": "adc", "adc_bits": 6},
                {
                    "perturbation_id": "bit_flip",
                    "backend": "dimc",
                    "bit_flip_prob": 0.001,
                },
            ]
        },
    }

    rows = expand_matrix(matrix)

    assert rows[0]["backend"] == "aimc"
    assert rows[0]["perturbation_id"] == "adc"
    assert rows[1]["backend"] == "dimc"
    assert rows[1]["axis_values"]["perturbation"]["perturbation_id"] == "bit_flip"


def test_run_key_ignores_existing_run_key():
    row = {"track": "paper", "model_id": "resnet50", "adc_bits": 6}
    key = deterministic_run_key(row)

    assert deterministic_run_key(row | {"run_key": "stale"}) == key


def test_paper_guard_rejects_mixed_adc_and_bypass():
    common = {
        "track": "paper",
        "task": "vision",
        "backend": "aimc",
        "aimc_datapath": "generic_tile",
        "adc_mode": "fixed",
        "compensate": False,
        "protect_layer_patterns": None,
    }

    with pytest.raises(ValueError, match="uniform ADC"):
        validate_row(common | {"adc_bits_by_layer": {"layer": 8}})
    with pytest.raises(ValueError, match="protected"):
        validate_row(common | {"protect_layer_patterns": "block.0"})
    with pytest.raises(ValueError, match="generic tiled"):
        validate_row(common | {"aimc_datapath": "jia_bpbs"})
    with pytest.raises(ValueError, match="DIMC"):
        validate_row(common | {"backend": "dimc"})


def test_formal_vision_guard_requires_full_data_fixed_range_and_coverage():
    common = {
        "track": "paper",
        "task": "imagenet_graph_exact_qat",
        "backend": "aimc",
        "aimc_datapath": "generic_tile",
        "evidence_stage": "formal",
        "evidence_scope": "formal_candidate",
        "train_limit": None,
        "val_limit": None,
        "formal_full_data": True,
        "adc_mode": "fixed",
        "adc_bits": 6,
        "compensate": False,
        "protect_layer_patterns": None,
        "required_mapped_mac_coverage": 1.0,
        "software_seed_count": 1,
        "hardware_seed_count": 1,
        "seed_invariant_hardware": True,
    }

    validate_row(common)
    with pytest.raises(ValueError, match="complete training"):
        validate_row(common | {"train_limit": 2048})
    with pytest.raises(ValueError, match="complete validation"):
        validate_row(common | {"val_limit": 2048})
    with pytest.raises(ValueError, match="fixed ADC range"):
        validate_row(common | {"adc_mode": "dynamic"})
    with pytest.raises(ValueError, match="MAC coverage"):
        validate_row(common | {"required_mapped_mac_coverage": None})
    with pytest.raises(ValueError, match="at least one software seed"):
        validate_row(common | {"software_seed_count": 0})


def test_formal_matrix_counts_checkpoint_reevaluation_seeds_without_expanding_them():
    matrix = {
        "schema_version": 1,
        "matrix_id": "formal-seed-contract",
        "track": "paper",
        "results_root": "results/paper",
        "evidence_stage": "formal",
        "evidence_scope": "formal_candidate",
        "script": "run.py",
        "base": {
            "task": "imagenet_graph_exact_qat",
            "backend": "aimc",
            "aimc_datapath": "generic_tile",
            "adc_mode": "fixed",
            "adc_bits": 6,
            "compensate": False,
            "protect_layer_patterns": None,
            "train_limit": None,
            "val_limit": None,
            "formal_full_data": True,
            "required_mapped_mac_coverage": 1.0,
            "hardware_evaluation_seeds": [101],
            "seed_invariant_hardware": True,
        },
        "axes": {"software_seed": [0]},
    }

    rows = expand_matrix(matrix)

    assert len(rows) == 1
    assert rows[0]["software_seed"] == 0
    assert all(row["hardware_seed_count"] == 1 for row in rows)
    assert all("hardware_seed" not in row for row in rows)


def test_mapping_axis_recomputes_profile_specific_hardware_seed_count():
    matrix = {
        "schema_version": 1,
        "matrix_id": "profile-seed-contract",
        "track": "challenge",
        "results_root": "results/challenge",
        "evidence_stage": "formal",
        "evidence_scope": "formal_candidate",
        "script": "run.py",
        "base": {
            "task": "imagenet_noise_sensitivity",
            "backend": "aimc",
            "adc_mode": "fixed",
            "train_limit": None,
            "val_limit": None,
            "formal_full_data": True,
            "required_mapped_mac_coverage": 1.0,
            "hardware_evaluation_seeds": [101, 102, 103, 104, 105],
            "seed_invariant_hardware": False,
        },
        "axes": {
            "protocol": [
                {
                    "perturbation_id": "ideal_adc",
                    "hardware_evaluation_seeds": [101],
                    "seed_invariant_hardware": True,
                },
                {
                    "perturbation_id": "adc_code_noise",
                    "hardware_evaluation_seeds": [101, 102, 103, 104, 105],
                    "seed_invariant_hardware": False,
                },
            ],
            "software_seed": [0, 1, 2],
        },
    }

    rows = expand_matrix(matrix)

    by_profile = {
        str(row["perturbation_id"]): int(row["hardware_seed_count"]) for row in rows
    }
    assert by_profile == {"ideal_adc": 1, "adc_code_noise": 5}


def test_formal_seed_contract_distinguishes_deterministic_and_stochastic_hardware():
    common = {
        "track": "challenge",
        "task": "imagenet_noise_sensitivity",
        "backend": "aimc",
        "evidence_stage": "formal",
        "train_limit": None,
        "val_limit": None,
        "formal_full_data": True,
        "adc_mode": "fixed",
        "required_mapped_mac_coverage": 1.0,
        "software_seed_count": 3,
    }

    validate_row(common | {"seed_invariant_hardware": True, "hardware_seed_count": 1})
    validate_row(common | {"seed_invariant_hardware": False, "hardware_seed_count": 5})
    with pytest.raises(ValueError, match="exactly one"):
        validate_row(
            common | {"seed_invariant_hardware": True, "hardware_seed_count": 5}
        )
    with pytest.raises(ValueError, match="five hardware seeds"):
        validate_row(
            common | {"seed_invariant_hardware": False, "hardware_seed_count": 1}
        )


def test_challenge_adaptive_diagnostics_are_scoped():
    common = {
        "track": "challenge",
        "task": "vision",
        "backend": "aimc",
        "evidence_stage": "pilot",
    }

    validate_row(
        common
        | {
            "evidence_scope": "diagnostic",
            "protect_layer_patterns": "head",
        }
    )
    with pytest.raises(ValueError, match="diagnostic"):
        validate_row(
            common
            | {
                "evidence_scope": "formal_candidate",
                "protect_layer_patterns": "head",
            }
        )


def test_load_matrix_rejects_non_object_json(tmp_path):
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps(["not", "an", "object"]), encoding="utf-8")

    with pytest.raises(ValueError, match="JSON object"):
        load_matrix(path)
