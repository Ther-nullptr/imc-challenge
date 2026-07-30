import csv
import re
from pathlib import Path

from imc_challenge.experiment_matrix import expand_matrix, load_matrix


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_CLAIM_FIELDS = {
    "claim_id",
    "section",
    "claim",
    "evidence",
    "status",
    "reviewer_risk",
}


def _load_json(relative_path: str) -> dict[str, object]:
    return load_matrix(ROOT / relative_path)


def _load_claims(relative_path: str) -> tuple[list[str], list[dict[str, str]]]:
    with (ROOT / relative_path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def test_challenge_and_paper_use_distinct_result_roots():
    challenge = _load_json("configs/challenge/vision_pilot.json")
    paper = _load_json("configs/paper/vision_pilot.json")

    assert challenge["track"] == "challenge"
    assert paper["track"] == "paper"
    assert challenge["results_root"] == "results/challenge"
    assert paper["results_root"] == "results/paper"


def test_paper_scope_excludes_noncore_instances():
    matrix = _load_json("configs/paper/vision_pilot.json")
    base = matrix["base"]
    rows = expand_matrix(matrix)

    assert isinstance(base, dict)
    assert base["aimc_datapath"] == "generic_tile"
    assert base["backend"] == "aimc"
    assert "llm" not in str(base["task"]).lower()
    assert base["adc_mode"] == "fixed"
    assert base["compensate"] is False
    assert base["protect_layer_patterns"] is None
    assert {row["aimc_datapath"] for row in rows} == {"generic_tile"}
    assert all(row["backend"] != "dimc" for row in rows)
    assert all("llm" not in str(row["task"]).lower() for row in rows)


def test_paper_formal_matrix_declares_full_data_and_one_seed():
    matrix = _load_json("configs/paper/vision_formal.json")
    base = matrix["base"]
    axes = matrix["axes"]

    assert isinstance(base, dict)
    assert isinstance(axes, dict)
    assert matrix["evidence_stage"] == "formal"
    assert base["train_limit"] is None
    assert base["val_limit"] is None
    assert base["formal_full_data"] is True
    assert set(axes["software_seed"]) == {0}
    assert "hardware_seed" not in axes


def test_paper_formal_matrix_focuses_one_seed_on_one_cnn_vit_pair():
    matrix = _load_json("configs/paper/vision_formal.json")
    rows = expand_matrix(matrix)
    groups: dict[tuple[str, str], set[int]] = {}
    for row in rows:
        groups.setdefault(
            (str(row["model_id"]), str(row["method_id"])),
            set(),
        ).add(int(row["software_seed"]))

    assert matrix["script"] == "scripts/run_formal_imagenet_case.py"
    assert len(rows) == 8
    assert {model for model, _method in groups} == {
        "resnet18",
        "deit_small",
    }
    assert {method for _model, method in groups} == {
        "layer_output_qat",
        "vanilla_graph_qat",
        "raoq_g",
        "gec_qat",
    }
    assert all(seeds == {0} for seeds in groups.values())
    assert all("hardware_seed" not in row for row in rows)
    assert all(row["train_limit"] is None for row in rows)
    assert all(row["val_limit"] is None for row in rows)


def test_challenge_protocol_is_focused_single_seed_full_data():
    cubic = _load_json("configs/challenge/cubic_full.json")
    training = _load_json("configs/challenge/nonlinearity_aware_full.json")

    assert cubic["script"] == "scripts/run_imagenet_sensitivity.py"
    assert cubic["data"]["formal_full_data"] is True
    assert cubic["data"]["validation_samples"] == 50_000
    assert cubic["measurement"]["software_seed"] == 0
    assert cubic["measurement"]["max_drift_layers"] is None
    assert cubic["nonlinearity"]["alphas"] == [0.0, 0.1, 0.2]
    assert cubic["nonlinearity"]["compensate"] is False
    assert {model["model_id"] for model in cubic["models"]} == {
        "resnet18",
        "deit_small",
    }

    assert training["script"] == "scripts/run_imagenet_aware_finetune.py"
    assert training["data"]["formal_full_data"] is True
    assert training["data"]["training_samples"] == 1_281_167
    assert training["data"]["validation_samples"] == 50_000
    assert training["method"]["mode"] == "aware"
    assert training["method"]["target_alpha"] == 0.1
    assert "progressive_ramp_fraction" not in training["method"]
    assert training["method"]["training_module_mode_by_initialization"] == {
        "pretrained": "eval",
        "random": "train",
    }
    assert training["method"]["compensate"] is False
    assert training["measurement"]["software_seed"] == 0
    assert training["measurement"]["required_wrapped_operator_ratio"] == 1.0
    assert training["runtime"] == {"num_workers": 16, "prefetch_factor": 4}
    assert set(training["initializations"]) == {"pretrained", "random"}
    assert {model["model_id"] for model in training["models"]} == {
        "resnet18",
        "deit_small",
    }


def test_challenge_distribution_matrix_profiles_all_four_full_training_sets():
    matrix = _load_json("configs/challenge/distribution_formal.json")
    rows = expand_matrix(matrix)

    assert matrix["script"] == "scripts/profile_imagenet_distributions.py"
    assert len(rows) == 4
    assert {str(row["model_id"]) for row in rows} == {
        "resnet50",
        "deit_small",
        "resnet18",
        "swin_tiny",
    }
    assert all(row["formal_full_data"] is True for row in rows)
    assert all(row["calibration_limit"] is None for row in rows)
    assert all(row["train_root"] == "/data/ImageNet/train" for row in rows)
    assert all(row["train_label_file"] == "/data/ImageNet/train.txt" for row in rows)


def test_claim_matrices_have_unique_ids_and_required_fields():
    for relative_path in (
        "challenge/claim_evidence_matrix.csv",
        "paper/claim_evidence_matrix.csv",
    ):
        fields, rows = _load_claims(relative_path)
        claim_ids = [row["claim_id"] for row in rows]

        assert REQUIRED_CLAIM_FIELDS.issubset(fields)
        assert claim_ids
        assert all(claim_ids)
        assert len(claim_ids) == len(set(claim_ids))


def test_root_front_door_declares_evidence_isolation():
    root_readme = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    paper_readme = (ROOT / "paper/README.md").read_text(encoding="utf-8").lower()
    challenge_readme = (
        (ROOT / "challenge/README.md").read_text(encoding="utf-8").lower()
    )

    assert "results/challenge" in root_readme
    assert "results/paper" in root_readme
    assert "historical" in root_readme
    assert "competition report" in root_readme
    assert "aaai" not in root_readme
    assert "generic tiled" in paper_readme
    assert "raoq" in paper_readme
    assert "cnn" in challenge_readme
    assert "vit" in challenge_readme
    assert "distribution" in challenge_readme
    assert "single software seed" in challenge_readme
    assert "1,281,167" in challenge_readme
    assert "50,000" in challenge_readme
    assert "statistical significance" in challenge_readme
    assert not any(
        token in challenge_readme
        for token in (
            "84 source runs",
            "three software seeds",
            "protected layer",
            "inverse compensation",
            "llm",
            "aaai",
        )
    )


def _paper_section_text() -> dict[str, str]:
    return {
        path.stem: path.read_text(encoding="utf-8")
        for path in sorted((ROOT / "paper" / "sections").glob("*.tex"))
    }


def test_manuscript_is_narrowed_to_generic_graph_exact_vision_qat():
    sections = _paper_section_text()
    source = "\n".join(sections.values())
    forbidden = re.compile(
        r"\b(?:bpbs|tinyllama|perplexity|ppl|dimc|cvar)\b|jia-style",
        re.IGNORECASE,
    )

    assert "generic tiled" in sections["abstract"].lower()
    assert "Graph-Exact Constrained QAT" in sections["abstract"]
    assert "GEC-QAT" in sections["method"]
    assert "GEM-QAT" not in source
    assert "nearest conversion" in sections["problem"]
    assert r"\lambda_j^{k+1}" in sections["method"]
    assert r"\Pr(\hat y_G\neq y)" in sections["analysis"]
    assert r"\label{eq:baseline-error-bound}" in sections["analysis"]
    assert r"\sum_t Q_{\mathrm{ADC}}" in sections["analysis"]
    assert forbidden.search(source) is None
    assert "raoq" in source.lower()
    assert re.search(r"RAOQ.{0,80}(prior|baseline)", source, re.IGNORECASE)


def test_manuscript_does_not_promote_pending_full_data_results():
    sections = _paper_section_text()
    abstract = sections["abstract"].lower()
    experiments = sections["experiments"].lower()

    assert "pending" in abstract
    assert "1,281,167" in experiments
    assert "50,000" in experiments
    assert "pilot" in experiments
    assert re.search(r"pilot.{0,120}(cannot|does not|excluded)", experiments, re.DOTALL)
    assert "reaches the full-precision baseline" not in abstract


def test_manuscript_declares_focused_single_seed_protocol():
    sections = _paper_section_text()
    source = "\n".join(sections.values()).lower()
    experiments = sections["experiments"].lower()

    assert "single predeclared software seed" in experiments
    assert "resnet-18" in experiments
    assert "deit-small" in experiments
    assert "cross-seed" in source
    assert "statistical significance" in source
    assert "48 full-data" not in source
    assert "three software seeds" not in source
    assert "two cnns and two vision transformers" not in source


def test_paper_claim_matrix_contains_only_core_generic_vision_claims():
    _fields, rows = _load_claims("paper/claim_evidence_matrix.csv")
    rendered = "\n".join(
        " ".join(str(value) for value in row.values()) for row in rows
    ).lower()

    assert len(rows) <= 12
    assert "raoq-g" in rendered
    assert "full-data" in rendered
    assert not any(
        token in rendered
        for token in ("tinyllama", "llm", "bpbs", "dimc", "perplexity")
    )
