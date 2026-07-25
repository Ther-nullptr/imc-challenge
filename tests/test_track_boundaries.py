import csv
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


def test_formal_matrices_declare_full_data_and_repeated_seeds():
    for track in ("challenge", "paper"):
        matrix = _load_json(f"configs/{track}/vision_formal.json")
        base = matrix["base"]
        axes = matrix["axes"]

        assert isinstance(base, dict)
        assert isinstance(axes, dict)
        assert matrix["evidence_stage"] == "formal"
        assert base["train_limit"] is None
        assert base["val_limit"] is None
        assert base["formal_full_data"] is True
        assert len(axes["software_seed"]) >= 3
        assert len(axes["hardware_seed"]) >= 5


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
    assert "generic tiled" in paper_readme
    assert "raoq" in paper_readme
    assert "cnn" in challenge_readme
    assert "vit" in challenge_readme
    assert "distribution" in challenge_readme
