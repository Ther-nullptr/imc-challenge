import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_challenge_report_figures as figures  # noqa: E402


def test_cubic_compression_index_matches_relative_error_factor():
    assert figures.cubic_compression_index(absmax=10.0, q99_9_abs=5.0) == pytest.approx(
        0.75
    )
    assert figures.cubic_compression_index(absmax=10.0, q99_9_abs=10.0) == 0.0

    with pytest.raises(ValueError, match="absmax"):
        figures.cubic_compression_index(absmax=0.0, q99_9_abs=0.0)


def test_drift_groups_capture_the_two_observed_hotspot_types():
    assert figures.drift_group("ResNet-18", "classifier.1") == "Classifier"
    assert figures.drift_group("DeiT-Small", "vit.layers.8.mlp.fc1") == "MLP fc1"
    assert (
        figures.drift_group("DeiT-Small", "vit.layers.8.attention.k_proj")
        == "Attention Q/K/V"
    )
