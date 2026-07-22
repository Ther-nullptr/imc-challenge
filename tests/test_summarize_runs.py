import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import summarize_runs


def test_model_label_handles_torchvision_resnet50_identifier():
    assert summarize_runs.model_label("torchvision:resnet50:DEFAULT") == "ResNet-50"
