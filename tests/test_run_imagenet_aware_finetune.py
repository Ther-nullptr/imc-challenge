# ruff: noqa: E402
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_imagenet_aware_finetune


class _FakeImageProcessor:
    def __call__(self, *, images, return_tensors):
        assert return_tensors == "pt"
        return {"pixel_values": torch.tensor(images, dtype=torch.float32).unsqueeze(1)}


def test_data_loaders_preprocess_batches_before_the_training_loop():
    collator = run_imagenet_aware_finetune.ImageProcessorCollator(_FakeImageProcessor())
    dataset = [(1.0, 4, Path("one.jpg")), (2.0, 7, Path("two.jpg"))]

    train_loader, val_loader = run_imagenet_aware_finetune.make_data_loaders(
        train_dataset=dataset,
        val_dataset=dataset,
        batch_size=2,
        eval_batch_size=2,
        num_workers=0,
        prefetch_factor=4,
        pin_memory=False,
        seed=0,
        collate_fn=collator,
    )

    train_inputs, train_labels, train_paths = next(iter(train_loader))
    val_inputs, val_labels, val_paths = next(iter(val_loader))
    assert train_inputs["pixel_values"].shape == (2, 1)
    assert sorted(train_labels.tolist()) == [4, 7]
    assert sorted(train_paths) == ["one.jpg", "two.jpg"]
    assert val_inputs["pixel_values"].tolist() == [[1.0], [2.0]]
    assert val_labels.tolist() == [4, 7]
    assert val_paths == ["one.jpg", "two.jpg"]


def test_formal_full_data_rejects_subset_limits():
    parser = run_imagenet_aware_finetune.build_argparser()
    args = parser.parse_args(
        [
            "--formal-full-data",
            "--train-limit",
            "2048",
            "--val-limit",
            "none",
        ]
    )

    with pytest.raises(ValueError, match="subset"):
        run_imagenet_aware_finetune.validate_data_protocol(
            args,
            train_size=1_281_167,
            val_size=50_000,
        )


def test_formal_full_data_requires_complete_imagenet():
    parser = run_imagenet_aware_finetune.build_argparser()
    args = parser.parse_args(
        [
            "--formal-full-data",
            "--train-limit",
            "none",
            "--val-limit",
            "none",
        ]
    )

    with pytest.raises(ValueError, match="1,281,167"):
        run_imagenet_aware_finetune.validate_data_protocol(
            args,
            train_size=1_281_166,
            val_size=50_000,
        )

    assert (
        run_imagenet_aware_finetune.validate_data_protocol(
            args,
            train_size=1_281_167,
            val_size=50_000,
        )
        == "formal_full"
    )


def test_data_protocol_rejects_invalid_progressive_ramp_fraction():
    parser = run_imagenet_aware_finetune.build_argparser()
    args = parser.parse_args(["--progressive-ramp-fraction", "0"])

    with pytest.raises(ValueError, match="optimizer and loss"):
        run_imagenet_aware_finetune.validate_data_protocol(
            args,
            train_size=1_281_167,
            val_size=50_000,
        )


def test_formal_protocol_rejects_compensation_and_clean_mode():
    parser = run_imagenet_aware_finetune.build_argparser()
    common = [
        "--formal-full-data",
        "--train-limit",
        "none",
        "--val-limit",
        "none",
    ]

    compensated = parser.parse_args(common + ["--mode", "compensated"])
    with pytest.raises(ValueError, match="inverse compensation"):
        run_imagenet_aware_finetune.validate_data_protocol(
            compensated,
            train_size=1_281_167,
            val_size=50_000,
        )

    clean = parser.parse_args(common + ["--mode", "clean"])
    with pytest.raises(ValueError, match="nonlinearity-aware"):
        run_imagenet_aware_finetune.validate_data_protocol(
            clean,
            train_size=1_281_167,
            val_size=50_000,
        )


def test_progressive_alpha_ramps_early_then_holds_target():
    values = [
        run_imagenet_aware_finetune.scheduled_alpha(
            mode="progressive",
            target_alpha=0.2,
            global_step=step,
            total_steps=10,
            ramp_fraction=0.2,
        )
        for step in range(10)
    ]

    assert values[:3] == pytest.approx([0.1, 0.2, 0.2])
    assert values[-1] == pytest.approx(0.2)
    assert run_imagenet_aware_finetune.scheduled_alpha(
        mode="aware",
        target_alpha=0.2,
        global_step=0,
        total_steps=4,
        ramp_fraction=0.2,
    ) == pytest.approx(0.2)


def test_clean_teacher_is_only_available_from_pretrained_anchor():
    assert run_imagenet_aware_finetune.use_clean_teacher(
        init="pretrained", mode="progressive", consistency_weight=0.5
    )
    assert not run_imagenet_aware_finetune.use_clean_teacher(
        init="random", mode="progressive", consistency_weight=0.5
    )
    assert not run_imagenet_aware_finetune.use_clean_teacher(
        init="pretrained", mode="clean", consistency_weight=0.5
    )


def test_formal_coverage_requires_every_eligible_operator():
    with pytest.raises(ValueError, match="100%"):
        run_imagenet_aware_finetune.validate_formal_coverage(
            {
                "quantizable_modules": 10,
                "wrapped_modules": 9,
                "unwrapped_modules": 1,
                "wrapped_module_ratio": 0.9,
            },
            formal_full_data=True,
        )
