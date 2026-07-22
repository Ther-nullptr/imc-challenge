from pathlib import Path

from PIL import Image

from imc_challenge.datasets import ImageNetTxtDataset, select_subset


def _write_image(path: Path, color: tuple[int, int, int]) -> None:
    Image.new("RGB", (8, 8), color=color).save(path)


def test_imagenet_txt_dataset_reads_relative_paths(tmp_path):
    image_dir = tmp_path / "val"
    image_dir.mkdir()
    _write_image(image_dir / "a.JPEG", (255, 0, 0))
    label_file = tmp_path / "val.txt"
    label_file.write_text("a.JPEG 7\n", encoding="utf-8")

    dataset = ImageNetTxtDataset(image_dir, label_file)
    image, label, path = dataset[0]

    assert image.size == (8, 8)
    assert label == 7
    assert path.name == "a.JPEG"


def test_select_subset_is_seeded_and_preserves_paths(tmp_path):
    image_dir = tmp_path / "val"
    image_dir.mkdir()
    for idx in range(4):
        _write_image(image_dir / f"{idx}.JPEG", (idx, idx, idx))
    label_file = tmp_path / "val.txt"
    label_file.write_text("\n".join(f"{idx}.JPEG {idx}" for idx in range(4)), encoding="utf-8")
    dataset = ImageNetTxtDataset(image_dir, label_file)

    subset_a = select_subset(dataset, limit=2, seed=11)
    subset_b = select_subset(dataset, limit=2, seed=11)

    assert [item[2] for item in subset_a] == [item[2] for item in subset_b]
    assert len(subset_a) == 2
