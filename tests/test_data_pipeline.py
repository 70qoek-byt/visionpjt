import csv

from PIL import Image

import numpy as np

from scripts.prepare_data import build_group_splits, validate_dataset, write_artifacts
from scripts.train_model import collect_misclassified


def make_dataset(root, group_count: int = 4) -> None:
    for group_index in range(1, group_count + 1):
        group_dir = root / f"kos{group_index:02}"
        group_dir.mkdir(parents=True)
        for sample_index, label in enumerate((0, 1)):
            image = Image.new("RGB", (40, 80), (80 + sample_index * 30, 100, 120))
            image.save(group_dir / f"Part{sample_index}.jpg")
            mask = Image.new("L", (12, 12), 0)
            if label:
                mask.putpixel((3, 5), 1)
            mask.save(group_dir / f"Part{sample_index}_label.bmp")


def test_dataset_pairs_labels_and_group_splits_are_reproducible(tmp_path) -> None:
    data_root = tmp_path / "KolektorSDD"
    make_dataset(data_root)
    rows = validate_dataset(data_root)

    first = build_group_splits(rows, seed=7)
    second = build_group_splits(rows, seed=7)

    assert len(rows) == 8
    assert {row["label"] for row in rows} == {0, 1}
    assert first == second
    group_sets = [set(split["groups"]) for split in first["splits"].values()]
    assert not (group_sets[0] & group_sets[1] or group_sets[0] & group_sets[2] or group_sets[1] & group_sets[2])
    assert set.union(*group_sets) == {f"kos{index:02}" for index in range(1, 5)}
    assert all(set(split["class_counts"]) == {0, 1} for split in first["splits"].values())

    output_dir = tmp_path / "generated"
    write_artifacts(rows, first, output_dir, force=False)
    with (output_dir / "labels.csv").open(newline="", encoding="utf-8-sig") as file:
        saved_rows = list(csv.DictReader(file))
    assert len(saved_rows) == len(rows)


def test_orphan_image_stops_data_preparation(tmp_path) -> None:
    data_root = tmp_path / "KolektorSDD" / "kos01"
    data_root.mkdir(parents=True)
    Image.new("RGB", (20, 40)).save(data_root / "orphan.jpg")

    try:
        validate_dataset(data_root.parent)
    except ValueError as exc:
        assert "마스크가 없습니다" in str(exc)
    else:
        raise AssertionError("an image without a mask must be rejected")


def test_test_mistakes_are_recorded_with_group_and_labels() -> None:
    rows = {
        "data/KolektorSDD/kos01/Part1.jpg": {"group": "kos01"},
        "data/KolektorSDD/kos02/Part1.jpg": {"group": "kos02"},
        "data/KolektorSDD/kos03/Part1.jpg": {"group": "kos03"},
    }

    mistakes = collect_misclassified(
        list(rows),
        rows,
        np.asarray([1, 0, 1]),
        np.asarray([0.6, 0.8, 0.2]),
        threshold=0.5,
    )

    assert mistakes == [
        {
            "image_path": "data/KolektorSDD/kos02/Part1.jpg",
            "group": "kos02",
            "actual_label": "normal",
            "predicted_label": "defect",
            "model_score": 0.8,
            "threshold": 0.5,
        },
        {
            "image_path": "data/KolektorSDD/kos03/Part1.jpg",
            "group": "kos03",
            "actual_label": "defect",
            "predicted_label": "normal",
            "model_score": 0.2,
            "threshold": 0.5,
        },
    ]
