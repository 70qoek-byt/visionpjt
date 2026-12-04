from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from vision_app.preprocessing import mask_label

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "KolektorSDD"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts"
GROUP_PATTERN = re.compile(r"kos\d{2}", re.IGNORECASE)


def portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def validate_dataset(data_root: Path) -> list[dict[str, Any]]:
    if not data_root.is_dir():
        raise FileNotFoundError(f"데이터 폴더를 찾을 수 없습니다: {data_root}")

    files = [path for path in data_root.rglob("*") if path.is_file()]
    image_paths = sorted(
        (path for path in files if path.suffix.lower() == ".jpg"),
        key=lambda path: path.as_posix().casefold(),
    )
    mask_paths = sorted(
        (
            path
            for path in files
            if path.suffix.lower() == ".bmp" and path.stem.casefold().endswith("_label")
        ),
        key=lambda path: path.as_posix().casefold(),
    )
    errors: list[str] = []
    image_by_key: dict[tuple[str, str], list[Path]] = defaultdict(list)
    mask_by_key: dict[tuple[str, str], list[Path]] = defaultdict(list)

    for path in image_paths:
        group = path.parent.name
        if GROUP_PATTERN.fullmatch(group) is None:
            errors.append(f"그룹 폴더 이름이 kosXX 형식이 아닙니다: {path}")
        key = (path.parent.as_posix().casefold(), path.stem.casefold())
        image_by_key[key].append(path)
    for path in mask_paths:
        group = path.parent.name
        if GROUP_PATTERN.fullmatch(group) is None:
            errors.append(f"그룹 폴더 이름이 kosXX 형식이 아닙니다: {path}")
        stem = path.stem[: -len("_label")]
        key = (path.parent.as_posix().casefold(), stem.casefold())
        mask_by_key[key].append(path)

    for key, paths in image_by_key.items():
        if len(paths) > 1:
            errors.append(f"중복 이미지 쌍 키 {key}: {paths}")
    for key, paths in mask_by_key.items():
        if len(paths) > 1:
            errors.append(f"중복 마스크 쌍 키 {key}: {paths}")
    for key in sorted(image_by_key.keys() - mask_by_key.keys()):
        errors.append(f"마스크가 없습니다: {image_by_key[key][0]}")
    for key in sorted(mask_by_key.keys() - image_by_key.keys()):
        errors.append(f"이미지가 없습니다: {mask_by_key[key][0]}")

    rows: list[dict[str, Any]] = []
    for key in sorted(image_by_key.keys() & mask_by_key.keys()):
        image_path = image_by_key[key][0]
        mask_path = mask_by_key[key][0]
        try:
            with Image.open(image_path) as image:
                image.verify()
            label = mask_label(mask_path)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            errors.append(f"디코딩 오류: {image_path} / {mask_path}: {exc}")
            continue
        rows.append(
            {
                "image_path": portable_path(image_path),
                "mask_path": portable_path(mask_path),
                "label": label,
                "group": image_path.parent.name.lower(),
            }
        )

    if not image_paths:
        errors.append(f"JPG 파일이 없습니다: {data_root}")
    if len(image_paths) != len(mask_paths):
        errors.append(f"JPG/BMP 쌍 수가 다릅니다: JPG={len(image_paths)}, BMP={len(mask_paths)}")
    if errors:
        raise ValueError("데이터 검증 실패:\n- " + "\n- ".join(errors))
    return rows


def build_group_splits(
    rows: list[dict[str, Any]], seed: int
) -> dict[str, Any]:
    group_names = sorted({row["group"] for row in rows})
    if len(group_names) < 3:
        raise ValueError("학습·검증·시험을 위해 최소 3개 그룹이 필요합니다.")
    generator = random.Random(seed)
    generator.shuffle(group_names)
    train_count = max(1, int(len(group_names) * 0.70))
    validation_count = max(1, int(len(group_names) * 0.15))
    if train_count + validation_count >= len(group_names):
        train_count = len(group_names) - 2
        validation_count = 1
    assignments = {
        "train": group_names[:train_count],
        "validation": group_names[train_count : train_count + validation_count],
        "test": group_names[train_count + validation_count :],
    }

    group_counts: dict[str, Counter[int]] = defaultdict(Counter)
    for row in rows:
        group_counts[row["group"]][int(row["label"])] += 1
    partitions: dict[str, Any] = {}
    for split_name, groups in assignments.items():
        selected = [row for row in rows if row["group"] in groups]
        partitions[split_name] = {
            "groups": sorted(groups),
            "samples": [row["image_path"] for row in selected],
            "sample_count": len(selected),
            "class_counts": dict(
                sorted(Counter(int(row["label"]) for row in selected).items())
            ),
        }

    all_groups = [group for entry in partitions.values() for group in entry["groups"]]
    if len(all_groups) != len(set(all_groups)) or set(all_groups) != set(group_names):
        raise ValueError("그룹 분할 검증 실패: 그룹 누수 또는 미배정 그룹이 있습니다.")
    if any(not entry["class_counts"].get(label) for entry in partitions.values() for label in (0, 1)):
        raise ValueError("각 분할에 정상·불량 클래스가 모두 포함되지 않았습니다.")
    return {"seed": seed, "group_counts": {name: len(groups) for name, groups in assignments.items()}, "splits": partitions}


def write_artifacts(
    rows: list[dict[str, Any]], splits: dict[str, Any], output_dir: Path, force: bool
) -> None:
    labels_path = output_dir / "labels.csv"
    splits_path = output_dir / "splits.json"
    existing = [path for path in (labels_path, splits_path) if path.exists()]
    if existing and not force:
        raise FileExistsError(
            "기존 산출물을 덮어쓰지 않습니다. 재생성하려면 --force를 지정하세요: "
            + ", ".join(str(path) for path in existing)
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    with labels_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["image_path", "mask_path", "label", "group"])
        writer.writeheader()
        writer.writerows(rows)
    splits_path.write_text(
        json.dumps(splits, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="KolektorSDD 이미지-마스크 쌍과 분할 목록을 검증합니다.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--force", action="store_true", help="기존 생성 산출물을 덮어씁니다.")
    args = parser.parse_args()

    try:
        rows = validate_dataset(args.data_root)
        splits = build_group_splits(rows, args.seed)
        write_artifacts(rows, splits, args.output_dir, args.force)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        parser.exit(2, f"오류: {exc}\n")

    class_counts = Counter(row["label"] for row in rows)
    print(f"검증 샘플: {len(rows)} (정상 {class_counts[0]}, 불량 {class_counts[1]})")
    print(f"그룹 분할: {splits['group_counts']}, 시드={splits['seed']}")
    for name, split in splits["splits"].items():
        print(f"{name}: {split['sample_count']} samples, classes={split['class_counts']}")
    print(f"저장 위치: {args.output_dir}")


if __name__ == "__main__":
    main()
