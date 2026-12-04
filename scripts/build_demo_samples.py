from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELS = PROJECT_ROOT / "artifacts" / "labels.csv"
DEFAULT_SPLITS = PROJECT_ROOT / "artifacts" / "splits.json"
DEFAULT_PUBLIC = PROJECT_ROOT / "public"
DEFAULT_CATALOG = PROJECT_ROOT / "vision_app" / "demo_samples.json"
LABEL_NAMES = {0: "normal", 1: "defect"}
DISPLAY_NAMES = {0: "정상", 1: "불량"}


def resolve_path(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else PROJECT_ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser(description="시험 분할에서 사전순 시험 샘플을 고정 선정합니다.")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--public-dir", type=Path, default=DEFAULT_PUBLIC)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--force", action="store_true", help="기존 생성 샘플을 덮어씁니다.")
    args = parser.parse_args()
    if args.per_class < 1:
        parser.error("--per-class는 1 이상이어야 합니다.")

    with args.labels.open(newline="", encoding="utf-8-sig") as file:
        rows = {row["image_path"]: row for row in csv.DictReader(file)}
    splits = json.loads(args.splits.read_text(encoding="utf-8"))["splits"]
    test_paths = set(splits["test"]["samples"])
    existing = [args.catalog] if args.catalog.exists() else []
    sample_dir = args.public_dir / "samples"
    if sample_dir.exists() and any(sample_dir.iterdir()):
        existing.append(sample_dir)
    if existing and not args.force:
        parser.error("기존 데모 샘플을 덮어쓰지 않습니다. --force를 지정하세요.")

    selected: list[dict[str, Any]] = []
    for label in (0, 1):
        candidates = sorted(
            path
            for path in test_paths
            if path in rows and int(rows[path]["label"]) == label
        )
        if len(candidates) < args.per_class:
            parser.error(f"시험 분할에 {DISPLAY_NAMES[label]} 샘플이 부족합니다.")
        selected.extend(
            {
                "id": f"{LABEL_NAMES[label]}-{index + 1:02d}",
                "expected_label": LABEL_NAMES[label],
                "expected_label_display": DISPLAY_NAMES[label],
                "image_url": f"/samples/{LABEL_NAMES[label]}-{index + 1:02d}.jpg",
                "image_path": path,
            }
            for index, path in enumerate(candidates[: args.per_class])
        )

    sample_dir.mkdir(parents=True, exist_ok=True)
    catalog: list[dict[str, str]] = []
    for item in selected:
        image_path = resolve_path(item.pop("image_path"))
        target = args.public_dir / item["image_url"].lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image_path, target)
        catalog.append(item)
    args.catalog.parent.mkdir(parents=True, exist_ok=True)
    args.catalog.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"사전 선정 샘플 {len(catalog)}개를 고정 순서로 저장했습니다.")
    for item in catalog:
        print(f"{item['id']}: {item['expected_label_display']} ({item['image_url']})")


if __name__ == "__main__":
    main()
