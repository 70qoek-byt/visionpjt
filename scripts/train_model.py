from __future__ import annotations

import argparse
import csv
import json
import platform
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from vision_app.preprocessing import FEATURE_CONFIG, RUNTIME_VERSIONS, extract_features_from_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELS = PROJECT_ROOT / "artifacts" / "labels.csv"
DEFAULT_SPLITS = PROJECT_ROOT / "artifacts" / "splits.json"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "model.joblib"
DEFAULT_PREPROCESSING = PROJECT_ROOT / "models" / "preprocessing.json"
DEFAULT_EVALUATION = PROJECT_ROOT / "artifacts" / "evaluation.json"
DEFAULT_MISCLASSIFIED = PROJECT_ROOT / "artifacts" / "misclassified.csv"


def resolve_path(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_rows(labels_path: Path) -> dict[str, dict[str, Any]]:
    with labels_path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"라벨 CSV에 샘플이 없습니다: {labels_path}")
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        image_path = row["image_path"]
        if image_path in result:
            raise ValueError(f"라벨 CSV에 중복 이미지가 있습니다: {image_path}")
        label = int(row["label"])
        if label not in (0, 1):
            raise ValueError(f"올바르지 않은 라벨입니다: {image_path}={label}")
        row["label"] = label
        result[image_path] = row
    return result


def load_features(
    sample_paths: list[str], rows: dict[str, dict[str, Any]]
) -> tuple[np.ndarray, np.ndarray]:
    features: list[np.ndarray] = []
    labels: list[int] = []
    for index, image_key in enumerate(sample_paths, start=1):
        if image_key not in rows:
            raise ValueError(f"분할 목록에 라벨 CSV 밖의 이미지가 있습니다: {image_key}")
        image_path = resolve_path(image_key)
        if not image_path.is_file():
            raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {image_path}")
        features.append(extract_features_from_path(image_path))
        labels.append(int(rows[image_key]["label"]))
        if index % 50 == 0:
            print(f"특징 추출: {index}/{len(sample_paths)}")
    return np.vstack(features), np.asarray(labels, dtype=np.int64)


def choose_validation_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(labels)) != 2:
        raise ValueError("임계값 선택용 검증 분할에 정상·불량 샘플이 모두 필요합니다.")
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    if thresholds.size == 0:
        raise ValueError("검증 점수에서 판정 임계값을 계산할 수 없습니다.")
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    best_index = max(
        range(len(thresholds)),
        key=lambda index: (float(f1[index]), float(recall[index]), float(thresholds[index])),
    )
    return float(thresholds[best_index])


def calculate_metrics(
    labels: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, Any]:
    predictions = (scores >= threshold).astype(np.int64)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    return {
        "sample_count": int(labels.size),
        "class_counts": {str(label): int(count) for label, count in sorted(Counter(labels).items())},
        "threshold": threshold,
        "accuracy": float(accuracy_score(labels, predictions)),
        "defect_precision": float(precision_score(labels, predictions, pos_label=1, zero_division=0)),
        "defect_recall": float(recall_score(labels, predictions, pos_label=1, zero_division=0)),
        "confusion_matrix": {
            "labels": ["normal", "defect"],
            "rows_true_columns_predicted": matrix.tolist(),
        },
    }


def collect_misclassified(
    sample_paths: list[str],
    rows: dict[str, dict[str, Any]],
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> list[dict[str, Any]]:
    mistakes: list[dict[str, Any]] = []
    for image_path, actual, score in zip(sample_paths, labels, scores, strict=True):
        predicted = int(score >= threshold)
        if predicted == int(actual):
            continue
        mistakes.append(
            {
                "image_path": image_path,
                "group": rows[image_path]["group"],
                "actual_label": "defect" if int(actual) else "normal",
                "predicted_label": "defect" if predicted else "normal",
                "model_score": float(score),
                "threshold": threshold,
            }
        )
    return mistakes


def main() -> None:
    parser = argparse.ArgumentParser(description="HOG/밝기 특징으로 CPU 이진 분류 모델을 학습합니다.")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--preprocessing", type=Path, default=DEFAULT_PREPROCESSING)
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument("--misclassified", type=Path, default=DEFAULT_MISCLASSIFIED)
    parser.add_argument("--force", action="store_true", help="기존 모델/규격/평가 파일을 덮어씁니다.")
    args = parser.parse_args()

    destinations = [args.model, args.preprocessing, args.evaluation, args.misclassified]
    existing = [path for path in destinations if path.exists()]
    if existing and not args.force:
        parser.error("기존 학습 산출물을 덮어쓰지 않습니다. --force를 지정하세요: " + ", ".join(map(str, existing)))

    rows = load_rows(args.labels)
    split_data = json.loads(args.splits.read_text(encoding="utf-8"))
    splits = split_data["splits"]
    group_sets = {name: set(info["groups"]) for name, info in splits.items()}
    if set(group_sets) != {"train", "validation", "test"}:
        parser.error("분할 파일에 train, validation, test가 모두 있어야 합니다.")
    if any(
        group_sets[left] & group_sets[right]
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test"))
    ):
        parser.error("그룹 누수가 감지되었습니다.")

    expected_samples = {
        name: {row["image_path"] for row in rows.values() if row["group"] in groups}
        for name, groups in group_sets.items()
    }
    for name, info in splits.items():
        if set(info["samples"]) != expected_samples[name]:
            parser.error(f"{name} 샘플 목록과 그룹/라벨 CSV가 일치하지 않습니다.")

    x_train, y_train = load_features(splits["train"]["samples"], rows)
    x_validation, y_validation = load_features(splits["validation"]["samples"], rows)
    if len(np.unique(y_train)) != 2:
        parser.error("학습 분할에 정상·불량 클래스가 모두 필요합니다.")

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=split_data["seed"],
                    solver="liblinear",
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)
    validation_scores = pipeline.predict_proba(x_validation)[:, 1]
    threshold = choose_validation_threshold(y_validation, validation_scores)
    validation_metrics = calculate_metrics(y_validation, validation_scores, threshold)

    x_test, y_test = load_features(splits["test"]["samples"], rows)
    test_scores = pipeline.predict_proba(x_test)[:, 1]
    test_metrics = calculate_metrics(y_test, test_scores, threshold)
    misclassified = collect_misclassified(
        splits["test"]["samples"], rows, y_test, test_scores, threshold
    )
    test_metrics["misclassified_examples"] = misclassified

    model_payload = {
        "pipeline": pipeline,
        "threshold": threshold,
        "positive_label": 1,
        "feature_config": FEATURE_CONFIG,
        "runtime_versions": RUNTIME_VERSIONS,
    }
    evaluation = {
        "seed": split_data["seed"],
        "split_group_counts": split_data["group_counts"],
        "validation": validation_metrics,
        "test": test_metrics,
        "test_used_for_selection": False,
        "model": {
            "classifier": "LogisticRegression",
            "class_weight": "balanced",
            "scaler": "StandardScaler",
            "scaler_fit_partition": "train",
            "feature_extraction": "HOG + brightness",
            "runtime_versions": RUNTIME_VERSIONS,
            "python_version": platform.python_version(),
        },
    }
    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.preprocessing.parent.mkdir(parents=True, exist_ok=True)
    args.evaluation.parent.mkdir(parents=True, exist_ok=True)
    args.misclassified.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_payload, args.model)
    args.preprocessing.write_text(
        json.dumps(
            {"features": FEATURE_CONFIG, "runtime_versions": RUNTIME_VERSIONS},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    args.evaluation.write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with args.misclassified.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image_path",
                "group",
                "actual_label",
                "predicted_label",
                "model_score",
                "threshold",
            ],
        )
        writer.writeheader()
        writer.writerows(misclassified)

    print(f"검증 임계값: {threshold:.6f}")
    print(f"검증 지표: {json.dumps(validation_metrics, ensure_ascii=False)}")
    print(f"시험 지표: {json.dumps(test_metrics, ensure_ascii=False)}")
    print(f"시험 오분류 사례: {len(misclassified)}")
    print(f"모델: {args.model}")
    print(f"평가: {args.evaluation}")


if __name__ == "__main__":
    main()
