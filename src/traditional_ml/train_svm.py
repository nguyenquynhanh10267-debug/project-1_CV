"""Train through the existing Stage 4 pipeline and export a versioned SVM bundle."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Huấn luyện SVM bằng Stage 4 hoặc đóng gói model pilot hiện có."
    )
    parser.add_argument("--mode", choices=("pilot", "full", "final"), default="pilot")
    parser.add_argument("--version", default="v1", help="Version mới; không ghi đè version có sẵn.")
    parser.add_argument(
        "--export-existing",
        action="store_true",
        help="Chỉ đóng gói candidate SVM đã lưu, không chạy hoặc huấn luyện lại.",
    )
    parser.add_argument("--train-images", type=int)
    parser.add_argument("--val-images", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _read_candidate_mapping(path: Path) -> list[dict[str, Any]]:
    mapping_path = PROJECT_ROOT / "data" / "processed" / "metadata" / "class_mapping.csv"
    if not mapping_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy class mapping: {mapping_path}")
    with mapping_path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    classes = [
        {
            "class_id": int(row["class_id"]),
            "name_vi": row["name_vi"],
            "name_en": row["name_en"],
        }
        for row in rows
    ]
    if {item["class_id"] for item in classes} != set(range(52)):
        raise ValueError("Class mapping nguồn không có đủ class ID 0..51.")

    config = json.loads(path.read_text(encoding="utf-8"))
    background_id = int(config["background_class_id"])
    if background_id != 52:
        raise ValueError(f"Background class ID không đúng kỳ vọng: {background_id}")
    return classes


def _bundle_target(version: str) -> Path:
    if not version or Path(version).name != version or version in {".", ".."}:
        raise ValueError("version phải là một tên thư mục đơn, ví dụ v1 hoặc v2.")
    return PROJECT_ROOT / "models" / "svm" / version


def _export_bundle(mode: str, version: str) -> Path:
    source_dir = PROJECT_ROOT / "models" / "svm" / "_legacy" / (f"stage4_{mode}" if mode == "pilot" else mode)
    source_model = source_dir / "candidate_svm.joblib"
    source_config = source_dir / "candidate_config.json"
    if not source_model.is_file() or not source_config.is_file():
        raise FileNotFoundError(
            f"Thiếu candidate SVM/config của profile {mode}: "
            f"{source_model}, {source_config}"
        )
    config = json.loads(source_config.read_text(encoding="utf-8"))
    classes = _read_candidate_mapping(source_config)
    preprocessing = config.get("preprocessing")
    if not isinstance(preprocessing, dict):
        raise ValueError("candidate_config.json thiếu preprocessing.")

    target_dir = _bundle_target(version)
    if target_dir.exists():
        raise FileExistsError(
            f"Không ghi đè model bundle đã có: {target_dir}. "
            "Hãy chọn một version mới."
        )
    target_dir.mkdir(parents=True)
    model_path = target_dir / "svm_model.joblib"
    try:
        shutil.copy2(source_model, model_path)
        class_mapping = {
            "classes": classes,
            "background": {"class_id": 52, "name_en": "Background"},
        }
        (target_dir / "class_mapping.json").write_text(
            json.dumps(class_mapping, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        preprocessing_config = {
            **preprocessing,
            "input_color_order": "BGR",
            "feature_normalization": "float32_0_to_1",
            "flatten": True,
            "decision_score_is_probability": False,
        }
        (target_dir / "preprocessing_config.json").write_text(
            json.dumps(preprocessing_config, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        metadata = {
            "artifact_type": "candidate_svm_classifier",
            "stage": "stage4",
            "profile": mode,
            "version": version,
            "source_model": str(source_model.relative_to(PROJECT_ROOT)),
            "source_config": str(source_config.relative_to(PROJECT_ROOT)),
            "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "retrained_during_export": False,
        }
        (target_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except Exception:
        shutil.rmtree(target_dir)
        raise
    return target_dir


def main() -> int:
    args = parse_args()
    target_dir = _bundle_target(args.version)
    if target_dir.exists():
        raise FileExistsError(
            f"Không ghi đè model bundle đã có: {target_dir}. "
            "Hãy chọn một version mới."
        )
    if not args.export_existing:
        command = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "classical_cv" / "run_image_processing.py"),
            "--mode",
            args.mode,
        ]
        for name in ("train_images", "val_images", "seed"):
            value = getattr(args, name)
            if value is not None:
                command.extend((f"--{name.replace('_', '-')}", str(value)))
        if args.force:
            command.append("--force")
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)

    bundle = _export_bundle(args.mode, args.version)
    print(f"SVM bundle đã lưu tại: {bundle}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
