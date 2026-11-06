"""Lưu inference và trace Stage 6 trên đúng 30 ảnh validation pilot."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts" / "classical_cv"
for import_path in (SRC_DIR, SCRIPTS_DIR):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))
import run_image_processing as pipeline
from image_processing import generate_candidate_proposals, non_maximum_suppression

REPORTS = ROOT / "reports"
STAGE4 = REPORTS / "stage4"
STAGE5 = REPORTS / "stage5"
STAGE6_ROOT = REPORTS / "stage6"
STAGE6 = STAGE6_ROOT / f"inference_{datetime.now().astimezone():%Y%m%d_%H%M%S}"
PILOT_DIR = ROOT / "data" / "processed" / "flatten_v2" / "pilot"
ANNOTATIONS_FILE = ROOT / "data" / "processed" / "metadata" / "annotations_fixed.csv"
MAPPING_FILE = ROOT / "data" / "processed" / "metadata" / "class_mapping.csv"
MODEL_DIR = ROOT / "models" / "classical_cv" / "flatten_v2" / "pilot"
HSV_FILE = ROOT / "models" / "classical_cv" / "pilot" / "hsv_thresholds.yaml"
IMAGE_DIR = ROOT / "data" / "processed" / "detection" / "images" / "val"
IOU_THRESHOLD = 0.5
BACKGROUND_ID = 52
SEED = 42


@dataclass(frozen=True)
class GeneratorConfig:
    morphology_mode: str = "open_close"
    kernel_size: int = 3
    morphology_iterations: int = 1
    min_side: int = 12
    min_contour_area: float = 18.0
    aspect_ratio_min: float = 0.5
    aspect_ratio_max: float = 2.0
    max_side_fraction: float | None = None
    nms_iou_threshold: float = 0.45


BASELINE_CONFIG = GeneratorConfig()


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_files() -> None:
    paths = (
        REPORTS / "classical_cv" / "flatten_v2" / "pilot" / "run_summary.json",
        PILOT_DIR / "selected_source_images.csv",
        STAGE4 / "pilot_batch" / "detection_per_image.csv",
        STAGE4 / "error_analysis" / "matched_candidate_wrong_class.csv",
        STAGE4 / "error_analysis" / "matched_candidate_predicted_background.csv",
        STAGE4 / "error_analysis" / "foreground_candidate_unmatched_annotation_unverified.csv",
        STAGE5 / "baseline" / "per_image.csv",
        STAGE5 / "detection_selected_per_image.csv",
        STAGE5 / "experiments" / "geometry_max_side_half_frame" / "per_image.csv",
        STAGE5 / "selected_generator_config.json",
        MODEL_DIR / "candidate_svm.joblib",
        MODEL_DIR / "candidate_config.json",
        MODEL_DIR / "selected_config.json",
        HSV_FILE,
        ANNOTATIONS_FILE,
        MAPPING_FILE,
    )
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required Stage 4/5 input is missing:\n" + "\n".join(missing))
    if STAGE6.exists():
        raise FileExistsError(f"Refusing to overwrite existing Stage 6 output: {STAGE6}")


def load_inputs() -> dict[str, Any]:
    require_files()
    pilot_summary = read_json(
        REPORTS / "classical_cv" / "flatten_v2" / "pilot" / "run_summary.json"
    )
    if (
        pilot_summary.get("images_processed") != {"train": 100, "val": 30}
        or pilot_summary.get("test_accessed") is not False
    ):
        raise ValueError("Saved pilot summary does not verify the 100/30 scope and no-test flag.")

    selected = pd.read_csv(PILOT_DIR / "selected_source_images.csv", encoding="utf-8-sig")
    if not {"filename", "split"}.issubset(selected.columns):
        raise ValueError("Pilot image list must contain filename and split.")
    val_images = selected.loc[selected["split"] == "val", "filename"].astype(str).tolist()
    if len(val_images) != 30 or len(set(val_images)) != 30:
        raise ValueError("Expected 30 unique validation pilot images.")
    if set(selected["split"].astype(str)) - {"train", "val"}:
        raise ValueError("Pilot image list contains a split other than train/val.")

    stage4_per_image = pd.read_csv(STAGE4 / "pilot_batch" / "detection_per_image.csv", encoding="utf-8-sig")
    stage5_base = pd.read_csv(STAGE5 / "baseline" / "per_image.csv", encoding="utf-8-sig")
    stage5_selected = pd.read_csv(STAGE5 / "detection_selected_per_image.csv", encoding="utf-8-sig")
    stage5_geometry = pd.read_csv(
        STAGE5 / "experiments" / "geometry_max_side_half_frame" / "per_image.csv",
        encoding="utf-8-sig",
    )
    for label, frame in (
        ("Stage 4", stage4_per_image),
        ("Stage 5 baseline", stage5_base),
        ("Stage 5 selected", stage5_selected),
        ("Stage 5 geometry experiment", stage5_geometry),
    ):
        if len(frame) != 30 or set(frame["filename"].astype(str)) != set(val_images):
            raise ValueError(f"{label} per-image rows do not match the saved validation pilot.")
    stage5_selected_index = stage5_selected.set_index("filename").sort_index()
    stage5_geometry_index = stage5_geometry.set_index("filename").sort_index()
    if not stage5_selected_index[
        ["n_proposals", "candidate_true_positive_iou50"]
    ].equals(stage5_geometry_index[["n_proposals", "candidate_true_positive_iou50"]]):
        raise ValueError("Selected Stage 5 candidate metrics do not match the saved geometry experiment.")

    stage5_summary = read_json(STAGE5 / "baseline" / "baseline_summary.json")
    selected_generator = read_json(STAGE5 / "selected_generator_config.json")
    if stage5_summary.get("test_accessed") is not False:
        raise ValueError("Stage 5 baseline summary does not verify no test access.")
    if selected_generator.get("name") != "hue_plus_2+morph_close_only+geometry_max_side_half_frame":
        raise ValueError("Stage 5 selected generator name does not match the requested config.")
    if selected_generator.get("metrics", {}).get("test_accessed") is not False:
        raise ValueError("Stage 5 selected configuration does not verify no test access.")

    model_config = read_json(MODEL_DIR / "candidate_config.json")
    preprocessing = model_config.get("preprocessing", {})
    if (
        preprocessing.get("name") != "rgb_32"
        or preprocessing.get("size") != 32
        or preprocessing.get("mode") != "rgb"
        or preprocessing.get("kernel") != "rbf"
        or preprocessing.get("pca")
        or preprocessing.get("scaler")
        or read_json(MODEL_DIR / "selected_config.json").get("name") != "rgb_32"
    ):
        raise ValueError("Stage 4 candidate model config is not the verified RGB 32/RBF/no-PCA setup.")
    background_id = int(model_config["background_class_id"])
    if background_id != BACKGROUND_ID:
        raise ValueError(f"Unexpected Stage 4 background id: {background_id}")

    mapping = pd.read_csv(MAPPING_FILE, encoding="utf-8-sig")
    expected_mapping = pd.read_csv(
        ROOT / "data" / "processed" / "flatten_v2" / "pilot" / "class_mapping.csv",
        encoding="utf-8-sig",
    )
    columns = ["class_id", "name_vi", "name_en"]
    if not set(columns).issubset(mapping.columns) or not set(columns).issubset(expected_mapping.columns):
        raise ValueError("Class mapping is missing expected columns.")
    mapping = mapping[columns].copy()
    expected_mapping = expected_mapping[columns].copy()
    mapping["class_id"] = mapping["class_id"].astype(int)
    expected_mapping["class_id"] = expected_mapping["class_id"].astype(int)
    mapping = mapping.sort_values("class_id").reset_index(drop=True)
    expected_mapping = expected_mapping.sort_values("class_id").reset_index(drop=True)
    if set(mapping["class_id"]) != set(range(52)) or not mapping.equals(expected_mapping):
        raise ValueError("Stage 4 class mapping does not match the saved pilot mapping.")

    thresholds_data = yaml.safe_load(HSV_FILE.read_text(encoding="utf-8"))
    thresholds = thresholds_data.get("thresholds", thresholds_data)
    if not isinstance(thresholds, dict) or set(("red", "blue", "yellow")) - set(thresholds):
        raise ValueError("Baseline HSV file is missing red/blue/yellow thresholds.")
    experimental_config = GeneratorConfig(**selected_generator["config"])
    if experimental_config.nms_iou_threshold != 0.45:
        raise ValueError("The saved Stage 5 experimental NMS threshold changed unexpectedly.")
    experimental = {
        "thresholds": selected_generator["thresholds"],
        "config": experimental_config,
    }

    selected_names = set(val_images)
    annotations: dict[str, list[dict[str, Any]]] = {name: [] for name in val_images}
    with ANNOTATIONS_FILE.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"filename", "class_id", "xmin", "ymin", "xmax", "ymax"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("annotations_fixed.csv is missing bbox columns.")
        for row in reader:
            filename = row["filename"]
            if filename not in selected_names:
                continue
            annotations[filename].append({
                "filename": filename,
                "class_id": int(row["class_id"]),
                "xmin": float(row["xmin"]),
                "ymin": float(row["ymin"]),
                "xmax": float(row["xmax"]),
                "ymax": float(row["ymax"]),
            })

    reference = {
        "stage4": stage4_per_image.set_index("filename"),
        "baseline": stage5_base.set_index("filename"),
        "experimental": stage5_selected.set_index("filename"),
        "geometry_experiment": stage5_geometry.set_index("filename"),
        "stage4_wrong_class": pd.read_csv(
            STAGE4 / "error_analysis" / "matched_candidate_wrong_class.csv",
            encoding="utf-8-sig",
        ),
        "stage4_background": pd.read_csv(
            STAGE4 / "error_analysis" / "matched_candidate_predicted_background.csv",
            encoding="utf-8-sig",
        ),
        "stage4_unmatched_foreground": pd.read_csv(
            STAGE4 / "error_analysis" / "foreground_candidate_unmatched_annotation_unverified.csv",
            encoding="utf-8-sig",
        ),
    }
    return {
        "images": val_images,
        "annotations": annotations,
        "mapping": mapping,
        "thresholds": thresholds,
        "experimental": experimental,
        "reference": reference,
        "model_config": model_config,
    }


def load_model() -> dict[str, Any]:
    model = joblib.load(MODEL_DIR / "candidate_svm.joblib")
    classes = set(int(value) for value in model.classes_)
    if classes != set(range(53)):
        raise ValueError("Stage 4 candidate SVM classes do not equal class IDs 0..52.")
    if getattr(model, "kernel", None) != "rbf":
        raise ValueError("Loaded Stage 4 SVM is not an RBF SVC.")
    return {
        "model": model,
        "scaler": None,
        "pca": None,
        "variant": read_json(MODEL_DIR / "candidate_config.json")["preprocessing"],
        "background_id": BACKGROUND_ID,
    }


def gt_boxes(annotation_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "x": row["xmin"],
            "y": row["ymin"],
            "w": row["xmax"] - row["xmin"],
            "h": row["ymax"] - row["ymin"],
            "class_id": row["class_id"],
        }
        for row in annotation_rows
    ]


def match_candidates(
    candidates: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
) -> tuple[dict[int, int], set[int]]:
    matched: dict[int, int] = {}
    used_gt: set[int] = set()
    for candidate_index in sorted(
        range(len(candidates)), key=lambda index: candidates[index]["score"], reverse=True
    ):
        choices = [
            (pipeline.iou_xywh(candidates[candidate_index], gt), gt_index)
            for gt_index, gt in enumerate(ground_truth)
            if gt_index not in used_gt
        ]
        overlap, gt_index = max(choices, default=(0.0, -1))
        if overlap >= IOU_THRESHOLD:
            matched[candidate_index] = gt_index
            used_gt.add(gt_index)
    return matched, used_gt


def match_detections(
    candidates: list[dict[str, Any]],
    predictions: list[tuple[int, float] | None],
    ground_truth: list[dict[str, Any]],
    background_id: int,
) -> dict[int, int]:
    foreground = [
        index for index, prediction in enumerate(predictions)
        if prediction is not None and prediction[0] != background_id
    ]
    detected_gt: set[int] = set()
    matched: dict[int, int] = {}
    for index in sorted(foreground, key=lambda item: predictions[item][1], reverse=True):
        predicted_class = predictions[index][0]
        choices = [
            (pipeline.iou_xywh(candidates[index], gt), gt_index)
            for gt_index, gt in enumerate(ground_truth)
            if gt_index not in detected_gt and int(gt["class_id"]) == predicted_class
        ]
        overlap, gt_index = max(choices, default=(0.0, -1))
        if overlap >= IOU_THRESHOLD:
            matched[index] = gt_index
            detected_gt.add(gt_index)
    return matched


def box_record(
    config_name: str,
    filename: str,
    index: int,
    box: dict[str, Any],
) -> dict[str, Any]:
    return {
        "configuration": config_name,
        "filename": filename,
        "candidate_pre_nms_index": index,
        "x": int(box["x"]),
        "y": int(box["y"]),
        "w": int(box["w"]),
        "h": int(box["h"]),
        "color": box.get("color", ""),
        "score": float(box.get("score", 0.0)),
        "contour_area": float(box.get("contour_area", 0.0)),
        "solidity": float(box.get("solidity", 0.0)),
    }


def save_trace(
    config_name: str,
    filename: str,
    image: np.ndarray,
    diagnostics: dict[str, Any],
    output: Path,
    point_rows: list[dict[str, Any]],
) -> None:
    mask_dir = output / "traces" / config_name / "masks"
    contour_dir = output / "traces" / config_name / "contours"
    mask_dir.mkdir(parents=True, exist_ok=True)
    contour_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(filename).stem
    masks = diagnostics["masks"]
    for color in ("red", "blue", "yellow"):
        for stage in ("raw", "morph"):
            mask = masks[f"{color}_{stage}"]
            destination = mask_dir / f"{stem}_{color}_{stage}.png"
            if not cv2.imwrite(str(destination), mask):
                raise OSError(f"Could not save mask: {destination}")

    diagnostic_rows = diagnostics["contours"]
    contour_canvas = image.copy()
    contour_index = 0
    for color in ("red", "blue", "yellow"):
        contours, _ = cv2.findContours(
            masks[f"{color}_morph"].copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        expected = [row for row in diagnostic_rows if row["color"] == color]
        if len(contours) != len(expected):
            raise AssertionError(f"{filename}/{config_name}: contour trace count mismatch for {color}.")
        for local_index, contour in enumerate(contours):
            row = expected[local_index]
            row_index = contour_index
            passed = bool(row["passed_geometry"])
            cv2.drawContours(
                contour_canvas, [contour], -1,
                (0, 200, 0) if passed else (0, 0, 255), 1,
            )
            points = contour.reshape(-1, 2)
            for point_index, (x, y) in enumerate(points):
                point_rows.append({
                    "configuration": config_name,
                    "filename": filename,
                    "contour_index": row_index,
                    "point_index": point_index,
                    "x": int(x),
                    "y": int(y),
                })
            contour_index += 1
    cv2.putText(
        contour_canvas, "Green: passed geometry | Red: rejected",
        (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
    )
    destination = contour_dir / f"{stem}_contours.png"
    if not cv2.imwrite(str(destination), contour_canvas):
        raise OSError(f"Could not save contour overlay: {destination}")


def draw_box(
    canvas: np.ndarray,
    box: dict[str, Any],
    color: tuple[int, int, int],
    label: str,
    scale: float,
    offset_x: int = 0,
    offset_y: int = 0,
) -> None:
    x = offset_x + int(round(box["x"] * scale))
    y = offset_y + int(round(box["y"] * scale))
    w = max(1, int(round(box["w"] * scale)))
    h = max(1, int(round(box["h"] * scale)))
    cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
    if label:
        cv2.putText(
            canvas, label[:28], (x, max(14, y - 3)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA,
        )


def make_panel(
    image: np.ndarray,
    title: str,
    ground_truth: list[dict[str, Any]],
    candidates: list[dict[str, Any]] | None = None,
    predictions: list[tuple[int, float] | None] | None = None,
    geom_matches: dict[int, int] | None = None,
    detection_matches: dict[int, int] | None = None,
    unmatched_gt_indices: set[int] | None = None,
    candidate_color: tuple[int, int, int] = (255, 0, 0),
    background_id: int = BACKGROUND_ID,
) -> np.ndarray:
    max_width, max_height = 640, 360
    scale = min(max_width / image.shape[1], max_height / image.shape[0])
    resized = cv2.resize(
        image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    panel = np.full((max_height + 36, max_width, 3), 24, dtype=np.uint8)
    y_offset = 36
    x_offset = (max_width - resized.shape[1]) // 2
    panel[y_offset:y_offset + resized.shape[0], x_offset:x_offset + resized.shape[1]] = resized
    cv2.putText(panel, title[:90], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 1)

    for gt_index, gt in enumerate(ground_truth):
        gt_color = (0, 0, 160) if unmatched_gt_indices and gt_index in unmatched_gt_indices else (0, 255, 0)
        draw_box(
            panel[y_offset:y_offset + resized.shape[0], x_offset:x_offset + resized.shape[1]],
            gt, gt_color, f"GT{gt_index}:{gt['class_id']}", scale,
            x_offset, 0,
        )
    if candidates is not None:
        for index, candidate in enumerate(candidates):
            color = candidate_color
            label = f"C{index}"
            if predictions is not None and index < len(predictions):
                prediction = predictions[index]
                if prediction is not None:
                    if prediction[0] == background_id:
                        color, label = (255, 0, 255), f"BG {index}"
                    elif detection_matches and index in detection_matches:
                        color, label = (0, 200, 0), f"OK {prediction[0]}"
                    elif geom_matches and index in geom_matches:
                        gt_index = geom_matches[index]
                        if int(ground_truth[gt_index]["class_id"]) == int(prediction[0]):
                            color, label = (0, 150, 0), f"CLASS OK {prediction[0]}"
                        else:
                            color, label = (0, 0, 255), f"WRONG {prediction[0]}"
                    else:
                        color, label = (0, 165, 255), f"UNMATCHED {prediction[0]}"
            draw_box(
                panel[y_offset:y_offset + resized.shape[0], x_offset:x_offset + resized.shape[1]],
                candidate, color, label, scale,
                x_offset, 0,
            )
    return panel


def save_overview(
    filename: str,
    image: np.ndarray,
    gts: list[dict[str, Any]],
    outputs: dict[str, dict[str, Any]],
    path: Path,
) -> None:
    panels = [
        make_panel(image, f"Original + GT ({len(gts)} GT)", gts),
    ]
    for name in ("baseline", "experimental"):
        result = outputs[name]
        label = "BASELINE" if name == "baseline" else "STAGE5 EXPERIMENTAL"
        candidate_color = (255, 0, 0) if name == "baseline" else (0, 165, 255)
        candidate_matched_gt = set(result["matched_gt"])
        detection_matched_gt = set(result["detection_matches"].values())
        panels.append(make_panel(
            image,
            f"{label} candidates: {len(result['candidates'])}, matched GT: {len(result['matched_gt'])}",
            gts,
            candidates=result["candidates"],
            unmatched_gt_indices=set(range(len(gts))) - candidate_matched_gt,
            candidate_color=candidate_color,
        ))
        panels.append(make_panel(
            image,
            f"{label} SVM: TP {len(result['detection_matches'])}, "
            f"wrong {result['wrong_class']}, background {result['background']}",
            gts,
            candidates=result["candidates"],
            predictions=result["predictions"],
            geom_matches=result["candidate_matches"],
            detection_matches=result["detection_matches"],
            unmatched_gt_indices=set(range(len(gts))) - detection_matched_gt,
            candidate_color=candidate_color,
        ))
    summary = np.full((396, 640, 3), 24, dtype=np.uint8)
    cv2.putText(summary, filename, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (245, 245, 245), 1)
    for row_index, name in enumerate(("baseline", "experimental")):
        result = outputs[name]
        y = 82 + row_index * 145
        title = "Baseline" if name == "baseline" else "Stage 5 experimental"
        lines = [
            f"{title}: candidates={len(result['candidates'])}, matched GT={len(result['matched_gt'])}",
            f"Detection TP={len(result['detection_matches'])}, wrong class={result['wrong_class']}, background={result['background']}",
            "Colors: GT green | baseline blue | experimental orange | correct dark green",
            "Wrong class red | background magenta | unmatched foreground orange (unverified)",
        ]
        for line_index, line in enumerate(lines):
            cv2.putText(
                summary, line, (12, y + line_index * 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1,
            )
    panels.append(summary)
    grid = np.vstack((np.hstack(panels[:3]), np.hstack(panels[3:])))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), grid):
        raise OSError(f"Could not save overview: {path}")


def save_missed_gt_visual(
    filename: str,
    gt_index: int,
    image: np.ndarray,
    gt: dict[str, Any],
    traces: dict[str, dict[str, Any]],
    recovered: bool,
    destination: Path,
) -> None:
    x1, y1 = max(0, int(gt["x"])), max(0, int(gt["y"]))
    x2 = min(image.shape[1], int(np.ceil(gt["x"] + gt["w"])))
    y2 = min(image.shape[0], int(np.ceil(gt["y"] + gt["h"])))
    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        return
    scale = max(1, min(12, 240 // max(1, roi.shape[0]), 240 // max(1, roi.shape[1])))
    enlarged = cv2.resize(roi, (roi.shape[1] * scale, roi.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    panels = []
    full = image.copy()
    pipeline.draw_box(full, gt, (0, 0, 255), f"GT {gt_index} class {gt['class_id']}")
    for config_name in ("baseline", "experimental"):
        masks = traces[config_name]["masks"]
        raw = np.zeros(image.shape[:2], dtype=np.uint8)
        morph = np.zeros_like(raw)
        for color in ("red", "blue", "yellow"):
            raw |= masks[f"{color}_raw"]
            morph |= masks[f"{color}_morph"]
        raw_crop = raw[y1:y2, x1:x2]
        morph_crop = morph[y1:y2, x1:x2]
        panels.extend([
            cv2.cvtColor(raw_crop, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(morph_crop, cv2.COLOR_GRAY2BGR),
        ])
    canvas = np.full((520, 960, 3), 24, dtype=np.uint8)
    cells = [
        ("Original with missed GT", full),
        ("GT ROI enlarged (nearest)", enlarged),
        ("Baseline raw HSV mask", panels[0]),
        ("Baseline morphology mask", panels[1]),
        ("Experimental raw HSV mask", panels[2]),
        ("Experimental morphology mask", panels[3]),
    ]
    for index, (title, content) in enumerate(cells):
        row, col = divmod(index, 3)
        x, y = col * 320, row * 260
        cv2.putText(canvas, title, (x + 5, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1)
        available_w, available_h = 310, 230
        factor = min(available_w / max(1, content.shape[1]), available_h / max(1, content.shape[0]))
        resized = cv2.resize(
            content,
            (max(1, int(content.shape[1] * factor)), max(1, int(content.shape[0] * factor))),
            interpolation=cv2.INTER_NEAREST if "mask" in title.lower() or "enlarged" in title.lower() else cv2.INTER_AREA,
        )
        canvas[y + 26:y + 26 + resized.shape[0], x + 5:x + 5 + resized.shape[1]] = resized
    cv2.putText(
        canvas,
        f"{filename} GT#{gt_index} class={gt['class_id']} stage5_recovered={recovered}",
        (8, 512), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), canvas):
        raise OSError(f"Could not save missed GT visualization: {destination}")


def run_configuration(
    config_name: str,
    filename: str,
    image: np.ndarray,
    thresholds: dict[str, Any],
    config: GeneratorConfig,
    model: dict[str, Any],
    gts: list[dict[str, Any]],
    output: Path,
    point_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {}
    start = time.perf_counter()
    geometry_candidates = generate_candidate_proposals(
        image,
        thresholds,
        morphology_mode=config.morphology_mode,
        kernel_size=config.kernel_size,
        morphology_iterations=config.morphology_iterations,
        min_side=config.min_side,
        min_contour_area=config.min_contour_area,
        aspect_ratio_min=config.aspect_ratio_min,
        aspect_ratio_max=config.aspect_ratio_max,
        max_side_fraction=config.max_side_fraction,
        diagnostics=diagnostics,
    )
    generation_seconds = time.perf_counter() - start
    post_nms = non_maximum_suppression(geometry_candidates, config.nms_iou_threshold)
    post_index_by_identity = {id(candidate): index for index, candidate in enumerate(post_nms)}
    candidate_matches, matched_gt = match_candidates(post_nms, gts)

    crops = [pipeline.crop_box(image, candidate) for candidate in post_nms]
    inference_start = time.perf_counter()
    predictions = pipeline.classify_regions_batch(
        crops, model["model"], model["scaler"], model["pca"], model["variant"]
    )
    inference_seconds = time.perf_counter() - inference_start
    detection_matches = match_detections(post_nms, predictions, gts, model["background_id"])
    mapping = {int(row.class_id): row.name_en for row in model["mapping"].itertuples(index=False)}
    prediction_by_candidate = {
        index: prediction for index, prediction in enumerate(predictions)
    }

    rows = []
    detection_rows = []
    correct_class = wrong_class = matched_background = unmatched_foreground = 0
    for pre_index, candidate in enumerate(geometry_candidates):
        post_index = post_index_by_identity.get(id(candidate))
        gt_index = candidate_matches.get(post_index) if post_index is not None else None
        prediction = prediction_by_candidate.get(post_index) if post_index is not None else None
        gt_class = int(gts[gt_index]["class_id"]) if gt_index is not None else None
        predicted_class = int(prediction[0]) if prediction is not None else None
        decision_score = float(prediction[1]) if prediction is not None else None
        same_class_ious = [
            pipeline.iou_xywh(candidate, gt)
            for gt in gts
            if predicted_class is not None and int(gt["class_id"]) == predicted_class
        ]
        best_same_class_iou = max(same_class_ious, default=0.0)
        if gt_index is None:
            candidate_status = "unmatched_annotation_unverified"
        elif predicted_class == model["background_id"]:
            candidate_status = "matched_background"
            matched_background += 1
        elif predicted_class != gt_class:
            candidate_status = "matched_wrong_class"
            wrong_class += 1
        else:
            candidate_status = "matched_correct_class"
            correct_class += 1
        if (
            prediction is not None
            and predicted_class != model["background_id"]
            and best_same_class_iou < IOU_THRESHOLD
        ):
            unmatched_foreground += 1

        row = {
            **box_record(config_name, filename, pre_index, candidate),
            "candidate_index": post_index,
            "after_geometry": True,
            "before_nms": True,
            "after_nms": post_index is not None,
            "post_nms_index": post_index,
            "matched_gt_index": gt_index,
            "matched_gt_class_id": gt_class,
            "matched_iou": (
                pipeline.iou_xywh(candidate, gts[gt_index]) if gt_index is not None else None
            ),
            "best_same_class_iou": best_same_class_iou if prediction is not None else None,
            "predicted_class_id": predicted_class,
            "predicted_class_name": mapping.get(predicted_class, "background" if predicted_class == BACKGROUND_ID else ""),
            "decision_score": decision_score,
            "candidate_status": candidate_status,
            "annotation_review_status": (
                "unmatched_foreground_candidate_annotation_unverified"
                if prediction is not None
                and predicted_class != model["background_id"]
                and best_same_class_iou < IOU_THRESHOLD
                else "matched_same_class"
                if prediction is not None and predicted_class != model["background_id"]
                else "not_applicable"
            ),
            "detection_true_positive": post_index in detection_matches if post_index is not None else False,
            "detection_matched_gt_index": detection_matches.get(post_index) if post_index is not None else None,
        }
        rows.append(row)
        if post_index is not None and prediction is not None and predicted_class != model["background_id"]:
            detection_rows.append({
                **row,
                "detection_status": (
                    "correct_class_detection" if post_index in detection_matches
                    else "unmatched_foreground_candidate"
                ),
            })

    detail_rows = []
    for index, contour in enumerate(diagnostics["contours"]):
        record = {
            "configuration": config_name,
            "filename": filename,
            "contour_index": index,
            **contour,
        }
        detail_rows.append(record)
    for index, candidate in enumerate(geometry_candidates):
        kept_index = post_index_by_identity.get(id(candidate))
        for row in detail_rows:
            if (
                row["color"] == candidate["color"]
                and row["x"] == candidate["x"] and row["y"] == candidate["y"]
                and row["w"] == candidate["w"] and row["h"] == candidate["h"]
                and row["passed_geometry"]
                and "candidate_pre_nms_index" not in row
            ):
                row["candidate_pre_nms_index"] = index
                row["candidate_post_nms_index"] = kept_index
                break

    save_trace(config_name, filename, image, diagnostics, output, point_rows)
    return {
        "configuration": config_name,
        "filename": filename,
        "diagnostics": diagnostics,
        "contour_rows": detail_rows,
        "geometry_candidates": geometry_candidates,
        "candidates": post_nms,
        "predictions": predictions,
        "candidate_matches": candidate_matches,
        "matched_gt": matched_gt,
        "detection_matches": detection_matches,
        "prediction_rows": rows,
        "detection_rows": detection_rows,
        "correct_class": correct_class,
        "wrong_class": wrong_class,
        "background": matched_background,
        "unmatched_foreground": unmatched_foreground,
        "unmatched_candidate_count": len(post_nms) - len(candidate_matches),
        "generator_seconds": generation_seconds,
        "inference_seconds": inference_seconds,
    }


def write_rows(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=columns)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def verify_and_run(inputs: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    output = STAGE6
    (output / "inference" / "baseline").mkdir(parents=True)
    (output / "inference" / "experimental").mkdir(parents=True)
    records: dict[str, dict[str, list[dict[str, Any]]]] = {
        name: {"per_image": [], "candidates": [], "detections": [], "contours": []}
        for name in ("baseline", "experimental")
    }
    trace_points = {name: [] for name in ("baseline", "experimental")}
    missed_rows = []
    consistency_rows = []
    timer_started = time.perf_counter()
    configs = {
        "baseline": (inputs["thresholds"], BASELINE_CONFIG),
        "experimental": (inputs["experimental"]["thresholds"], inputs["experimental"]["config"]),
    }

    for filename in tqdm(inputs["images"], desc="Stage 6 inference (validation pilot)"):
        image_path = IMAGE_DIR / filename
        if not image_path.is_file():
            raise FileNotFoundError(f"Validation pilot image is missing: {image_path}")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise OSError(f"Cannot read validation image: {image_path}")
        gts = gt_boxes(inputs["annotations"][filename])
        for gt in gts:
            if gt["class_id"] not in set(range(52)):
                raise ValueError(f"Unexpected GT class ID in {filename}: {gt['class_id']}")

        image_results: dict[str, dict[str, Any]] = {}
        for name, (thresholds, config) in configs.items():
            result = run_configuration(
                name, filename, image, thresholds, config, model, gts, output,
                trace_points[name],
            )
            image_results[name] = result
            matched_count = len(result["candidate_matches"])
            per_image = {
                "configuration": name,
                "filename": filename,
                "n_ground_truth": len(gts),
                "n_contours": len(result["diagnostics"]["contours"]),
                "n_geometry_rejected_contours": sum(
                    not bool(row["passed_geometry"]) for row in result["diagnostics"]["contours"]
                ),
                "n_candidates_after_geometry": len(result["geometry_candidates"]),
                "n_candidates_before_nms": len(result["geometry_candidates"]),
                "n_candidates_after_nms": len(result["candidates"]),
                "candidate_matched_tp_iou50": matched_count,
                "candidate_recall_iou50": matched_count / len(gts) if gts else np.nan,
                "n_detection_tp_iou50": len(result["detection_matches"]),
                "n_matched_correct_class": result["correct_class"],
                "n_matched_wrong_class": result["wrong_class"],
                "n_matched_background": result["background"],
                "n_unmatched_foreground_candidates": result["unmatched_foreground"],
                "n_unmatched_candidates_for_review": result["unmatched_candidate_count"],
                "generator_seconds": result["generator_seconds"],
                "svm_batch_seconds": result["inference_seconds"],
            }
            records[name]["per_image"].append(per_image)
            records[name]["candidates"].extend(result["prediction_rows"])
            records[name]["detections"].extend(result["detection_rows"])
            records[name]["contours"].extend(result["contour_rows"])

            expected_table = inputs["reference"][name]
            expected = expected_table.loc[filename]
            expected_gt_count = int(expected["n_ground_truth"])
            expected_candidates = int(expected["n_proposals"])
            expected_tp = int(expected["candidate_true_positive_iou50"])
            if len(gts) != expected_gt_count:
                raise AssertionError(
                    f"{filename}/{name}: GT count {len(gts)} != saved reference {expected_gt_count}."
                )
            if len(result["candidates"]) != expected_candidates or matched_count != expected_tp:
                raise AssertionError(
                    f"{filename}/{name}: candidate/TP mismatch; "
                    f"got {len(result['candidates'])}/{matched_count}, "
                    f"expected {expected_candidates}/{expected_tp}."
                )
            consistency_rows.append({
                "filename": filename,
                "configuration": name,
                "ground_truth_count_matches": len(gts) == expected_gt_count,
                "candidate_count": len(result["candidates"]),
                "expected_candidate_count": expected_candidates,
                "candidate_count_matches": len(result["candidates"]) == expected_candidates,
                "candidate_matched_tp": matched_count,
                "expected_candidate_matched_tp": expected_tp,
                "matched_tp_matches": matched_count == expected_tp,
            })

        base_ref = inputs["reference"]["stage4"].loc[filename]
        baseline = image_results["baseline"]
        stage4_checks = {
            "stage4_candidate_count_matches": len(baseline["candidates"]) == int(base_ref["n_proposals"]),
            "stage4_candidate_tp_matches": len(baseline["candidate_matches"]) == int(base_ref["candidate_true_positive_iou50"]),
            "stage4_detection_tp_matches": len(baseline["detection_matches"]) == int(base_ref["detection_true_positive_iou50"]),
            "stage4_foreground_count_matches": sum(
                prediction is not None and prediction[0] != BACKGROUND_ID
                for prediction in baseline["predictions"]
            ) == int(base_ref["foreground_predictions"]),
        }
        if not all(stage4_checks.values()):
            raise AssertionError(f"{filename}: Stage 4 metrics do not match inference: {stage4_checks}")
        consistency_rows.append({
            "filename": filename,
            "configuration": "baseline_vs_stage4",
            **stage4_checks,
        })

        save_overview(
            filename, image, gts, image_results,
            output / "visualizations" / "overview" / f"{Path(filename).stem}.jpg",
        )
        base_matched = image_results["baseline"]["matched_gt"]
        exp_matched = image_results["experimental"]["matched_gt"]
        base_post = image_results["baseline"]["candidates"]
        exp_post = image_results["experimental"]["candidates"]
        for gt_index, gt in enumerate(gts):
            base_nearest = max(
                (pipeline.iou_xywh(candidate, gt) for candidate in base_post), default=0.0
            )
            exp_nearest = max(
                (pipeline.iou_xywh(candidate, gt) for candidate in exp_post), default=0.0
            )
            is_baseline_missed = gt_index not in base_matched
            missed_rows.append({
                "filename": filename,
                "gt_index": gt_index,
                "class_id": int(gt["class_id"]),
                "x": gt["x"], "y": gt["y"], "w": gt["w"], "h": gt["h"],
                "min_edge_px": min(gt["w"], gt["h"]),
                "nearest_candidate_iou_baseline": base_nearest,
                "nearest_candidate_iou_experimental": exp_nearest,
                "matched_baseline": gt_index in base_matched,
                "matched_experimental": gt_index in exp_matched,
            })
            if is_baseline_missed:
                save_missed_gt_visual(
                    filename, gt_index, image, gt,
                    {
                        "baseline": image_results["baseline"]["diagnostics"],
                        "experimental": image_results["experimental"]["diagnostics"],
                    },
                    gt_index in exp_matched,
                    output / "visualizations" / "missed_gt" / f"{Path(filename).stem}_gt{gt_index:02d}.jpg",
                )

    for name in ("baseline", "experimental"):
        directory = output / "inference" / name
        write_rows(directory / "per_image.csv", records[name]["per_image"])
        write_rows(directory / "geometry_candidates.csv", records[name]["candidates"])
        write_rows(
            directory / "candidate_predictions.csv",
            [row for row in records[name]["candidates"] if row["after_nms"]],
        )
        write_rows(directory / "detections.csv", records[name]["detections"])
        write_rows(directory / "contours.csv", records[name]["contours"])
        write_rows(output / "traces" / name / "contour_points.csv", trace_points[name])

    baseline_rows = records["baseline"]["candidates"]
    stage4_error_checks = []
    comparisons = (
        (
            "matched_wrong_class",
            inputs["reference"]["stage4_wrong_class"],
            [row for row in baseline_rows if row["candidate_status"] == "matched_wrong_class"],
            ("filename", "candidate_index", "matched_gt_index", "matched_gt_class_id", "predicted_class_id", "decision_score"),
        ),
        (
            "matched_background",
            inputs["reference"]["stage4_background"],
            [row for row in baseline_rows if row["candidate_status"] == "matched_background"],
            ("filename", "candidate_index", "matched_gt_index", "matched_gt_class_id", "predicted_class_id", "decision_score"),
        ),
        (
            "unmatched_foreground_annotation_unverified",
            inputs["reference"]["stage4_unmatched_foreground"],
            [row for row in baseline_rows if row["annotation_review_status"] == "unmatched_foreground_candidate_annotation_unverified"],
            ("filename", "candidate_index", "predicted_class_id", "decision_score", "best_same_class_iou"),
        ),
    )
    for label, expected_frame, actual_rows, fields in comparisons:
        expected_records = []
        for expected_row in expected_frame.to_dict(orient="records"):
            normalized = {}
            for field in fields:
                source_field = {
                    "matched_gt_index": "gt_index",
                    "matched_gt_class_id": "gt_class_id",
                    "best_same_class_iou": "iou",
                }.get(field, field)
                value = expected_row.get(source_field)
                if pd.isna(value):
                    value = None
                normalized[field] = (
                    round(float(value), 9) if field in {"decision_score", "best_same_class_iou"}
                    and value is not None else int(value) if field in {
                        "candidate_index", "matched_gt_index", "matched_gt_class_id", "predicted_class_id"
                    } and value is not None else value
                )
            expected_records.append(normalized)
        actual_records = []
        for row in actual_rows:
            normalized = {}
            for field in fields:
                source_field = field
                value = row[source_field]
                normalized[field] = (
                    round(float(value), 9)
                    if field in {"decision_score", "best_same_class_iou"} and value is not None
                    else int(value)
                    if field in {"candidate_index", "matched_gt_index", "matched_gt_class_id", "predicted_class_id"}
                    and value is not None
                    else value
                )
            actual_records.append(normalized)
        expected_set = {tuple(record[field] for field in fields) for record in expected_records}
        actual_set = {tuple(record[field] for field in fields) for record in actual_records}
        matched = expected_set == actual_set
        stage4_error_checks.append({
            "configuration": "baseline_vs_stage4",
            "check": label,
            "expected_rows": len(expected_set),
            "actual_rows": len(actual_set),
            "matches": matched,
        })
        if not matched:
            raise AssertionError(f"Stage 4 saved {label} cases differ from new baseline inference.")

    write_rows(output / "inference_consistency.csv", consistency_rows + stage4_error_checks)
    write_rows(output / "missed_gt_trace_index.csv", missed_rows)

    summary = {}
    for name in ("baseline", "experimental"):
        frame = pd.DataFrame(records[name]["per_image"])
        summary[name] = {
            "images": int(len(frame)),
            "ground_truth": int(frame["n_ground_truth"].sum()),
            "candidate_count": int(frame["n_candidates_after_nms"].sum()),
            "candidate_matched_tp": int(frame["candidate_matched_tp_iou50"].sum()),
            "detections_tp": int(frame["n_detection_tp_iou50"].sum()),
            "matched_correct_class": int(frame["n_matched_correct_class"].sum()),
            "matched_wrong_class": int(frame["n_matched_wrong_class"].sum()),
            "matched_background": int(frame["n_matched_background"].sum()),
            "unmatched_foreground_candidates": int(frame["n_unmatched_foreground_candidates"].sum()),
            "mean_candidates_per_image": float(frame["n_candidates_after_nms"].mean()),
            "mean_generator_seconds": float(frame["generator_seconds"].mean()),
            "mean_svm_batch_seconds": float(frame["svm_batch_seconds"].mean()),
        }
    return {
        "summary": summary,
        "consistency_rows": consistency_rows,
        "stage4_error_checks": stage4_error_checks,
        "missed_count": int(sum(not row["matched_baseline"] for row in missed_rows)),
        "elapsed_seconds": time.perf_counter() - timer_started,
        "artifact_count": sum(1 for path in output.rglob("*") if path.is_file()),
    }


def main() -> None:
    total_started = time.perf_counter()
    run_started = datetime.now().astimezone().isoformat(timespec="seconds")
    random.seed(SEED)
    np.random.seed(SEED)
    inputs = load_inputs()
    model = load_model()
    model["mapping"] = inputs["mapping"]

    STAGE6.mkdir(parents=True)
    result = verify_and_run(inputs, model)
    total_duration = time.perf_counter() - total_started
    model_hash = sha256_file(MODEL_DIR / "candidate_svm.joblib")
    metadata = {
        "mode": "stage6_controlled_inference_and_trace",
        "started_at": run_started,
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "duration_seconds": total_duration,
        "inference_and_trace_seconds": result["elapsed_seconds"],
        "seed": SEED,
        "images": 30,
        "image_names": inputs["images"],
        "test_accessed": False,
        "full_dataset_run": False,
        "classifier_retrained": False,
        "model_path": str(MODEL_DIR / "candidate_svm.joblib"),
        "model_sha256": model_hash,
        "preprocessing": model["variant"],
        "background_class_id": model["background_id"],
        "iou_threshold": IOU_THRESHOLD,
        "baseline_config": asdict(BASELINE_CONFIG),
        "experimental_config_name": "hue_plus_2+morph_close_only+geometry_max_side_half_frame",
        "experimental_config": {
            "thresholds": inputs["experimental"]["thresholds"],
            "parameters": asdict(inputs["experimental"]["config"]),
        },
        "summary": result["summary"],
        "baseline_missed_gt_count": result["missed_count"],
        "consistency_checks_passed": all(
            row.get("candidate_count_matches", True)
            and row.get("matched_tp_matches", True)
            and row.get("stage4_candidate_count_matches", True)
            and row.get("stage4_candidate_tp_matches", True)
            and row.get("stage4_detection_tp_matches", True)
            and row.get("stage4_foreground_count_matches", True)
            and row.get("matches", True)
            for row in result["consistency_rows"]
            + result["stage4_error_checks"]
        ),
    }
    (STAGE6 / "inference_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    result["artifact_count"] = sum(1 for path in STAGE6.rglob("*") if path.is_file())
    print(json.dumps({**result, "summary": result["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
