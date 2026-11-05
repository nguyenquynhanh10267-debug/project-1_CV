"""Đánh giá baseline màu-contour để tạo proposal cho Giai đoạn 4."""

from __future__ import annotations

import itertools
import json
import shutil
import time
import copy
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from tqdm.auto import tqdm

from config import (
    BRIGHTNESS_ADAPTATION, FIGURES_DIR, FP_DIR, HOG_DIR, OUTPUT_DIR, PROC_WIDTH, PROCESSED_DIR,
    SEED, guard_split_access, image_path, load_final_test_inputs, load_inputs, parse_args,
    select_train_val, setup_logging,
)
from cv_ops import box_iou, find_candidates, resize_for_processing

LOGGER = setup_logging("04_candidate_detector")
plt.rcParams["font.family"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


def _read_thresholds():
    path = OUTPUT_DIR / "thresholds.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Chạy 01_color_analysis.py trước: {path}")
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if document.get("source_split") != "train":
        raise ValueError("thresholds.yaml phải được ước lượng từ train.")
    return document["thresholds"]


def _match_image(candidates: list[dict], ground_truth: list[dict], threshold: float):
    remaining = set(range(len(ground_truth)))
    matched = set()
    for candidate in sorted(candidates, key=lambda row: row["score"], reverse=True):
        overlaps = [(box_iou(candidate, ground_truth[index]), index) for index in remaining]
        if overlaps:
            best_iou, best_index = max(overlaps)
            if best_iou >= threshold:
                matched.add(best_index)
                remaining.remove(best_index)
    return matched


def _metrics(all_candidates, all_ground_truth, threshold):
    true_positive = 0
    candidate_count = 0
    gt_count = 0
    per_image = {}
    for filename in all_ground_truth:
        candidates = all_candidates.get(filename, [])
        gt = all_ground_truth[filename]
        matched = _match_image(candidates, gt, threshold)
        true_positive += len(matched)
        candidate_count += len(candidates)
        gt_count += len(gt)
        per_image[filename] = matched
    return {
        "recall": true_positive / gt_count if gt_count else 0.0,
        "precision": true_positive / candidate_count if candidate_count else 0.0,
        "n_tp": true_positive,
        "n_candidate": candidate_count,
        "n_gt": gt_count,
        "n_images": len(all_ground_truth),
        "candidates_per_image": candidate_count / max(len(all_ground_truth), 1),
        "matched": per_image,
    }


def _ground_truth_for(annotations, filenames, width_by_name):
    result = {}
    for filename in filenames:
        frame = annotations[annotations["filename"] == filename]
        rows = []
        width, height = width_by_name.get(filename, (0, 0))
        for item in frame.itertuples(index=False):
            x1, y1, x2, y2 = float(item.xmin), float(item.ymin), float(item.xmax), float(item.ymax)
            rows.append({
                "x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1,
                "class_id": int(item.class_id), "area": max(0, x2 - x1) * max(0, y2 - y1),
                "touch_edge": x1 <= 1 or y1 <= 1 or x2 >= width - 1 or y2 >= height - 1,
                "tiny": min(x2 - x1, y2 - y1) < 16,
            })
        result[filename] = rows
    return result


def _configuration_grid():
    for color_space, blur, morphology, filter_mode, clahe in itertools.product(
        ("HSV", "RGB"), (True, False), (True, False),
        ("color", "shape", "canny"), (False, True),
    ):
        if color_space == "RGB" and clahe:
            continue
        for adaptive_brightness in (False, True):
            yield {
                "color_space": color_space,
                "blur": blur,
                "morphology": morphology,
                "filter_mode": filter_mode,
                "canny": filter_mode == "canny",
                "clahe_v": clahe,
                "adaptive_brightness": adaptive_brightness,
            }


def _process_rows(rows, annotations, thresholds, config, logger, metadata=None):
    candidates_by_image, ground_truth, width_by_name, failure_rows, elapsed = {}, {}, {}, [], []
    brightness_by_name = (
        metadata.set_index("filename")["mean_brightness"].to_dict()
        if metadata is not None and not metadata.empty else {}
    )
    detector_config = {key: value for key, value in config.items() if key != "adaptive_brightness"}
    for row in tqdm(rows.itertuples(index=False), total=len(rows), desc=f"Đề xuất {rows['split'].iloc[0] if len(rows) else ''}", leave=False):
        started = time.perf_counter()
        try:
            path = image_path(row.filename)
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("cv2.imread trả về None")
            original_h, original_w = image.shape[:2]
            small, scale = resize_for_processing(image, PROC_WIDTH)
            image_thresholds = copy.deepcopy(thresholds)
            if config.get("adaptive_brightness", False):
                brightness = brightness_by_name.get(row.filename)
                if brightness is not None and pd.notna(brightness):
                    if brightness < BRIGHTNESS_ADAPTATION["dark"]["max_mean_brightness"]:
                        adjustment = BRIGHTNESS_ADAPTATION["dark"]
                    elif brightness >= BRIGHTNESS_ADAPTATION["bright"]["min_mean_brightness"]:
                        adjustment = BRIGHTNESS_ADAPTATION["bright"]
                    else:
                        adjustment = BRIGHTNESS_ADAPTATION["normal"]
                    delta_s = adjustment["s_min_delta"]
                    delta_v = adjustment["v_min_delta"]
                    for params in image_thresholds.values():
                        params["s_min"] = int(np.clip(params["s_min"] + delta_s, 25, 180))
                        params["v_min"] = int(np.clip(params["v_min"] + delta_v, 15, 200))
            candidates = find_candidates(small, image_thresholds, min_side=8, **detector_config)
            if scale != 1.0:
                for candidate in candidates:
                    for key in ("x", "y", "w", "h"):
                        candidate[key] = int(round(candidate[key] / scale))
            for candidate in candidates:
                candidate["x"] = max(0, min(candidate["x"], original_w))
                candidate["y"] = max(0, min(candidate["y"], original_h))
                candidate["w"] = max(0, min(candidate["w"], original_w - candidate["x"]))
                candidate["h"] = max(0, min(candidate["h"], original_h - candidate["y"]))
            candidates_by_image[row.filename] = [c for c in candidates if c["w"] > 0 and c["h"] > 0]
            width_by_name[row.filename] = (original_w, original_h)
            elapsed.append((time.perf_counter() - started) * 1000)
        except Exception as exc:
            failure_rows.append({"filename": row.filename, "error": str(exc)})
            logger.exception("Lỗi xử lý ảnh %s", row.filename)
            candidates_by_image[row.filename] = []
        ground_truth = _ground_truth_for(
            annotations, list(candidates_by_image), width_by_name
        )
    return candidates_by_image, ground_truth, width_by_name, failure_rows, elapsed


def _serialize_proposals(split_name, candidates_by_image, sizes):
    rows = []
    for filename, candidates in candidates_by_image.items():
        width, height = sizes.get(filename, (0, 0))
        for proposal in candidates:
            if proposal["x"] < 0 or proposal["y"] < 0 or proposal["x"] + proposal["w"] > width + 1 or proposal["y"] + proposal["h"] > height + 1:
                raise AssertionError(f"Proposal ngoài ảnh: {filename} {proposal}")
            rows.append({
                "filename": filename, "split": split_name,
                "x": proposal["x"], "y": proposal["y"], "w": proposal["w"], "h": proposal["h"],
                "color": proposal["color"], "shape": proposal["shape"], "score": proposal["score"],
            })
    return pd.DataFrame(rows, columns=["filename", "split", "x", "y", "w", "h", "color", "shape", "score"])


def _eval_config(rows, annotations, thresholds, config, metadata):
    result, totals = {}, []
    split_rows = rows[rows["split"] == "val"]
    candidates, ground_truth, sizes, failures, elapsed = _process_rows(
        split_rows, annotations, thresholds, config, LOGGER, metadata
    )
    for threshold in (0.3, 0.5):
        scored = _metrics(candidates, ground_truth, threshold)
        totals.append({
            "split": "val", "iou": threshold,
            "recall": scored["recall"], "precision": scored["precision"],
            "n_gt": scored["n_gt"], "n_candidate": scored["n_candidate"],
            "n_images": scored["n_images"],
            "candidates_per_image": scored["candidates_per_image"],
            "ms_per_image": float(np.mean(elapsed)) if elapsed else 0.0,
            **config,
        })
    result["val"] = (candidates, ground_truth, sizes, failures, elapsed, _metrics(candidates, ground_truth, 0.5))
    return pd.DataFrame(totals), result


def _write_fp_review(val_candidates, val_gt):
    fp_rows = []
    for filename, candidates in val_candidates.items():
        ground_truth = val_gt.get(filename, [])
        for candidate in candidates:
            best = max((box_iou(candidate, gt) for gt in ground_truth), default=0.0)
            if best < 0.3:
                fp_rows.append({
                    "filename": filename, **{key: candidate[key] for key in ("x", "y", "w", "h", "color", "shape", "score")},
                    "best_iou": best, "manual_category": "",
                    "category_options": "đèn hậu|ô dù/áo mưa|xe container|quảng cáo/bảng lớn|bảng chỉ đường|khác|biển thật chưa có nhãn",
                    "is_unlabeled_sign": "",
                })
    fp_frame = pd.DataFrame(fp_rows)
    if fp_frame.empty:
        fp_frame = pd.DataFrame(columns=[
            "filename", "x", "y", "w", "h", "color", "shape", "score", "best_iou",
            "manual_category", "category_options", "is_unlabeled_sign",
        ])
    fp_frame.sort_values("score", ascending=False).head(40).to_csv(
        FP_DIR / "fp_review.csv", index=False, encoding="utf-8-sig"
    )
    counts = fp_frame.groupby("manual_category", dropna=False).size().reset_index(name="count")
    counts.to_csv(FP_DIR / "fp_category_counts.csv", index=False, encoding="utf-8-sig")
    sampled = fp_frame.sort_values("score", ascending=False).head(40)
    if len(sampled):
        columns = 5
        rows_count = int(np.ceil(len(sampled) / columns))
        fig, axes = plt.subplots(rows_count, columns, figsize=(18, rows_count * 3))
        axes = np.array(axes).reshape(-1)
        for axis, item in zip(axes, sampled.itertuples(index=False)):
            image = cv2.imread(str(image_path(item.filename)), cv2.IMREAD_COLOR)
            if image is None:
                axis.axis("off")
                continue
            x, y, w, h = [int(getattr(item, key)) for key in ("x", "y", "w", "h")]
            crop = image[max(0, y):min(image.shape[0], y + h), max(0, x):min(image.shape[1], x + w)]
            if crop.size:
                axis.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            axis.set_title(f"{item.filename} | {item.color} | {item.score:.2f}", fontsize=7)
            axis.axis("off")
        for axis in axes[len(sampled):]:
            axis.axis("off")
        fig.suptitle("40 proposal chưa khớp GT — cần gán nhãn thủ công (biển chưa có nhãn chưa được tính là FP thật)")
        fig.tight_layout()
        fig.savefig(FP_DIR / "fp_review_grid.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        (FP_DIR / "fp_review_grid.png").unlink(missing_ok=True)


def _export_train_negatives(candidates_by_image, ground_truth):
    """Xuất tối đa 3000 proposal train chưa khớp nhãn, chia nhóm màu để rà soát."""
    negatives_dir = PROCESSED_DIR / "classification" / "negatives_train"
    by_color = {"red": [], "blue": [], "yellow": []}
    category_map = {
        "red": "red_objects_review",
        "blue": "blue_signboards_review",
        "yellow": "yellow_objects_review",
    }
    for filename, candidates in candidates_by_image.items():
        for candidate in candidates:
            if max((box_iou(candidate, gt) for gt in ground_truth.get(filename, [])), default=0.0) < 0.3:
                by_color.setdefault(candidate["color"], []).append((filename, candidate))
    records = []
    color_keys = list(by_color)
    positions = {color: 0 for color in color_keys}
    while len(records) < 3000:
        added = False
        for color in color_keys:
            if positions[color] < len(by_color[color]):
                records.append(by_color[color][positions[color]])
                positions[color] += 1
                added = True
                if len(records) == 3000:
                    break
        if not added:
            break
    counts = {"red": 0, "blue": 0, "yellow": 0}
    out_rows = []
    for index, (filename, candidate) in enumerate(records):
        image = cv2.imread(str(image_path(filename)), cv2.IMREAD_COLOR)
        if image is None:
            continue
        x, y, w, h = [int(candidate[key]) for key in ("x", "y", "w", "h")]
        crop = image[y:y + h, x:x + w]
        if not crop.size:
            continue
        color = candidate["color"]
        counts[color] = counts.get(color, 0) + 1
        category = category_map.get(color, "other_review")
        out_dir = negatives_dir / category
        out_dir.mkdir(parents=True, exist_ok=True)
        output = out_dir / f"{Path(filename).stem}_{index:05d}.png"
        if not cv2.imwrite(str(output), crop):
            LOGGER.warning("Không ghi được hard-negative %s", output)
            continue
        out_rows.append({
            "crop_path": str(output.resolve()), "source_image": filename,
            "color_group": color, "x": x, "y": y, "w": w, "h": h,
            "note": "Chưa khớp annotation; cần rà soát, có thể là biển thật chưa gán nhãn.",
        })
    pd.DataFrame(out_rows).to_csv(
        OUTPUT_DIR / "train_hard_negatives_manifest.csv", index=False, encoding="utf-8-sig"
    )
    LOGGER.info("Xuất %d hard-negative train theo nhóm màu %s", len(out_rows), counts)


def main() -> None:
    args = parse_args(__doc__ or "Phát hiện vùng ứng viên.")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    FP_DIR.mkdir(parents=True, exist_ok=True)
    split_manifest, annotations, _, metadata, _, codes = load_inputs()
    selected = select_train_val(split_manifest, args.max_images, include_test=args.final)
    thresholds = _read_thresholds()
    # Ablation được chọn trên VAL; TRAIN chỉ dùng để kiểm tra cài đặt/ngưỡng.
    config_rows = []
    config_results = {}
    for index, config in enumerate(tqdm(list(_configuration_grid()), desc="Ablation candidate")):
        metrics_frame, result = _eval_config(selected, annotations, thresholds, config, metadata)
        config_rows.append(metrics_frame)
        config_results[index] = (config, result)
    ablation = pd.concat(config_rows, ignore_index=True)
    ablation.to_csv(OUTPUT_DIR / "ablation_candidates.csv", index=False, encoding="utf-8-sig")
    val_scores = ablation[(ablation["split"] == "val") & (ablation["iou"] == 0.5)].copy()
    val_scores["selection_score"] = val_scores["recall"] * 0.7 + val_scores["precision"] * 0.3
    config_keys = (
        "color_space", "blur", "morphology", "filter_mode", "canny",
        "clahe_v", "adaptive_brightness",
    )
    best_signature = tuple(
        val_scores.sort_values(["selection_score", "recall", "precision"], ascending=False)
        .iloc[0][key]
        for key in config_keys
    )
    best_config, best_result = next(
        (config, result) for config, result in config_results.values()
        if tuple(config[key] for key in config_keys) == best_signature
    )
    (OUTPUT_DIR / "candidate_config_selected.json").write_text(
        json.dumps({"selected_on": "val", "config": best_config}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    fig, axis = plt.subplots(figsize=(12, 6))
    top = val_scores.sort_values("selection_score", ascending=False).head(12)
    labels = [f'{r.color_space}|B{int(r.blur)}|M{int(r.morphology)}|{r.filter_mode}|CLAHE{int(r.clahe_v)}|adapt{int(r.adaptive_brightness)}' for r in top.itertuples(index=False)]
    axis.barh(labels[::-1], top["recall"][::-1], label="Recall@IoU .5")
    axis.barh(labels[::-1], top["precision"][::-1], alpha=0.55, label="Precision@IoU .5")
    axis.set(title="Top cấu hình ablation vùng ứng viên trên validation", xlabel="Điểm")
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "candidate_ablation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    detailed_rows = []
    proposals = {}
    final_eval_rows = selected[selected["split"].isin(["train", "val"])].copy()
    if args.final:
        # Chỉ sau khi chọn xong cấu hình val mới lấy ảnh test một lần.
        test_manifest, test_annotations, _, test_metadata = load_final_test_inputs(args.final, LOGGER)
        annotations = pd.concat([annotations, test_annotations], ignore_index=True)
        metadata = pd.concat([metadata, test_metadata], ignore_index=True)
        final_eval_rows = pd.concat(
            [final_eval_rows, test_manifest], ignore_index=True
        )
    for split_name in ("train", "val", "test"):
        split_rows = final_eval_rows[final_eval_rows["split"] == split_name]
        if split_rows.empty:
            continue
        guard_split_access(split_name, args.final, LOGGER)
        final_candidates, gt, sizes, failures, elapsed = _process_rows(
            split_rows, annotations, thresholds, best_config, LOGGER, metadata
        )
        proposals[split_name] = _serialize_proposals(split_name, final_candidates, sizes)
        for threshold in (0.3, 0.5):
            metrics = _metrics(final_candidates, gt, threshold)
            detailed_rows.append({
                "split": split_name, "iou": threshold,
                "recall": metrics["recall"], "precision": metrics["precision"],
                "n_gt": metrics["n_gt"], "n_candidate": metrics["n_candidate"],
                "n_images": metrics["n_images"],
                "candidates_per_image": metrics["candidates_per_image"],
                "ms_per_image": float(np.mean(elapsed)) if elapsed else 0.0,
                "config": json.dumps(best_config),
            })
        if failures:
            pd.DataFrame(failures).to_csv(OUTPUT_DIR / f"candidate_errors_{split_name}.csv", index=False, encoding="utf-8-sig")
        else:
            (OUTPUT_DIR / f"candidate_errors_{split_name}.csv").unlink(missing_ok=True)

        # Recall theo cỡ, độ sáng, phân giải, họ màu, mật độ biển và mép ảnh.
        selected_names = set(split_rows["filename"])
        metadata_by_name = metadata.set_index("filename").to_dict("index")
        class_family = {index: code.split(".", 1)[0].split("*", 1)[0] for index, code in enumerate(codes)}
        for threshold in (0.3, 0.5):
            matching = _metrics(final_candidates, gt, threshold)["matched"]
            for filename, gt_rows in gt.items():
                info = metadata_by_name.get(filename, {})
                for gt_index, item in enumerate(gt_rows):
                    side = min(item["w"], item["h"])
                    size_group = "<16 — khó kỳ vọng" if side < 16 else ("16-32" if side < 32 else ("32-64" if side < 64 else ">64"))
                    brightness_value = info.get("mean_brightness", np.nan)
                    brightness_group = "tối" if brightness_value < 80 else ("sáng" if brightness_value >= 150 else "bình thường")
                    resolution = f'{int(info.get("width", sizes.get(filename, (0, 0))[0]))}x{int(info.get("height", sizes.get(filename, (0, 0))[1]))}'
                    detailed_rows.append({
                        "split": split_name, "iou": threshold, "record_type": "ground_truth_breakdown",
                        "filename": filename, "class_id": item["class_id"],
                        "family": class_family.get(item["class_id"], "?"),
                        "size_group": size_group, "brightness_group": brightness_group,
                        "resolution": resolution, "touch_edge": item["touch_edge"],
                        "crowded_image": len(gt_rows) >= 3, "matched": gt_index in matching.get(filename, set()),
                    })
    for split_name, frame in proposals.items():
        frame.to_csv(OUTPUT_DIR / f"proposals_{split_name}.csv", index=False, encoding="utf-8-sig")
        if not frame.empty:
            assert (frame["x"] >= 0).all() and (frame["y"] >= 0).all()
    pd.DataFrame(detailed_rows).to_csv(OUTPUT_DIR / "candidate_eval.csv", index=False, encoding="utf-8-sig")
    breakdown_frame = pd.DataFrame(detailed_rows)
    if not breakdown_frame.empty:
        breakdown_frame = breakdown_frame[
            breakdown_frame["record_type"] == "ground_truth_breakdown"
        ]
        grouped_rows = []
        for dimension in (
            "size_group", "brightness_group", "resolution", "family",
            "crowded_image", "touch_edge",
        ):
            if dimension not in breakdown_frame:
                continue
            summary = breakdown_frame.groupby(
                ["split", "iou", dimension], dropna=False
            )["matched"].agg(["mean", "count"]).reset_index()
            summary = summary.rename(columns={
                dimension: "group", "mean": "recall", "count": "n_gt"
            })
            summary["dimension"] = dimension
            grouped_rows.append(summary)
        if grouped_rows:
            pd.concat(grouped_rows, ignore_index=True).to_csv(
                OUTPUT_DIR / "candidate_breakdown_summary.csv",
                index=False, encoding="utf-8-sig",
            )

    # Tạo FP review/negative chỉ khi chạy trên train và val; không trộn test vào tuning.
    if "val" in best_result:
        val_candidates, val_gt, val_sizes, _, _, _ = best_result["val"]
        _write_fp_review(val_candidates, val_gt)

    if args.export_negatives:
        train_manifest = selected[selected["split"] == "train"]
        train_candidates, train_gt, _, _, _ = _process_rows(
            train_manifest, annotations, thresholds, best_config, LOGGER, metadata
        )
        _export_train_negatives(train_candidates, train_gt)
    if not args.final:
        (OUTPUT_DIR / "proposals_test.csv").unlink(missing_ok=True)
    LOGGER.info(
        "Baseline candidate hoàn tất; cấu hình val=%s; test %s.",
        best_config, "được chạy cuối" if args.final else "không được truy cập",
    )


if __name__ == "__main__":
    main()
