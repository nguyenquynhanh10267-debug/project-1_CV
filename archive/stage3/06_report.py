"""Tổng hợp kết quả Stage 3 thành báo cáo tiếng Việt."""

from __future__ import annotations

import json
import itertools
from pathlib import Path

import pandas as pd
import yaml

from config import HOG_DIR, OUTPUT_DIR, PROCESSED_DIR, load_inputs, parse_args, setup_logging

LOGGER = setup_logging("06_report")


def _read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig") if path.is_file() else pd.DataFrame()


def _fmt(value, digits=3):
    return "chưa có số liệu" if pd.isna(value) else f"{float(value):.{digits}f}"


def _markdown_table(frame):
    if frame.empty:
        return "_Chưa có số liệu._"
    values = frame.fillna("").astype(str)
    headers = list(values.columns)
    rows = values.values.tolist()
    return "\n".join(
        ["| " + " | ".join(headers) + " |",
         "| " + " | ".join("---" for _ in headers) + " |"]
        + ["| " + " | ".join(value.replace("|", r"\|") for value in row) + " |" for row in rows]
    )


def _candidate_budget(proposals, annotations):
    rows = []
    if proposals.empty:
        return pd.DataFrame()
    filenames = set(proposals["filename"])
    ground_truth = {
        filename: frame.to_dict("records")
        for filename, frame in annotations[annotations["filename"].isin(filenames)].groupby("filename")
    }

    def iou(candidate, truth):
        x1 = max(candidate["x"], truth["xmin"])
        y1 = max(candidate["y"], truth["ymin"])
        x2 = min(candidate["x"] + candidate["w"], truth["xmax"])
        y2 = min(candidate["y"] + candidate["h"], truth["ymax"])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        union = candidate["w"] * candidate["h"] + (
            (truth["xmax"] - truth["xmin"]) * (truth["ymax"] - truth["ymin"])
        ) - intersection
        return intersection / union if union > 0 else 0.0

    for top_k in (5, 10, 20, 40, 60, 100):
        selected = {
            filename: frame.sort_values("score", ascending=False).head(top_k).to_dict("records")
            for filename, frame in proposals.groupby("filename")
        }
        prediction_count = sum(len(items) for items in selected.values())
        gt_count = sum(len(items) for items in ground_truth.values())
        for threshold in (0.3, 0.5):
            true_positive = 0
            for filename, gt_rows in ground_truth.items():
                remaining = set(range(len(gt_rows)))
                for candidate in selected.get(filename, []):
                    overlaps = [(iou(candidate, gt_rows[index]), index) for index in remaining]
                    if overlaps:
                        best_iou, best_index = max(overlaps)
                        if best_iou >= threshold:
                            true_positive += 1
                            remaining.remove(best_index)
            precision = true_positive / prediction_count if prediction_count else 0.0
            recall = true_positive / gt_count if gt_count else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            rows.append({
                "top_k_per_image": top_k, "iou": threshold,
                "n_predictions": prediction_count, "n_ground_truth": gt_count,
                "precision": precision, "recall": recall, "f1": f1,
            })
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args(__doc__ or "Báo cáo Stage 3.")
    _, annotations, _, metadata, mapping, _ = load_inputs()
    color_stats = _read_csv(OUTPUT_DIR / "color_stats.csv")
    color_summary = _read_csv(OUTPUT_DIR / "color_summary.csv")
    color_hypotheses = _read_csv(OUTPUT_DIR / "color_family_hypotheses.csv")
    candidate_eval = _read_csv(OUTPUT_DIR / "candidate_eval.csv")
    val_proposals = _read_csv(OUTPUT_DIR / "proposals_val.csv")
    ablation = _read_csv(OUTPUT_DIR / "ablation_candidates.csv")
    hog_sweep = _read_csv(OUTPUT_DIR / "hog_sweep.csv")
    hog_cv = _read_csv(OUTPUT_DIR / "hog_top3_group_cv.csv")
    confusions = _read_csv(OUTPUT_DIR / "hog_top_confusions.csv")
    targeted_confusions = _read_csv(OUTPUT_DIR / "hog_targeted_confusions.csv")
    fp_review = _read_csv(OUTPUT_DIR / "fp_analysis" / "fp_review.csv")
    thresholds_path = OUTPUT_DIR / "thresholds.yaml"
    thresholds = yaml.safe_load(thresholds_path.read_text(encoding="utf-8")) if thresholds_path.is_file() else {}
    config_path = HOG_DIR / "hog_config_final.json"
    hog_config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    run_summary_path = OUTPUT_DIR / "run_summary.json"
    run_summary = json.loads(run_summary_path.read_text(encoding="utf-8")) if run_summary_path.is_file() else {}

    metric_rows = candidate_eval[
        candidate_eval["record_type"].isna()
    ] if not candidate_eval.empty and "record_type" in candidate_eval else pd.DataFrame()
    breakdown = candidate_eval[
        candidate_eval["record_type"] == "ground_truth_breakdown"
    ] if not candidate_eval.empty and "record_type" in candidate_eval else pd.DataFrame()
    budget = _candidate_budget(val_proposals, annotations)
    if not budget.empty:
        budget.to_csv(OUTPUT_DIR / "candidate_budget.csv", index=False, encoding="utf-8-sig")
        budget_table = _markdown_table(
            budget[budget["iou"] == 0.5].round(3)
        )
        best_budget = budget[budget["iou"] == 0.5].sort_values("f1", ascending=False).iloc[0]
        budget_recommendation = (
            f"Trong phép thử top-K theo score trên validation, K={int(best_budget['top_k_per_image'])} "
            f"có F1={_fmt(best_budget['f1'])}, recall={_fmt(best_budget['recall'])}, "
            f"precision={_fmt(best_budget['precision'])}; đây chỉ là mức tham khảo, cần chọn lại sau rà soát FP."
        )
    else:
        budget_table = "_Chưa có proposal để khảo sát top-K._"
        budget_recommendation = "Chưa đủ proposal để chọn ngân sách top-K."
    if not breakdown.empty:
        grouped_rows = []
        for dimension in (
            "size_group", "brightness_group", "resolution", "family",
            "crowded_image", "touch_edge",
        ):
            if dimension not in breakdown:
                continue
            summary = breakdown.groupby(
                ["split", "iou", dimension], dropna=False
            )["matched"].agg(["mean", "count"]).reset_index()
            grouped_rows.append(summary.rename(columns={
                dimension: "group", "mean": "recall", "count": "n_gt"
            }).assign(dimension=dimension))
        if grouped_rows:
            pd.concat(grouped_rows, ignore_index=True).to_csv(
                OUTPUT_DIR / "candidate_breakdown_summary.csv",
                index=False, encoding="utf-8-sig",
            )
    val_metrics = metric_rows[metric_rows["split"] == "val"] if not metric_rows.empty else pd.DataFrame()
    at03 = val_metrics[val_metrics["iou"] == 0.3].iloc[0] if not val_metrics[val_metrics["iou"] == 0.3].empty else None
    at05 = val_metrics[val_metrics["iou"] == 0.5].iloc[0] if not val_metrics[val_metrics["iou"] == 0.5].empty else None
    coverage = float(at03["recall"]) if at03 is not None else float("nan")

    def breakdown_mean(column, value, threshold=0.5):
        if breakdown.empty or column not in breakdown or "iou" not in breakdown:
            return float("nan")
        subset = breakdown[(breakdown["iou"] == threshold) & (breakdown[column].astype(str) == str(value))]
        return float(subset["matched"].astype(bool).mean()) if not subset.empty else float("nan")

    size_values = []
    for group in ("<16 — khó kỳ vọng", "16-32", "32-64", ">64"):
        size_values.append({"Nhóm cạnh bbox (px)": group, "Recall@IoU .5": _fmt(breakdown_mean("size_group", group))})
    bright_values = []
    for group in ("tối", "bình thường", "sáng"):
        bright_values.append({"Nhóm sáng": group, "Recall@IoU .5": _fmt(breakdown_mean("brightness_group", group))})
    size_table = _markdown_table(pd.DataFrame(size_values))
    bright_table = _markdown_table(pd.DataFrame(bright_values))
    if not ablation.empty:
        validation_ablation = ablation[ablation["split"] == "val"]
        selected_ablation = pd.concat(
            [
                group.sort_values(
                    ["recall", "precision"], ascending=[False, False]
                ).head(6)
                for _, group in validation_ablation.groupby("iou")
            ],
            ignore_index=True,
        )
        ablation_table = selected_ablation[
            ["iou", "color_space", "blur", "morphology", "filter_mode",
             "clahe_v", "adaptive_brightness", "recall", "precision",
             "candidates_per_image", "ms_per_image"]
        ].round(3)
        ablation_table = _markdown_table(ablation_table)
    else:
        ablation_table = "_Chưa có kết quả ablation._"
    if not color_hypotheses.empty:
        conflicts = color_hypotheses[color_hypotheses["hypothesis_conflict"]]
        conflict_text = ", ".join(
            f'{int(row.class_id)} ({row.class_code})' for row in conflicts.itertuples(index=False)
        ) or "không ghi nhận lớp mâu thuẫn theo tiêu chí tự động"
    else:
        conflict_text = "chưa có dữ liệu"
    if not fp_review.empty:
        unreviewed_fp = int(fp_review["manual_category"].fillna("").eq("").sum())
    else:
        unreviewed_fp = 0
    if not hog_sweep.empty:
        top_hog = hog_sweep.sort_values("macro_f1", ascending=False).iloc[0]
        best_val_f1 = float(top_hog["macro_f1"])
        top_text = (
            f'{int(top_hog["size"])}×{int(top_hog["size"])}, orientations={int(top_hog["orientations"])}, '
            f'cell={int(top_hog["pixels_per_cell"])}, block={int(top_hog["cells_per_block"])}, '
            f'input={top_hog["input_type"]}, C={top_hog["C"]}'
        )
    else:
        best_val_f1, top_text = float("nan"), "chưa có kết quả sweep"

    image_count = len(metadata["filename"].drop_duplicates()) if not metadata.empty else 0
    class_count = len(mapping)
    bbox_count = len(annotations)
    split = pd.read_csv(PROCESSED_DIR / "split_manifest.csv", encoding="utf-8-sig") if (PROCESSED_DIR / "split_manifest.csv").is_file() else pd.DataFrame()
    image_split_counts = split[split["split"].isin(["train", "val"])].groupby("split").size().to_dict() if not split.empty else {}
    train_val_images = sum(image_split_counts.values())
    val_image_count = image_split_counts.get("val", 0)
    evaluated_images = int(at05["n_images"]) if at05 is not None and "n_images" in at05 else val_image_count
    if at03 is not None and at05 is not None:
        detect_summary = (
            f"Trên validation ({evaluated_images} ảnh trong lần chạy này), recall@IoU=0.3 là "
            f"{_fmt(at03['recall'])}, precision@0.3 là {_fmt(at03['precision'])}; "
            f"recall@0.5 là {_fmt(at05['recall'])}, precision@0.5 là {_fmt(at05['precision'])}. "
            f"Coverage GT với IoU≥0.3 là {_fmt(coverage)}."
        )
        recommendation = (
            "Có thể giữ proposal màu làm nhánh sinh ứng viên và đánh giá SVC tiếp, nhưng không xem đây là detector hoàn chỉnh."
            if float(at03["recall"]) >= 0.75
            else "Chưa nên dựa riêng vào proposal màu làm detector; cần cải thiện recall hoặc dùng bộ sinh proposal bổ sung trước SVC."
        )
        recall_limit = f"Recall proposal@IoU=0.5 là {_fmt(at05['recall'])}; đây là trần thực tế gần đúng cho detector phân lớp phía sau trên cùng proposal."
    else:
        detect_summary = "Chưa có metrics proposal trên validation."
        recommendation = "Chưa đủ số liệu để quyết định dùng proposal + HOG + SVC làm detector."
        recall_limit = "Chưa đo được cận trên từ recall proposal."
    threshold_description = json.dumps(thresholds.get("thresholds", {}), ensure_ascii=False)
    top_confusions = _markdown_table(confusions.head(15))
    if targeted_confusions.empty and not confusions.empty:
        target_pairs = {
            tuple(sorted(pair)) for pair in ((1, 37), (15, 21), (6, 50), (7, 32))
        }
        target_pairs.update(
            tuple(sorted(pair))
            for pair in itertools.combinations((38, 39, 40, 41), 2)
        )
        targeted_confusions = confusions[
            confusions.apply(
                lambda row: tuple(sorted((int(row["true_class_id"]), int(row["pred_class_id"]))))
                in target_pairs,
                axis=1,
            )
        ].copy()
        targeted_confusions.to_csv(
            OUTPUT_DIR / "hog_targeted_confusions.csv", index=False, encoding="utf-8-sig"
        )
    targeted_table = _markdown_table(targeted_confusions)
    figures = sorted(path.name for path in (OUTPUT_DIR / "figures").glob("*.png"))
    error_files = sorted(path.name for path in OUTPUT_DIR.glob("*errors*.csv"))
    error_note = ", ".join(error_files) if error_files else "không phát sinh file lỗi ảnh"
    duration_value = run_summary.get("duration_seconds")
    duration_text = f"{duration_value:.1f} giây" if isinstance(duration_value, (int, float)) else "chưa được ghi trong run_summary.json"

    report = f"""# Báo cáo Giai đoạn 3 — Xử lý ảnh truyền thống

## Phạm vi và dữ liệu

- Tập train/validation có {train_val_images} ảnh (train {image_split_counts.get('train', 0)}, validation {val_image_count}); Stage 3 đã đánh giá {evaluated_images} ảnh validation trong lần chạy này; số lớp: {class_count}; bbox train/val trong annotations: {bbox_count}.
- Thời gian pilot: {duration_text}; số ảnh giới hạn: {run_summary.get('max_images', 'không giới hạn')}; test_access={run_summary.get('test_accessed', False)}.
- Độ sáng, kích thước và metadata ảnh được lấy từ Stage 1. Ảnh/crop test không được nạp khi chưa bật `--final`.
- Ngưỡng HSV được ước lượng từ train: `{threshold_description}`. Ngưỡng không được học từ validation hoặc test.
- Số crop đã phân tích màu: {len(color_stats)}. Các lớp mâu thuẫn với giả thuyết họ/màu: {conflict_text}. Đây là kiểm tra gợi ý, không coi tiền tố mã lớp là ground truth màu.
- `color_stats.csv` lưu tỷ lệ màu trên crop; `bbox_color_coverage`, `context_color_coverage` và `color_contrast` là proxy đo trên bbox gốc so với vành nền 20%.

## Trả lời 4 câu hỏi bằng số liệu

1. **Tách biển khỏi nền:** {detect_summary} Có {int(at05['n_candidate']) if at05 is not None else 0} proposal / {int(at05['n_gt']) if at05 is not None else 0} bbox GT ở validation tại IoU .5; trung bình { _fmt(at05['candidates_per_image']) if at05 is not None else 'chưa có' } proposal/ảnh.
2. **Ánh sáng yếu:** recall@IoU .5 theo nhóm: tối {_fmt(breakdown_mean('brightness_group', 'tối'))}, bình thường {_fmt(breakdown_mean('brightness_group', 'bình thường'))}, sáng {_fmt(breakdown_mean('brightness_group', 'sáng'))}.
3. **Vật cùng màu / dương tính giả:** có {len(fp_review)} proposal được đưa vào phiếu rà soát FP; {unreviewed_fp} chưa được người gán nhãn. Bảng `fp_review.csv` có các nhóm nhiễu gợi ý và lựa chọn riêng “biển thật chưa có nhãn”; vì chưa được rà tay, precision hiện tại có thể tính nhầm biển chưa gán nhãn là FP.
4. **Biển nhỏ:** recall@IoU .5 theo kích thước cạnh bbox (tọa độ gốc):

{size_table}

Các bbox có cạnh <16 px được giữ thành nhóm riêng, không dùng làm ngưỡng kỳ vọng phát hiện.

### Độ đánh đổi theo ngân sách proposal

{budget_recommendation}

{budget_table}

## Ablation proposal

{ablation_table}

Recall theo điều kiện ảnh:

{bright_table}

Các breakdown theo độ phân giải, họ màu, ảnh nhiều biển và bbox sát mép được lưu trong `candidate_breakdown_summary.csv`.
Ngưỡng HSV được tạo từ train, còn các cấu hình RGB/HSV, blur, morphology, hình dạng, Canny và CLAHE được xếp hạng trên validation. CLAHE mặc định tắt; kết quả Stage 2 không khuyến khích bật nếu validation không chứng minh lợi ích.

## HOG + LinearSVC

- Cấu hình tốt nhất theo validation sweep: **{top_text}**, macro-F1={_fmt(best_val_f1)}.
- Cấu hình phát ra tại `hog/hog_config_final.json`: `{json.dumps(hog_config, ensure_ascii=False)}`.
- Quyết định: {hog_config.get('decision_vi', 'Chưa có quyết định cấu hình.')}
- Top-15 cặp nhầm lẫn:

{top_confusions}

- Cặp nhầm lẫn giới hạn tốc độ 38–41 và cặp trái/phải được tách riêng:

{targeted_table}

- Pilot 100 ảnh có thể thiếu lớp nên không đại diện đủ cho 52 lớp.

## Đề xuất Giai đoạn 4

{recommendation} {recall_limit} Nên rà thủ công `fp_analysis/fp_review.csv` trước khi biến các proposal unmatched thành hard-negative; một phần có thể là biển thật ngoài taxonomy.

## Giới hạn và ghi chú chạy

- Kết quả hiện phản ánh cấu hình/mẫu ảnh được chạy; nếu chạy pilot `--max_images 100`, đây là khả thi kỹ thuật, không phải đánh giá cuối cùng trên toàn bộ dataset.
- Ngưỡng màu được hiệu chỉnh trên một nguồn video; có thể suy giảm khi khác camera, thời tiết, phản xạ, che khuất hoặc biển bị cắt mép.
- Mã họ biển chỉ là giả thuyết; crop nhỏ, lớp hiếm và nền cùng màu làm giảm độ tin cậy của contour.
- Thời gian xử lý / các ảnh bị bỏ qua được ghi trong `outputs/*.log` và các file lỗi sau đây: {error_note}.
- Test chỉ được chạy nếu pipeline được gọi với `--final`; không dùng kết quả test để chọn ngưỡng, ablation hay cấu hình HOG.

## Hình minh họa

{chr(10).join(f'- `figures/{name}`' for name in figures) if figures else '- Chưa có hình.'}

"""
    out = OUTPUT_DIR / "stage3_report.md"
    out.write_text(report, encoding="utf-8")
    LOGGER.info(
        "Báo cáo Stage 3 hoàn tất: %d ảnh train/val, %d bbox, recall@.5=%s.",
        train_val_images, bbox_count, _fmt(at05["recall"]) if at05 is not None else "N/A",
    )


if __name__ == "__main__":
    main()
