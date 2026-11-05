# Báo cáo Giai đoạn 3 — Xử lý ảnh truyền thống

## Phạm vi và dữ liệu

- Tập train/validation có 2756 ảnh (train 2300, validation 456); Stage 3 đã đánh giá 30 ảnh validation trong lần chạy này; số lớp: 52; bbox train/val trong annotations: 7031.
- Thời gian pilot: 701.4 giây; số ảnh giới hạn: 100; test_access=False.
- Độ sáng, kích thước và metadata ảnh được lấy từ Stage 1. Ảnh/crop test không được nạp khi chưa bật `--final`.
- Ngưỡng HSV được ước lượng từ train: `{"red": {"h_ranges": [[1, 18], [163, 179]], "s_min": 48, "v_min": 61, "sampled_pixels": 142690}, "blue": {"h_ranges": [[101, 132]], "s_min": 49, "v_min": 69, "sampled_pixels": 67743}, "yellow": {"h_ranges": [[10, 41]], "s_min": 47, "v_min": 53, "sampled_pixels": 75591}}`. Ngưỡng không được học từ validation hoặc test.
- Số crop đã phân tích màu: 151. Các lớp mâu thuẫn với giả thuyết họ/màu: không ghi nhận lớp mâu thuẫn theo tiêu chí tự động. Đây là kiểm tra gợi ý, không coi tiền tố mã lớp là ground truth màu.
- `color_stats.csv` lưu tỷ lệ màu trên crop; `bbox_color_coverage`, `context_color_coverage` và `color_contrast` là proxy đo trên bbox gốc so với vành nền 20%.

## Trả lời 4 câu hỏi bằng số liệu

1. **Tách biển khỏi nền:** Trên validation (30 ảnh trong lần chạy này), recall@IoU=0.3 là 0.568, precision@0.3 là 0.023; recall@0.5 là 0.419, precision@0.5 là 0.017. Coverage GT với IoU≥0.3 là 0.568. Có 1810 proposal / 74 bbox GT ở validation tại IoU .5; trung bình 60.333 proposal/ảnh.
2. **Ánh sáng yếu:** recall@IoU .5 theo nhóm: tối 0.429, bình thường 0.472, sáng 0.500.
3. **Vật cùng màu / dương tính giả:** có 40 proposal được đưa vào phiếu rà soát FP; 40 chưa được người gán nhãn. Bảng `fp_review.csv` có các nhóm nhiễu gợi ý và lựa chọn riêng “biển thật chưa có nhãn”; vì chưa được rà tay, precision hiện tại có thể tính nhầm biển chưa gán nhãn là FP.
4. **Biển nhỏ:** recall@IoU .5 theo kích thước cạnh bbox (tọa độ gốc):

| Nhóm cạnh bbox (px) | Recall@IoU .5 |
| --- | --- |
| <16 — khó kỳ vọng | 0.176 |
| 16-32 | 0.472 |
| 32-64 | 0.603 |
| >64 | 0.639 |

Các bbox có cạnh <16 px được giữ thành nhóm riêng, không dùng làm ngưỡng kỳ vọng phát hiện.

### Độ đánh đổi theo ngân sách proposal

Trong phép thử top-K theo score trên validation, K=5 có F1=0.145, recall=0.216, precision=0.109; đây chỉ là mức tham khảo, cần chọn lại sau rà soát FP.

| top_k_per_image | iou | n_predictions | n_ground_truth | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | 0.5 | 147 | 74 | 0.109 | 0.216 | 0.145 |
| 10 | 0.5 | 290 | 74 | 0.079 | 0.311 | 0.126 |
| 20 | 0.5 | 570 | 74 | 0.044 | 0.338 | 0.078 |
| 40 | 0.5 | 1102 | 74 | 0.026 | 0.392 | 0.049 |
| 60 | 0.5 | 1514 | 74 | 0.019 | 0.392 | 0.037 |
| 100 | 0.5 | 1785 | 74 | 0.017 | 0.419 | 0.033 |

## Ablation proposal

| iou | color_space | blur | morphology | filter_mode | clahe_v | adaptive_brightness | recall | precision | candidates_per_image | ms_per_image |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.3 | RGB | True | False | color | False | False | 0.635 | 0.032 | 49.2 | 23.235 |
| 0.3 | RGB | True | False | color | False | True | 0.635 | 0.032 | 49.2 | 23.646 |
| 0.3 | RGB | True | False | shape | False | False | 0.635 | 0.032 | 49.2 | 23.395 |
| 0.3 | RGB | True | False | shape | False | True | 0.635 | 0.032 | 49.2 | 23.245 |
| 0.3 | HSV | False | True | shape | False | False | 0.635 | 0.024 | 64.7 | 14.4 |
| 0.3 | HSV | False | True | color | False | False | 0.635 | 0.024 | 64.733 | 14.096 |
| 0.5 | HSV | False | False | canny | False | False | 0.419 | 0.017 | 60.333 | 22.571 |
| 0.5 | HSV | False | False | canny | False | True | 0.419 | 0.017 | 60.8 | 22.581 |
| 0.5 | HSV | False | False | shape | False | False | 0.419 | 0.016 | 66.333 | 19.341 |
| 0.5 | HSV | False | False | shape | False | True | 0.419 | 0.015 | 66.967 | 19.758 |
| 0.5 | HSV | False | False | color | False | False | 0.419 | 0.015 | 67.533 | 19.509 |
| 0.5 | HSV | False | False | color | False | True | 0.419 | 0.015 | 68.133 | 19.298 |

Recall theo điều kiện ảnh:

| Nhóm sáng | Recall@IoU .5 |
| --- | --- |
| tối | 0.429 |
| bình thường | 0.472 |
| sáng | 0.500 |

Các breakdown theo độ phân giải, họ màu, ảnh nhiều biển và bbox sát mép được lưu trong `candidate_breakdown_summary.csv`.
Ngưỡng HSV được tạo từ train, còn các cấu hình RGB/HSV, blur, morphology, hình dạng, Canny và CLAHE được xếp hạng trên validation. CLAHE mặc định tắt; kết quả Stage 2 không khuyến khích bật nếu validation không chứng minh lợi ích.

## HOG + LinearSVC

- Cấu hình tốt nhất theo validation sweep: **64×64, orientations=12, cell=16, block=2, input=gray_hsv, C=0.1**, macro-F1=0.462.
- Cấu hình phát ra tại `hog/hog_config_final.json`: `{"size": 64, "orientations": 12, "pixels_per_cell": [16, 16], "cells_per_block": [2, 2], "block_norm": "L2-Hys", "input_type": "gray_hsv", "C": 0.1, "validation_macro_f1": 0.4624567474048443, "group_cv_improvement_over_default": 0.08683186689549571, "decision_vi": "Thay mặc định: Group CV macro-F1 cải thiện 0.0868 (>0.01)."}`.
- Quyết định: Thay mặc định: Group CV macro-F1 cải thiện 0.0868 (>0.01).
- Top-15 cặp nhầm lẫn:

| true_class_id | pred_class_id | count |
| --- | --- | --- |
| 22 | 5 | 2 |
| 23 | 34 | 2 |
| 4 | 5 | 1 |
| 5 | 13 | 1 |
| 10 | 41 | 1 |
| 5 | 15 | 1 |
| 13 | 5 | 1 |
| 13 | 8 | 1 |
| 18 | 49 | 1 |
| 0 | 1 | 1 |
| 21 | 15 | 1 |
| 22 | 43 | 1 |
| 23 | 10 | 1 |
| 23 | 7 | 1 |
| 23 | 16 | 1 |

- Cặp nhầm lẫn giới hạn tốc độ 38–41 và cặp trái/phải được tách riêng:

| true_class_id | pred_class_id | count |
| --- | --- | --- |
| 21 | 15 | 1 |

- Pilot 100 ảnh có thể thiếu lớp nên không đại diện đủ cho 52 lớp.

## Đề xuất Giai đoạn 4

Chưa nên dựa riêng vào proposal màu làm detector; cần cải thiện recall hoặc dùng bộ sinh proposal bổ sung trước SVC. Recall proposal@IoU=0.5 là 0.419; đây là trần thực tế gần đúng cho detector phân lớp phía sau trên cùng proposal. Nên rà thủ công `fp_analysis/fp_review.csv` trước khi biến các proposal unmatched thành hard-negative; một phần có thể là biển thật ngoài taxonomy.

## Giới hạn và ghi chú chạy

- Kết quả hiện phản ánh cấu hình/mẫu ảnh được chạy; nếu chạy pilot `--max_images 100`, đây là khả thi kỹ thuật, không phải đánh giá cuối cùng trên toàn bộ dataset.
- Ngưỡng màu được hiệu chỉnh trên một nguồn video; có thể suy giảm khi khác camera, thời tiết, phản xạ, che khuất hoặc biển bị cắt mép.
- Mã họ biển chỉ là giả thuyết; crop nhỏ, lớp hiếm và nền cùng màu làm giảm độ tin cậy của contour.
- Thời gian xử lý / các ảnh bị bỏ qua được ghi trong `outputs/*.log` và các file lỗi sau đây: không phát sinh file lỗi ảnh.
- Test chỉ được chạy nếu pipeline được gọi với `--final`; không dùng kết quả test để chọn ngưỡng, ablation hay cấu hình HOG.

## Hình minh họa

- `figures/candidate_ablation.png`
- `figures/canny_comparison.png`
- `figures/color_by_brightness.png`
- `figures/hog_visualization.png`
- `figures/hsv_by_brightness.png`
- `figures/hsv_by_family.png`
- `figures/hsv_histograms.png`
- `figures/morphology_canny_comparison.png`
- `figures/morphology_comparison.png`
- `figures/pipeline_0003.jpg.png`
- `figures/pipeline_0069.jpg.png`
- `figures/pipeline_0072.jpg.png`
- `figures/pipeline_0092.jpg.png`
- `figures/pipeline_0104.jpg.png`
- `figures/pipeline_0113.jpg.png`
- `figures/shape_misclassified_crops.png`
- `figures/threshold_comparison.png`

