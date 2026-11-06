# Stage 6C.1 — Balanced SVM comparison

- So sánh có kiểm soát trên cùng 4.755 train crops và 802 validation crops clean_v1; không chạy detection, HPO hoặc Candidate Generator.
- Baseline là model Stage 6C đã lưu và được nạp lại; không huấn luyện lại baseline.
- Chỉ fit thêm một cấu hình: `SVC(RBF, C=1, gamma=scale, class_weight='balanced')`.
- Hai cấu hình dùng chung feature matrix RGB 32×32, INTER_AREA, float32 /255, flatten C-order (3072); không PCA.
- Macro metrics tính trên 43 lớp có validation GT; 9 lớp vắng mặt ghi `N/A` trong classification reports.

## Metrics trên cùng validation

| Metric | Baseline | Balanced | Chênh lệch |
|---|---:|---:|---:|
| Accuracy | 0.6858 | 0.7057 | +0.0200 |
| Macro Precision | 0.6471 | 0.7223 | +0.0752 |
| Macro Recall | 0.5953 | 0.7129 | +0.1176 |
| Macro-F1 | 0.5731 | 0.6845 | +0.1115 |
| Weighted Precision | 0.7345 | 0.7510 | +0.0165 |
| Weighted Recall | 0.6858 | 0.7057 | +0.0200 |
| Weighted-F1 | 0.6705 | 0.6944 | +0.0239 |

## Thời gian

- Preprocessing chung thực hiện lần này: train 1.277s, validation 0.217s; cùng feature matrix được dùng để predict cả hai model và fit balanced.
- Training baseline (lịch sử từ Stage 6C metadata, không train lại): 10.718s.
- Training balanced (đo trong thí nghiệm): 15.746s.
- Inference baseline: 5.485s / 802 crops (146.2 crops/s).
- Inference balanced: 7.020s / 802 crops (114.2 crops/s).

## Các lớp ít mẫu train

Nhóm được xác định từ crop count train: <=10 (rất ít), 11–30 (ít), >30 (nhiều hơn). Bảng nhóm tính trung bình macro chỉ trên lớp trong nhóm có validation GT; lớp vắng GT không được gán điểm.

| Nhóm train | Số lớp toàn bộ | Lớp có val GT | Recall baseline → balanced | F1 baseline → balanced |
|---|---:|---:|---:|---:|
| Very few (<=10 train) | 7 | 4 | 0.250 → 0.750 | 0.250 → 0.711 |
| Few (11-30 train) | 13 | 10 | 0.353 → 0.657 | 0.417 → 0.666 |
| More (>30 train) | 32 | 29 | 0.726 → 0.727 | 0.672 → 0.687 |

- Recall tăng ở 13 lớp và giảm ở 9 lớp có validation GT.
- F1 tăng ở 18 lớp và giảm ở 12 lớp có validation GT.
- Các lớp tăng recall rõ nhất: 1 (Equal-level Intersection, +1.000), 14 (No Trucks Allowed, +1.000), 15 (Narrow Road on the Right, +1.000), 43 (Low Clearance, +1.000), 24 (Customs Checkpoint, +0.400), 31 (Road with Surveillance Camera, +0.333), 26 (Obstacle on the Road, +0.286), 36 (No Straight and Right Turn, +0.206), 22 (Uneven Road, +0.158), 50 (Danger zone on the right, +0.125), 41 (Speed limit (40km/h), +0.103), 37 (Intersection with T-Junction, +0.100).
- Các lớp giảm recall rõ nhất: 39 (Speed limit (60km/h), -0.286), 6 (Danger zone on the left, -0.111), 10 (No Stopping and No Parking, -0.093), 13 (Slow Down, -0.061), 7 (No Left Turn, -0.059), 45 (One-way street, -0.050), 18 (No Passenger Cars and Trucks, -0.033), 5 (Intersection with a non-priority road, -0.031), 46 (No Parking, -0.021).
- Các lớp tăng F1 rõ nhất: 1 (Equal-level Intersection, +1.000), 15 (Narrow Road on the Right, +1.000), 14 (No Trucks Allowed, +0.842), 43 (Low Clearance, +0.667), 34 (No Containers Allowed, +0.444), 31 (Road with Surveillance Camera, +0.300), 24 (Customs Checkpoint, +0.233), 17 (No U-Turn, +0.167), 36 (No Straight and Right Turn, +0.161), 26 (Obstacle on the Road, +0.153), 22 (Uneven Road, +0.151), 37 (Intersection with T-Junction, +0.128).
- Các lớp giảm F1 rõ nhất: 50 (Danger zone on the right, -0.215), 40 (Speed limit (80km/h), -0.133), 46 (No Parking, -0.086), 13 (Slow Down, -0.067), 7 (No Left Turn, -0.045), 10 (No Stopping and No Parking, -0.044), 32 (No Right Turn, -0.040), 45 (One-way street, -0.028), 18 (No Passenger Cars and Trucks, -0.028), 5 (Intersection with a non-priority road, -0.022), 12 (Lane Allocation, -0.021), 49 (No U-Turn and No Left Turn, -0.020).

## Top 20 nhầm lẫn của Balanced

| True class | Predicted class | Balanced | Baseline cùng cặp |
|---|---|---:|---:|
| 5 — Intersection with a non-priority road | 0 — Pedestrian Crossing | 22 | 26 |
| 13 — Slow Down | 6 — Danger zone on the left | 19 | 26 |
| 13 — Slow Down | 5 — Intersection with a non-priority road | 15 | 19 |
| 10 — No Stopping and No Parking | 46 — No Parking | 9 | 0 |
| 13 — Slow Down | 48 — Level Crossing with Barriers | 8 | 5 |
| 13 — Slow Down | 50 — Danger zone on the right | 8 | 0 |
| 32 — No Right Turn | 23 — No Two or Three-wheeled Vehicles | 7 | 1 |
| 22 — Uneven Road | 0 — Pedestrian Crossing | 6 | 7 |
| 25 — Motorcycles Only | 41 — Speed limit (40km/h) | 6 | 6 |
| 36 — No Straight and Right Turn | 23 — No Two or Three-wheeled Vehicles | 6 | 11 |
| 39 — Speed limit (60km/h) | 40 — Speed limit (80km/h) | 6 | 0 |
| 13 — Slow Down | 26 — Obstacle on the Road | 5 | 1 |
| 18 — No Passenger Cars and Trucks | 2 — No Entry | 4 | 5 |
| 18 — No Passenger Cars and Trucks | 32 — No Right Turn | 4 | 1 |
| 32 — No Right Turn | 41 — Speed limit (40km/h) | 4 | 5 |
| 37 — Intersection with T-Junction | 10 — No Stopping and No Parking | 4 | 5 |
| 46 — No Parking | 10 — No Stopping and No Parking | 4 | 3 |
| 4 — Intersection | 5 — Intersection with a non-priority road | 3 | 3 |
| 18 — No Passenger Cars and Trucks | 41 — Speed limit (40km/h) | 3 | 7 |
| 26 — Obstacle on the Road | 0 — Pedestrian Crossing | 3 | 2 |

## Quy tắc chọn mô hình và kết luận

- Tiêu chí thực tiễn đã định trước trong script: chọn Balanced nếu Macro-F1 tăng ít nhất 0,02, recall trung bình nhóm <=30 train tăng, và Accuracy/Weighted-F1 không giảm quá 0,03; chọn Baseline nếu Macro-F1 hoặc recall nhóm ít mẫu không tăng; trường hợp còn lại là chưa đủ bằng chứng.
- **Kết luận: Chọn Balanced.** Balanced tăng Macro-F1 ít nhất 2 điểm phần trăm, cải thiện recall trung bình ở nhóm ít mẫu và làm giảm Accuracy/Weighted-F1 không quá 3 điểm phần trăm.
- Δ Accuracy=+0.0200; Δ Macro-F1=+0.1115; Δ Weighted-F1=+0.0239.
- Đây là một validation split duy nhất; kết luận không phải kiểm định ý nghĩa thống kê và không thay thế đánh giá độc lập.

## Tính toàn vẹn và model

- Đã kiểm tra 4.755/802 crop theo manifest, class mapping từng lớp, integrity MD5, ảnh 64×64, không duplicate hash và không group overlap.
- Không đọc test/unknown; không sửa clean dataset/candidate generator; không chạy detection.
- Baseline SHA-256: `e527e492004a04e55bf3b3c81e47f33cad12746035203d9c6eb3fa0c45246e6c`.
- Balanced SHA-256: `daaf515596f291471ef5922cfbeb3d4c9a60ae38db925bed3d272e73eb3e3c82`.
- Balanced model được load lại bằng `SVMClassifier(model_dir=...)`; prediction kiểm tra khớp model đang trong bộ nhớ.

## Artifacts

- `metrics_comparison.csv`, `classification_report_baseline.csv`, `classification_report_balanced.csv`.
- `confusion_matrix_balanced.csv/png`, `top_confusions.csv`, `per_class_comparison.csv`, `few_shot_group_metrics.csv`.
- `metrics_and_rare_class_comparison.png`, `stage6c1_report.md`.
- Model bundle: `models\stage6c\clean_v1_balanced`.
