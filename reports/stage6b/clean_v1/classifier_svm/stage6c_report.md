# Stage 6C — Clean 52-class SVM

- Phạm vi: classification độc lập trên `clean_v1`; chỉ đọc crop từ `classification/64/train` và `classification/64/val`.
- Train: **4.755 crops / 52 lớp**. Validation: **802 crops / 43 lớp có ground truth**. Không đọc test/unknown.
- Preprocessing: BGR crop → RGB → resize 32×32 bằng INTER_AREA → float32 chia 255 → flatten C-order (3.072 features).
- Model baseline: SVC RBF, C=1, gamma=scale, class_weight=None, không PCA, không probability calibration.
- Validation chỉ dùng để đánh giá; không HPO và không fit scaler/preprocessing học tham số.

## Metrics validation

| Metric | Giá trị |
|---|---:|
| Accuracy | 0.6858 |
| Macro precision (43 lớp có GT) | 0.6471 |
| Macro recall (43 lớp có GT) | 0.5953 |
| Macro F1 (43 lớp có GT) | 0.5731 |
| Weighted precision | 0.7345 |
| Weighted recall | 0.6858 |
| Weighted F1 | 0.6705 |
| Validation inference (802 crops) | 5.6187 giây |
| Inference trung bình/crop | 0.007006 giây |
| Training fit | 10.7176 giây |
| Train preprocessing | 1.3327 giây |
| Validation preprocessing | 0.2275 giây |

Macro metrics chỉ tính trên 43 lớp có validation ground truth. 9 lớp không có validation sample được ghi `N/A` trong `classification_report.csv`; kết quả không đại diện cho validation đầy đủ 52 lớp.

## Nhầm lẫn nổi bật

| True class | Predicted class | Số mẫu |
|---|---|---:|
| 5 — Intersection with a non-priority road | 0 — Pedestrian Crossing | 26 |
| 13 — Slow Down | 6 — Danger zone on the left | 26 |
| 13 — Slow Down | 5 — Intersection with a non-priority road | 19 |
| 36 — No Straight and Right Turn | 23 — No Two or Three-wheeled Vehicles | 11 |
| 32 — No Right Turn | 39 — Speed limit (60km/h) | 9 |
| 14 — No Trucks Allowed | 34 — No Containers Allowed | 8 |
| 18 — No Passenger Cars and Trucks | 41 — Speed limit (40km/h) | 7 |
| 22 — Uneven Road | 0 — Pedestrian Crossing | 7 |
| 41 — Speed limit (40km/h) | 39 — Speed limit (60km/h) | 7 |
| 15 — Narrow Road on the Right | 0 — Pedestrian Crossing | 6 |

Xem `top_confusions.csv` để biết tất cả cặp nhầm có count > 0; `confusion_matrix.csv/png` lưu ma trận cố định 52×52.

## Kiểm tra dữ liệu và model

- Crop train/val: 4755/802; mỗi file khớp manifest, class mapping, kích thước 64×64 và MD5 integrity.
- Duplicate MD5 crops: 0; group overlap train/validation: 0.
- Model được lưu rồi nạp lại qua `load_model()`; prediction mẫu khớp model đang chạy.
- Model SHA-256: `e527e492004a04e55bf3b3c81e47f33cad12746035203d9c6eb3fa0c45246e6c`.
- Không truy cập test/unknown; không sửa dataset; không dùng Candidate Generator hoặc Background Gate.

## API tái sử dụng

```python
from traditional_ml.clean_v1_classifier import load_model, predict
classifier = load_model()
prediction = predict(bgr_crop, classifier)
print(prediction.class_id, prediction.class_name, prediction.decision_score)
```

## Bước tiếp theo đề xuất

1. Rà soát class-wise metrics và các cặp nhầm; cân nhắc một so sánh `class_weight='balanced'` hoặc vài cấu hình C/gamma nhỏ, không mở rộng HPO.
2. Nếu classifier được chấp nhận, tích hợp vào pipeline detection sau khi Candidate Generator được cải thiện/đánh giá lại; phase này không đánh giá detection.
