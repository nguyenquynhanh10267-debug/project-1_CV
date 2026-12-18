# Stage 8 — TrafficSignCNN trên clean_v1

- **Thiết bị huấn luyện:** `cpu`
- **Kiến trúc:** `TrafficSignCNN` (576,212 tham số, `2.21 MiB`, SHA-256 `ad9bd85507666544...`)
- **Huấn luyện:** 30 epochs, batch size 64, AdamW (lr=0.0015), CosineAnnealingLR, best checkpoint tại **Epoch 29**
- **Thời gian huấn luyện:** `737.92s` (12.30 phút)
- **Thời gian suy luận 802 validation crops:** `1.103s` (`726.8 crops/s`, `1.38 ms/crop`)

## 1. Kết quả phân loại trên 802 validation crops (cùng chuẩn Stage 6C.1)

| Metric | Giá trị |
|---|---:|
| Accuracy | 0.9127 |
| Macro Precision (43 lớp có GT) | 0.8791 |
| Macro Recall (43 lớp có GT) | 0.8860 |
| Macro F1 (43 lớp có GT) | 0.8758 |
| Weighted Precision | 0.9311 |
| Weighted Recall | 0.9127 |
| Weighted F1 | 0.9168 |

## 2. Kết quả theo nhóm số mẫu train

| Nhóm train | Lớp có val GT | Macro Recall | Macro F1 |
|---|---:|---:|---:|
| Very few (<=10 train) | 4 | 0.7500 | 0.7500 |
| Few (11-30 train) | 10 | 0.8700 | 0.8490 |
| More (>30 train) | 29 | 0.9102 | 0.9024 |

## 3. Kết quả Detection End-to-End trên 355 ảnh validation (Candidate Gen + Gate + CNN, IoU >= 0.5)

| Metric | Giá trị |
|---|---:|
| Predictions / TP / FP / FN | 1164 / 204 / 960 / 601 |
| Micro Precision / Recall / F1 | 0.1753 / 0.2534 / 0.2072 |
| Macro Precision / Recall / F1 (43 lớp) | 0.2223 / 0.2547 / 0.2137 |
| Thời gian trung bình / ảnh | 0.0372s (26.91 FPS) |

## 4. Biểu đồ đã xuất

- `training_curves.png`
- `confusion_matrix_cnn.png`
- `metrics_and_rare_class_cnn.png`
