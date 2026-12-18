# Stage 9 — ResNet18 (Transfer Learning) trên clean_v1

- **Thiết bị huấn luyện:** `cpu`
- **Kiến trúc:** `ResNet18` pretrained ImageNet (11,203,188 tham số, `42.80 MiB`, input `96×96`, SHA-256 `8bf5a01cbb291aa3...`)
- **Huấn luyện:** 15 epochs, batch size 64, AdamW (backbone lr=0.0003, head lr=0.0015), CosineAnnealingLR, best checkpoint tại **Epoch 6**
- **Thời gian huấn luyện:** `959.56s` (15.99 phút)
- **Thời gian suy luận 802 validation crops:** `3.178s` (`252.3 crops/s`, `3.96 ms/crop`)

## 1. Kết quả phân loại trên 802 validation crops (cùng chuẩn Stage 6C.1)

| Metric | Giá trị |
|---|---:|
| Accuracy | 0.9713 |
| Macro Precision (43 lớp có GT) | 0.9276 |
| Macro Recall (43 lớp có GT) | 0.9334 |
| Macro F1 (43 lớp có GT) | 0.9215 |
| Weighted Precision | 0.9805 |
| Weighted Recall | 0.9713 |
| Weighted F1 | 0.9733 |

## 2. Kết quả theo nhóm số mẫu train

| Nhóm train | Lớp có val GT | Macro Recall | Macro F1 |
|---|---:|---:|---:|
| Very few (<=10 train) | 4 | 0.8214 | 0.8611 |
| Few (11-30 train) | 10 | 0.9000 | 0.8467 |
| More (>30 train) | 29 | 0.9603 | 0.9557 |

## 3. Kết quả Detection End-to-End trên 355 ảnh validation (Candidate Gen + Gate + ResNet18, IoU >= 0.5)

| Metric | Giá trị |
|---|---:|
| Predictions / TP / FP / FN | 1164 / 235 / 929 / 570 |
| Micro Precision / Recall / F1 | 0.2019 / 0.2919 / 0.2387 |
| Macro Precision / Recall / F1 (43 lớp) | 0.2581 / 0.2940 / 0.2397 |
| Thời gian trung bình / ảnh | 0.0533s (18.77 FPS) |

## 4. Biểu đồ đã xuất

- `training_curves.png`
- `confusion_matrix_resnet18.png`
- `metrics_and_rare_class_resnet18.png`
