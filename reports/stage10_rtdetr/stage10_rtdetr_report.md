# Stage 10 — RT-DETR-L (Vision Transformer Detector) trên clean_v1

- **Weights (`best.pt`):** `models/rtdetr/clean_v1/rtdetr_l/weights/best.pt` (`63.35 MiB`, `32,912,936` tham số, SHA-256 `cc2f8efd38238db4...`)
- **Best Epoch (Colab T4):** 40/50
- **Thời gian chạy thực tế trên Google Colab GPU:** **~2 giờ 55 phút (~175 phút tổng cộng)** — gồm **~45 phút tinh chỉnh siêu tham số (HPO)** + **~2 giờ 10 phút huấn luyện chính thức 50 epochs** (`7868.7s` ≈ `131.1 phút` trong `results.csv`)
- **Ultralytics Validation Metrics:** **mAP@0.5 = 84.85%**, **mAP@0.5:0.95 = 66.02%** (Precision 84.80%, Recall 81.58%)

## Kết quả Tinh chỉnh Siêu tham số (Giai đoạn 1 — HPO Screening)

| Trial | Best Epoch | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Thời gian |
|---|---:|---:|---:|---:|---:|---:|
| `trial_1_ultralytics_default` | 10 | 74.44% | 66.30% | **75.20%** | **58.14%** | 1456.9s |
| `trial_3_adamw_lr2e4_geom_aug` | 10 | 42.73% | 24.49% | **20.64%** | **13.93%** | 1459.4s |
| `trial_2_adamw_lr1e4_noflip` | 9 | 36.47% | 17.95% | **8.43%** | **4.51%** | 1460.0s |

## Kết quả Detection End-to-End đồng nhất Stage 6E (355 ảnh, 805 GT boxes, IoU >= 0.5, `conf=0.25`)

| Metric | Giá trị |
|---|---:|
| Predictions / TP / FP / FN | 1095 / 725 / 370 / 80 |
| Micro Precision / Recall / F1 | 0.6621 / 0.9006 / 0.7632 |
| Macro Precision / Recall / F1 (43 lớp) | 0.6829 / 0.8751 / 0.7362 |
| Tốc độ suy luận trên CPU | 511.0 ms/ảnh (1.96 FPS) |
