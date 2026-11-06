# Stage 6B — Giai đoạn D: Classification evaluation

- Chỉ đánh giá trên 1.005 validation crops đã audit; không fit/retrain model.
- Không truy cập test.
- Macro/weighted metrics tính trên 45 lớp có ground truth validation; 7 lớp không có ground truth được ghi N/A ở per-class report.
- Confusion matrix có đủ 52×52 lớp theo ID 0..51.

## Baseline và coarse-selected model

| Model | Accuracy | Macro precision | Macro recall | Macro-F1 | Weighted precision | Weighted recall | Weighted-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RBF C=1, gamma=scale (baseline) | 0.7134 | 0.7442 | 0.7264 | 0.6991 | 0.7721 | 0.7134 | 0.7044 |
| RBF C=10, gamma=scale (coarse-selected) | 0.7711 | 0.7926 | 0.7485 | 0.7286 | 0.8354 | 0.7711 | 0.7657 |

- Validation preprocessing: 0.283s.
- Baseline model prediction: 9.262s.
- Coarse-selected model prediction: 7.861s.

## Artifact

- Metrics: `reports\stage6b\classification_metrics.csv`.
- Classification report của selected model: `reports\stage6b\classification_report.csv`.
- Per-class metrics cho baseline và selected: `reports\stage6b\per_class_metrics.csv`.
- Confusion matrix 52×52: `reports\stage6b\confusion_matrix.csv`.
- Confusion matrix visualization: `reports\stage6b\confusion_matrix.png`.

Model được chọn vẫn là kết quả coarse search (`rbf_c10_gamma_scale_balanced`); chưa chạy end-to-end detection hoặc đóng gói model cuối.
