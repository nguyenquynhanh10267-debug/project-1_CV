# Stage 6B — Giai đoạn B: Baseline SVM toàn bộ train

- Chỉ fit trên train crops hợp lệ theo crop audit; không mở validation/test.
- Không huấn luyện lại hay ghi đè model pilot Stage 4.

## Thiết lập

- Train samples: **5,903**; class: **52** (ID 0–51).
- Preprocessing: BGR crop → RGB → resize 32×32 (`INTER_AREA`) → row-major Flatten → float32 [0,1].
- SVM: RBF, C=1.0, gamma=scale, class_weight=balanced, không PCA/scaler.
- Background: không được gán vào crop classification; model này có đúng 52 class biển.
- Hash tập train theo class/filename/MD5: `ed21496284506e8c32d9c643506b2c9cb810c78f77a16ab505011829703e4c3e`.

## Thời gian

- Preprocessing: 1.743 giây.
- Fit SVM: 23.114 giây.

## Phân bố train

- Lớp ít nhất: 3 mẫu; lớp nhiều nhất: 797 mẫu.
- Đếm từng class được lưu trong `baseline_training_metadata.json`.

## Artifact

- Model: `models\stage6b\svm_baseline_model.joblib`.
- SHA-256 model: `7bcdd24393fb49a759e272856cf2f5b8743e70a26bb7166bb6d6db38c2806d6f`.
- Mapping: `models\stage6b\class_mapping.json`.
- Preprocessing: `models\stage6b\preprocessing_config.json`.
- Metadata: `models\stage6b\model_metadata.json`.

Đây là baseline cố định để so sánh. Chưa dùng validation để lựa chọn hyperparameter; chưa chạy hyperparameter search hoặc end-to-end detection.
