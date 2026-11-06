# Stage 6B — Giai đoạn C: Coarse SVM hyperparameter search

- Tất cả cấu hình fit bằng 5.903 train crops; 1.005 validation crops chỉ dùng để tính metric/chọn cấu hình.
- Không đọc test, không dùng PCA/scaler, không thay preprocessing RGB 32×32 Flatten.
- Macro metric tính trên 45 lớp có ground truth ở validation; lớp không có mẫu validation không tham gia macro.
- Ranking: macro-F1 → macro recall → weighted-F1 → accuracy → fit time → validation prediction time.

## Cấu hình tốt nhất trong coarse search

- Cấu hình: **rbf_c10_gamma_scale_balanced** (SVC).
- Validation macro-F1 **0.7286**, macro recall **0.7485**, weighted-F1 **0.7657**, accuracy **0.7711**.
- Thời gian fit **16.518s**; dự đoán validation **7.981s**.

## Kết quả từng cấu hình

| Cấu hình | Kernel | C | Gamma | Class weight | Macro-F1 | Macro recall | Weighted-F1 | Accuracy | Fit (s) | Predict val (s) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| rbf_c10_gamma_scale_balanced | rbf | 10 | scale | balanced | 0.7286 | 0.7485 | 0.7657 | 0.7711 | 16.518 | 7.981 |
| rbf_c100_gamma_scale_balanced | rbf | 100 | scale | balanced | 0.7249 | 0.7440 | 0.7636 | 0.7692 | 16.256 | 7.880 |
| rbf_c1_gamma_scale_balanced_baseline | rbf | 1 | scale | balanced | 0.6991 | 0.7264 | 0.7044 | 0.7134 | 23.114 | 9.429 |
| rbf_c1_gamma_0.01_balanced | rbf | 1 | 0.01 | balanced | 0.6951 | 0.7147 | 0.7099 | 0.7174 | 25.080 | 8.730 |
| linear_c1_balanced | linear | 1 | not_applicable | balanced | 0.6721 | 0.7071 | 0.7463 | 0.7443 | 175.151 | 0.012 |
| rbf_c1_gamma_0.001_balanced | rbf | 1 | 0.001 | balanced | 0.5884 | 0.6576 | 0.6100 | 0.6109 | 34.077 | 10.872 |
| rbf_c1_gamma_scale_unweighted | rbf | 1 | scale | none | 0.5834 | 0.5974 | 0.6773 | 0.6935 | 17.183 | 8.607 |
| rbf_c0.1_gamma_scale_balanced | rbf | 0.1 | scale | balanced | 0.4930 | 0.5647 | 0.5257 | 0.5234 | 55.474 | 13.044 |
| rbf_c1_gamma_0.1_balanced | rbf | 1 | 0.1 | balanced | 0.2037 | 0.1828 | 0.3131 | 0.2766 | 81.621 | 11.144 |

## Artifact

- Thí nghiệm: `reports\stage6b\svm_experiment_results.csv`.
- Model được chọn tạm thời cho giai đoạn D: `models\stage6b\svm_selected_model.joblib`.
- Cấu hình: `models\stage6b\svm_selected_config.json`.
- Đây là lựa chọn dựa trên coarse search; chưa chạy phân tích classification đầy đủ, confusion matrix, end-to-end detection hoặc đóng gói model cuối.
