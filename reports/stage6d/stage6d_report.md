# Stage 6D — Background Gate clean_v1

- Phạm vi: huấn luyện binary gate trên candidates từ clean train; đánh giá candidates từ clean validation. Không chạy full detection hoặc tạo visualization.
- Pipeline: Candidate Generator clean HSV đã freeze → Background Gate → (Balanced SVM chưa gọi trong phase này).
- Candidate Generator giữ nguyên: HSV clean_v1, blur 3×3, morphology open/close ellipse 3×3 ×1, min side 12, contour area 18, aspect 0,5–2,0, NMS IoU 0,45.
- Nhãn: positive nếu max IoU≥0,5; negative nếu max IoU<0,3; ignore nếu 0,3≤max IoU<0,5. Ignore bị loại khỏi fit và binary metrics.
- Negative là weak labels: candidate không khớp annotation có thể vẫn chứa biển chưa được gán nhãn; vì vậy precision và negative-removal rate cần diễn giải thận trọng.
- Classifier: linear SVM bằng `SGDClassifier(loss='hinge', penalty='l2')`, `class_weight='balanced'`. Chọn linear/SGD thay RBF vì train có nhiều chục nghìn proposal, 3.072 features và mất cân bằng mạnh; RBF kernel SVC sẽ có chi phí bộ nhớ/thời gian lớn.
- Ngưỡng dự đoán đóng trước validation: decision score ≥0 → Sign, <0 → Background. Không tune threshold trên validation.
- Validation candidate count đã được đọc một lần trước fit để ước lượng khối lượng tính toán; không dùng GT labels, classification metrics hay detection retention khi chọn classifier/threshold.

## Candidate statistics

| Split | Ảnh | GT | Candidates | Positive | Negative | Ignore | GT không có positive candidate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 1839 | 4848 | 82400 | 1838 | 79517 | 1045 | 3019 |
| Validation | 355 | 805 | 17667 | 319 | 17177 | 171 | 486 |

- Tỷ lệ positive/negative train: 0.0231 (1838:79517).
- `candidate_statistics.csv` có tổng hợp split và một dòng cho từng ảnh để xem phân bố proposals.

## Binary classification validation

- Đánh giá trên 17496 candidates có nhãn binary; ignore không tính. Prediction threshold: **0.0** decision score.

| Metric (Sign positive) | Giá trị |
|---|---:|
| Precision | 0.2164 |
| Recall | 0.7524 |
| F1 | 0.3361 |
| PR-AUC (Average Precision) | 0.4331 |
| Candidate binary accuracy | 0.9458 |

Confusion matrix lưu theo thứ tự true/predicted `[Background, Sign]` trong `confusion_matrix.csv`.

## Retention ở mức GT

- Candidate Generator có candidate IoU≥0,5 cho **319/805 GT** trước gate (39.6%).
- Sau gate còn candidate IoU≥0,5 cho **240/805 GT** (29.8% toàn bộ GT; 75.2% trong các GT đã có candidate).
- Gate làm mất **79 GT** vốn có candidate trước gate; thêm 486 GT vốn không có candidate.
- Candidates: 17667 trước → 1164 sau gate; trung bình 49.77 → 3.28 mỗi ảnh.
- Candidate volume giảm 93.4%. Trong candidates negative có nhãn, gate loại 16308/17177 (94.9%) theo weak labels.

## Tính thời gian và tính toàn vẹn

- Fit: 30.43s; train candidate crop/preprocessing: 44.97s.
- Train candidate scan: 37.09s; validation candidate generation/labeling: 8.54s.
- Validation crop preprocessing: 0.70s; decision function: 0.08s.
- Balanced SVM không huấn luyện lại; SHA-256 được ghi trong metadata: `daaf515596f291471ef5922cfbeb3d4c9a60ae38db925bed3d272e73eb3e3c82`.
- Không truy cập original test/unknown; không sửa clean dataset/manifest; không dùng Candidate SVM Stage 4, model Stage 6B cũ, scaler/PCA cũ hay HSV cũ.
- Không chạy Candidate Generator → Gate → Balanced SVM để xuất detection; không sinh ảnh visualization.

## Hạn chế và sẵn sàng Stage 6E

- Nhãn background suy ra từ IoU với annotation, không xác minh ngữ nghĩa toàn ảnh; biển chưa annotate có thể bị gán negative.
- Ignore candidates bị bỏ khỏi classifier metrics, nhưng gate vẫn dự đoán mọi validation proposal để đo tổng số giữ/bỏ và GT retention.
- Candidate Generator chỉ bao phủ một phần GT; gate không thể phục hồi GT không có proposal.
- **Chất lượng gate:** Sign recall 75.2%; GT retention sau gate 29.8%, mất 79 GT có proposal.
- **Sẵn sàng:** model có thể load và chạy độc lập, nhưng chỉ nên tích hợp vào Stage 6E như một ứng viên cần đánh giá trên validation end-to-end; kết quả này chưa chứng minh toàn hệ thống detection hoàn thiện.

## Artifacts

- Model: `models/stage6d/clean_v1/background_gate.joblib`.
- Config/model metadata: `preprocessing_config.json`, `metadata.json`.
- Reports: `candidate_statistics.csv`, `classification_report.csv`, `confusion_matrix.csv`, `validation_metrics.csv`, `detection_retention.csv`, `ground_truth_retention_details.csv`.
