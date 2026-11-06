# Stage 6B — Clean data reset & reproducible pipeline

## Dataset sạch được chuẩn bị

- Bản dữ liệu mới: `data\processed\clean_v1`.
- Chỉ gồm filename thuộc `train_files.txt` và các split hiện tại train/val; không đọc nội dung ảnh test.
- Loại toàn bộ filename `test_files.txt`, provenance unknown và ảnh train gốc hiện nằm trong split test mới.
- Train: **1839 ảnh / 4848 bbox / 4755 crop**.
- Validation: **355 ảnh / 805 bbox / 802 crop**.
- 52 class ID giữ nguyên; train crop chứa đủ 52 lớp. Group train/validation disjoint.
- Validation crop bao phủ **43/52 lớp**; không có crop lớp ID 20, 21, 27, 29, 33, 42, 44, 48, 51. Train crop imbalance max/min=317.50 (2–635).
- Detection manifest được đối chiếu bbox count từng ảnh, kích thước ảnh và biên bbox; bbox không hợp lệ: 0.
- MD5 duplicate groups: images=0, crops=0.
- Ảnh/crop được kiểm tra decode và integrity: 7,751; file thiếu/corrupt: 0.
- Không chạy training, inference hoặc HPO.

## Audit thành phần cũ

| Thành phần | Bằng chứng provenance | Quyết định |
|---|---|---|
| Candidate generator code (`src/image_processing.py`) | Thuật toán HSV-mask/contour/geometry/NMS là code deterministic, không có state học được | Có thể tái sử dụng implementation; kiểm tra lại tham số trên clean validation |
| HSV thresholds (`models/classical_cv/pilot/hsv_thresholds.yaml`) | YAML ghi `source_split=train`, `source_images=70`, nhưng không lưu danh sách 70 filename để xác nhận provenance | Không chấp nhận làm cấu hình chính thức; tạo/tái chọn từ clean train và chỉ đánh giá bằng clean validation |
| Candidate SVM Stage 4 (`models/classical_cv/flatten_v2/pilot/candidate_svm.joblib`) | `candidate_training_samples.csv`: 988 training records; 251 record có nguồn original-test, gồm foreground/background records | Không tái sử dụng model/scaler/PCA/config đã fit; huấn luyện background gate mới từ clean train |
| Flatten + SVM Stage 6B (`models/stage6b/svm_selected_model.joblib`) | Cũ fit trên 5.903 crop, trong đó 1.148 từ original-test; 203/1.005 validation crop cũng từ original-test | Không tái sử dụng model/HPO/evaluation; chạy lại từ đầu trên clean manifests |
| Preprocessing RGB 32×32 (`src/traditional_ml/preprocessing.py`) | Deterministic resize/convert/flatten/scaling; không có scaler/PCA học từ data | Có thể tái sử dụng code và cấu hình làm baseline, sau khi kiểm thử trên clean bundle |
| Class mapping (`data/processed/metadata/class_mapping.csv`) | Class ID 0–51 và tên lớp là taxonomy ổn định; các count trong mapping cũ phụ thuộc split nhiễm | Giữ ID/name; đã tạo lại counts cho 52 lớp trong clean dataset |
| Candidate generator geometric config | Không phải model learned, nhưng các lựa chọn Stage 4/5 dùng validation có nguồn test gốc | Chỉ giữ code/giá trị làm điểm khởi đầu; xác nhận lại trên clean train/validation |

Stage 4 candidate classifier cũ không được dùng làm background gate. Candidate SVM cũ có 251/988 record từ ảnh test gốc. Threshold YAML không có filename đủ để chứng minh độc lập với test.

## Cấu trúc và artifact phiên bản mới

- Dataset: `data/processed/clean_v1/` (`detection/images/{train,val}`, `classification/64/{train,val}`, `metadata/`).
- Manifests: `metadata/image_manifest.csv`, `metadata/detection_manifest.csv`, `metadata/classification_manifest.csv`, `metadata/class_mapping.csv`, `metadata/file_integrity.csv`, `metadata/dataset_metadata.json`.
- Model mới đề xuất: `models/classical_cv/clean_v1/candidate_gate/` và `models/stage6b/clean_v2/`; không ghi đè model pilot hoặc Stage 6B cũ.
- Báo cáo mới đề xuất: `reports/stage6b/clean_v1/`; báo cáo hiện tại `reports/stage6b/` giữ nguyên và được xem là contaminated by original-test provenance.

## Thứ tự thực hiện đề xuất sau xác nhận

1. Chốt `clean_v1` manifests; audit class imbalance, bbox policy, crop integrity và hash/duplicate policy.
2. Đánh giá candidate-generator baseline trên clean train/validation; giữ thuật toán, chỉ thay đổi tham số nếu có bằng chứng validation sạch.
3. Sinh foreground/background candidate samples chỉ từ clean train; định nghĩa vùng ambiguous/negative trước khi fit.
4. Huấn luyện background gate mới và lưu riêng trong `models/classical_cv/clean_v1/candidate_gate/`.
5. Huấn luyện Flatten + SVM từ 4.755 train crops sạch; HPO trên 802 validation crops, không dùng validation để fit preprocessing.
6. Chạy classification evaluation; khóa cấu hình/model trước khi E2E.
7. Đánh giá end-to-end trên clean validation với evaluator cố định, sau xác nhận riêng.

## Rủi ro và giới hạn còn lại

- Validation sạch chỉ có 355 ảnh và 802 crop; class coverage/mất cân bằng cần được xem xét trước khi HPO.
- 358 ảnh original-train hiện ở split test mới bị loại theo yêu cầu; chúng không được kéo vào clean train/validation.
- 16 ảnh unknown trong current train và 6 trong current val bị loại. Nguồn gốc 25 unknown toàn manifest chưa được giải quyết.
- HSV YAML không lưu danh sách source filename; provenance của từng mẫu pixel không thể khôi phục từ artifact hiện tại.
- MD5 duplicate được tính lại trên clean images/crops; pHash không tính lại. Group metadata train/val đang disjoint.
- Chưa xác minh lại completeness/đúng nhãn trên pixel toàn bộ ảnh; giữ nguyên annotations đã audit, không tự sửa nhãn.
- Toàn bộ model, HPO, pilot metrics và Stage 4/5/6 reports cũ cần được giữ lại nhưng không dùng làm kết quả test-independent.

## Xác nhận phạm vi

- `test_accessed=false`; không mở ảnh test, không train, không inference, không HPO.
- Dataset mới chỉ dùng các file được allowlist bằng original-train filenames; mọi file nguồn hiện tại được giữ nguyên.
- Bằng chứng provenance/model: `data/processed/metadata/split_manifest.csv`, `data/raw/vietnam_traffic_sign/split_dataset/{train_files.txt,test_files.txt}`, `reports/preprocessing/tables/classification_manifest.csv`, `data/interim/classical_cv/flatten_v2/pilot/candidate_training_samples.csv`, `data/processed/flatten_v2/pilot/selected_source_images.csv`, và metadata model/config hiện hành.
