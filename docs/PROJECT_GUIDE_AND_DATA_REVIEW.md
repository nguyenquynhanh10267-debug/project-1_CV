# Tài liệu Tổng quan Dự án, Review Dữ liệu & Giải thích Cấu trúc File (Chuẩn bị Bảo vệ Đồ án)

Tài liệu này giải thích toàn bộ **vai trò của từng thư mục, từng file quan trọng** và **luồng xử lý dữ liệu** trong dự án **Vietnam Traffic Sign Recognition** — giúp bạn nắm chắc mọi chi tiết kỹ thuật khi giảng viên/hội đồng đặt câu hỏi.

---

## 1. Bức tranh tổng thể & Luồng dữ liệu (Data Pipeline)

Dự án giải quyết bài toán nhận diện **52 loại biển báo giao thông Việt Nam** qua 2 nhánh bài toán:
1. **Phân loại ảnh cắt sẵn (Crop Classification):** Đầu vào là ảnh biển báo `64×64` đã cắt đúng khung $\rightarrow$ đoán 1 trong 52 lớp (**SVM**, **Custom CNN**, **ResNet18**).
2. **Phát hiện vật thể trên cảnh đường phố (End-to-End Object Detection):** Đầu vào là ảnh toàn cảnh `960×540` $\rightarrow$ tự tìm vị trí (Bounding Box) và phân loại (**SVM/CNN/ResNet18 kết hợp bộ lọc màu HSV + Background Gate**, **YOLO11n**, và **RT-DETR-L**).

```text
data/raw/vietnam_traffic_sign/ (3,216 ảnh gốc, 8,334 bbox)
        │
        ▼ [Stage 1-2: Audit & Phát hiện rò rỉ dữ liệu]
data/interim/data_audit/ (phát hiện 234 nhóm frame giống nhau nằm vắt 2 tập train/test gốc)
        │
        ▼ [Stage 6B Clean Reset: Loại bỏ ảnh test gốc & unknown để chống Data Leakage]
data/processed/clean_v1/ (BỘ DỮ LIỆU SẠCH CHÍNH THỨC)
  ├── Train: 1,839 ảnh | 4,848 bbox | 4,755 crops (đủ 52 lớp)
  └── Val:     355 ảnh |   805 bbox |   802 crops (43 lớp có GT)
        │
        ├──► [Classifier]  SVM / Custom CNN / ResNet18 ──► models/{svm,cnn,resnet18}/clean_v1/
        └──► [Detector]    clean_v2_yolo + yolo_clean_dataset.zip ──► YOLO11n / RT-DETR-L
                                                                        │
                                                                        ▼
                                                        reports/comparison/ (So sánh 5 model)
```

---

## 2. Review chi tiết thư mục `data/` (Dữ liệu)

### 2.1. `data/raw/vietnam_traffic_sign/` — Dữ liệu gốc (Không bao giờ chỉnh sửa)
- **Vai trò:** Lưu nguyên bản bộ dữ liệu tải từ Kaggle gồm `images/`, `labels/` (định dạng YOLO `.txt`), `split_dataset/` (`train_files.txt`, `test_files.txt`), và danh sách tên lớp (`classes.txt`, `classes_en.txt`, `classes_vie.txt`).
- **Thống kê kiểm định (`data/interim/data_audit/summary.json`):**
  - Tổng cộng **3,216 ảnh** đọc được hợp lệ, **8,334 bounding boxes**, **52 lớp** (`0..51`).
  - Có **29 bbox lỗi** (vượt biên/rỗng), **13 bbox quá nhỏ** (`tiny_bbox`), độ mất cân bằng lớp rất lớn (**tỷ lệ max/min = 343.3 lần**, có 13 lớp dưới 30 ảnh).
  - Đặc biệt: phát hiện **521 nhóm ảnh gần giống nhau theo pHash** (các frame liên tiếp cắt từ cùng video hành trình), trong đó **234 nhóm bị chia vắt ngang giữa train và test gốc** (*Data Leakage*).

### 2.2. `data/interim/` — Dữ liệu trung gian phục vụ kiểm định
- `data/interim/data_audit/`: Chứa các bảng CSV audit chất lượng ảnh gốc (`annotations_clean.csv`, `bbox_errors.csv`, `duplicate_groups.csv`, `tiny_boxes.csv`, `summary.json`).
- `data/interim/classical_cv/`: Kết quả trích xuất đặc trưng tạm của giai đoạn CV cổ điển (Stage 3–5).

### 2.3. `data/processed/` — Dữ liệu đã xử lý
Phân biệt rõ **bộ dữ liệu chính thức (`clean_v1`)** và **các bản tiền xử lý đời đầu**:
- **`data/processed/clean_v1/` ⭐ (QUAN TRỌNG NHẤT — dùng để train/eval cả 5 model):**
  - `detection/images/{train,val}/`: **1,839 ảnh train** và **355 ảnh validation** sạch (tuyệt đối không chạm vào ảnh `test` hay `unknown`, không trùng MD5, các nhóm frame pHash tách biệt hoàn toàn giữa train và val).
  - `classification/64/{train,val}/0..51/`: **4,755 crop train** (đủ 52 lớp) và **802 crop validation** (phủ 43 lớp; 9 lớp không có mẫu validation là `20, 21, 27, 29, 33, 42, 44, 48, 51`). Mỗi crop được cắt vuông có padding và resize về `64×64`.
  - `metadata/`: Chứa toàn bộ file kiểm soát toàn vẹn:
    - `image_manifest.csv`, `detection_manifest.csv`, `classification_manifest.csv`: Danh sách từng ảnh/box/crop, tọa độ pixel, group ID.
    - `class_mapping.csv`: Bảng ánh xạ `class_id (0..51)` ↔ tên tiếng Việt ↔ tên tiếng Anh ↔ số mẫu.
    - `file_integrity.csv` & `dataset_metadata.json`: Mã băm MD5 kiểm định 0 file hỏng, xác nhận `test_accessed: false`.
- **`data/processed/clean_v2_yolo/`:** Nhãn bounding box định dạng YOLO chuẩn hóa (`class_id xc yc w h`) chuyển đổi từ `clean_v1/metadata/detection_manifest.csv` ở Stage 7A.
- **`data/processed/yolo_clean_dataset/` & `yolo_clean_dataset.zip` (~538 MB):** Gói dữ liệu hoàn chỉnh (1,839 ảnh/nhãn train + 355 ảnh/nhãn val + `data.yaml`) được đóng gói và kiểm định CRC/SHA-256 (`src/yolo/prepare_colab_dataset.py`) để mang lên Google Colab train **YOLO11n** và **RT-DETR-L**.
- **Các thư mục đời đầu trước khi Reset sạch (`classification/`, `classification_aug/`, `detection/`, `flatten/`, `flatten_v2/`, `metadata/`):** Là dữ liệu xử lý ở Stage 2–4 trước khi phát hiện lỗi rò rỉ tập test gốc (`clean_reset_plan.md`). Hiện được giữ lại làm hồ sơ đối chiếu lịch sử, **không dùng cho các mô hình chính thức**.

---

## 3. Vai trò chi tiết từng thư mục & file trong dự án

### 3.1. `configs/` — Cấu hình dự án
- `configs/paths.yaml`: Khai báo tập trung đường dẫn gốc của raw, interim, processed, models, reports, logs.
- `configs/yolo/clean_v1/data.yaml` & `dataset/`: Cấu hình YOLO cục bộ (dùng hard-link ảnh tới `clean_v1` và junction nhãn tới `clean_v2_yolo` để không nhân đôi dung lượng đĩa).

### 3.2. `src/` — Thư viện mã nguồn lõi (Importable Python Modules)
- `src/image_processing.py`: Bộ sinh vùng ứng viên truyền thống (**Candidate Generator**) dùng Gaussian Blur + phân ngưỡng màu HSV (đỏ, xanh, vàng) + Morphology + lọc hình học Contour + Non-Maximum Suppression (NMS).
- `src/traditional_ml/`:
  - `preprocessing.py`: Chuẩn hóa ảnh crop (`32×32 RGB flatten`, chia 255) cho SVM và Background Gate.
  - `svm_classifier.py` & `clean_v1_classifier.py`: Class `SVMClassifier` và hàm `load_model()`/`predict()` để nạp bundle SVM + kiểm tra khớp feature/class mapping.
  - `detector.py`: Kết hợp `find_candidates` + `SVMClassifier` thành `SVMDetector`.
  - `train_svm.py`: Tiện ích đóng gói model SVM theo phiên bản.
- `src/cnn/`:
  - `dataset.py`: Dataset PyTorch (`TrafficSignCropDataset`), tiền xử lý tensor và Augmentation an toàn cho biển báo (xoay nhẹ ±10°, dịch chuyển, đổi sáng — **tuyệt đối không lật ngang/dọc**).
  - `model.py`: Kiến trúc `TrafficSignCNN` (4 block Conv+BN+ReLU+MaxPool+AdaptiveAvgPool, ~576K tham số) và wrapper `CNNClassifier`.
  - `resnet18.py`: Kiến trúc `build_resnet18` (Pretrained ImageNet, 11.2M tham số, input `96×96`) và wrapper `ResNet18Classifier`.
- `src/yolo/`:
  - `prepare_colab_dataset.py`: Kiểm định chéo manifest, đóng gói `yolo_clean_dataset.zip` và xuất báo cáo SHA-256 (`stage7b_dataset_package_report.md`).

### 3.3. `scripts/` — Các script chạy thực nghiệm & đánh giá
- `scripts/classical_cv/`:
  - `prepare_clean_stage6b_dataset.py`: Script tạo ra bộ `clean_v1` sạch không rò rỉ test.
  - `run_clean_candidate_generator.py`: Đánh giá bộ sinh vùng HSV trên `clean_v1`.
  - `train_clean_v1_classifier_svm.py` & `compare_clean_v1_balanced_svm.py`: Train SVM Baseline vs Balanced (`class_weight='balanced'`) trên 4,755/802 crops.
  - `train_stage6d_background_gate.py`: Train bộ lọc nhị phân **Background Gate** loại 93.4% vùng nhiễu nền trước khi đưa vào classifier.
  - `run_stage6e_traditional_ml_detection.py`: Chạy và chấm điểm End-to-End pipeline Traditional ML (CandGen + Gate + Balanced SVM) trên 355 ảnh validation.
  - *(Các script `audit_*`, `evaluate_stage6b_*`, `run_stage4..6*`: script audit & thí nghiệm các stage trước).*
- `scripts/cnn/`:
  - `train_and_eval_cnn.py`: Train & đánh giá toàn diện `TrafficSignCNN` (cả 802 crops lẫn Stage 6E 355 ảnh).
  - `train_and_eval_resnet18.py`: Fine-tune & đánh giá toàn diện `ResNet18` trên cùng chuẩn đó.
- `scripts/yolo/`:
  - `stage7a1_convert_manifest_to_yolo.py`: Chuyển nhãn `clean_v1` sang chuẩn YOLO `clean_v2_yolo`.
- `scripts/rtdetr/`:
  - `eval_rtdetr_local.py`: Đánh giá `RT-DETR-L` trên 355 ảnh validation tại máy local, vẽ biểu đồ HPO/training và kích hoạt cập nhật so sánh 5 model.
- `scripts/comparison/`:
  - `compare_all_models.py`: Script tổng hợp **5 mô hình** (`Balanced SVM`, `TrafficSignCNN`, `ResNet18`, `YOLO11n`, `RT-DETR-L`), chạy đánh giá thống nhất trên CPU, xuất 4 biểu đồ so sánh và bảng tổng hợp.
- `scripts/maintenance/`:
  - `migrate_project_layout.py`: Script chuẩn hóa cấu trúc thư mục từ bản cũ sang layout hiện tại.

### 3.4. `models/` — Trọng số & Cấu hình đã huấn luyện
Tổ chức gọn theo từng họ mô hình:
- `models/svm/clean_v1/`:
  - `background_gate/`: `background_gate.joblib` (12 KB) — lọc nền.
  - `classifier_baseline/`: SVM chưa cân bằng lớp (`68.58%` Acc).
  - `classifier_balanced/`: SVM cân bằng lớp (`70.57%` Acc, dùng ở Stage 6E).
  - *(Nhánh `models/svm/_legacy/` chứa các bản thử nghiệm cũ trước `clean_v1` để truy vết).*
- `models/cnn/clean_v1/`: `best.pt` (`2.21 MiB`), `history.csv`, `metadata.json`, `class_mapping.json`.
- `models/resnet18/clean_v1/`: `best.pt` (`42.80 MiB`), `history.csv`, `metadata.json`, `class_mapping.json`.
- `models/yolo/clean_v1/yolo11n/`: `weights/best.pt` (`5.25 MiB`), `results.csv`, `args.yaml`.
- `models/rtdetr/clean_v1/rtdetr_l/`: `weights/best.pt` (`63.35 MiB`), `results.csv`, `args.yaml`, `hpo_results.csv`, `hpo_comparison.png`, và log các trial trong `hpo_trials/`.

### 3.5. `notebooks/` — Sổ tay phân tích & Huấn luyện Colab GPU
- `stage1_dataset_analysis.ipynb`: Khảo sát EDA dữ liệu gốc ban đầu.
- `image_processing.ipynb`: Notebook minh họa các phép xử lý ảnh truyền thống.
- `stage7_yolo11n_colab.ipynb`: Notebook huấn luyện **YOLO11n** trên Google Colab T4 GPU.
- `stage10_rtdetr_colab.ipynb`: Notebook 2 giai đoạn (HPO 3 cấu hình + Full 50 epochs) huấn luyện **RT-DETR-L** trên Google Colab T4 GPU.

### 3.6. `reports/` — Báo cáo nghiệm thu & Biểu đồ kết quả
- `reports/data_audit/` & `reports/preprocessing/`: Báo cáo kiểm định dữ liệu gốc & phân tích chia tập.
- `reports/stage4/` → `reports/stage6e/`: Báo cáo chi tiết từng bước CV cổ điển, Balanced SVM, Background Gate và End-to-End Traditional ML.
- `reports/stage7/`: Báo cáo đóng gói dataset Colab & kết quả train YOLO11n.
- `reports/stage8_cnn/`: Đường cong học, confusion matrix và báo cáo của `TrafficSignCNN`.
- `reports/stage9_resnet18/`: Đường cong học, confusion matrix và báo cáo của `ResNet18`.
- `reports/stage10_rtdetr/`: Biểu đồ HPO, đường cong học, ảnh mẫu Colab (`colab_plots/`) và báo cáo của `RT-DETR-L`.
- `reports/comparison/` ⭐: Thư mục kết quả tổng hợp cuối cùng gồm `model_comparison_report.md`, `model_comparison_summary.csv` và 4 biểu đồ so sánh 5 mô hình (`01_...` đến `04_...`).

### 3.7. `docs/`, `archive/`, `logs/` & File gốc
- `docs/`: Quy chuẩn code (`CODING_STANDARDS.md`), tài liệu dataset (`DATASET.md`), hướng dẫn Stage 2–3, và chính file tài liệu này.
- `archive/`: Lưu mã nguồn Stage 1–3 đời đầu trước khi chuẩn hóa thành `src/` và `scripts/`.
- `logs/`: Log chạy thực nghiệm và log migration layout.
- File gốc: `README.md` (giới thiệu tổng quan), `pyproject.toml` (khai báo package Python), `requirements.txt` (thư viện phụ thuộc), `.gitignore` (loại trừ file data/weights nặng khi đẩy Git).

---

## 4. Bộ câu hỏi Bảo vệ Đồ án thường gặp & Gợi ý trả lời

### Câu 1: *Tại sao phải tạo lại tập `clean_v1` mà không dùng luôn `split_dataset` có sẵn của Kaggle?*
- **Trả lời:** Khi kiểm định bằng thuật toán hash cảm nhận (**pHash**) ở Stage 1–2, nhóm phát hiện bộ dữ liệu Kaggle có nhiều frame liên tiếp cắt từ cùng một video hành trình (gần như giống hệt nhau) bị chia vào cả train và test (**234 nhóm trùng vắt chéo**). Nếu dùng nguyên bản, mô hình sẽ "nhớ mặt" khung cảnh và cho điểm số ảo (Data Leakage). Vì vậy nhóm thực hiện Clean Reset thành `clean_v1`, cô lập hoàn toàn các nhóm frame vào cùng một tập và **tuyệt đối không chạm vào tập test gốc** trong suốt quá trình chọn mô hình và tinh chỉnh siêu tham số.

### Câu 2: *Dữ liệu mất cân bằng rất nặng (tỷ lệ 343:1), các bạn xử lý thế nào?*
- **Trả lời:**
  1. Ở **SVM**: Dùng `class_weight='balanced'` — kết quả giúp Macro-F1 tăng vọt từ `57.31%` lên `68.45%` (+11.15%), đặc biệt nhóm lớp ít mẫu (`<=10` mẫu train) tăng F1 từ `25.0%` lên `71.1%`.
  2. Ở **CNN & ResNet18**: Dùng hàm mất mát `CrossEntropyLoss` kết hợp trọng số lớp làm mượt $(N_{\max}/N_c)^{0.35}$ và `label_smoothing=0.05`, đồng thời áp dụng Data Augmentation an toàn (xoay nhẹ, chỉnh sáng, **không lật ngang/dọc**).

### Câu 3: *Tại sao tập Validation chỉ có 43/52 lớp mà thiếu 9 lớp?*
- **Trả lời:** Khi chia tách theo nhóm frame (Group Split) để chống rò rỉ dữ liệu từ các video gốc, 9 lớp quá hiếm (chỉ xuất hiện ở 1–2 chuỗi video ngắn) buộc phải ưu tiên giữ lại trong tập Train để mô hình học được đủ 52 lớp (`clean_v1` đảm bảo train đủ `0..51`). Khi tính Macro-F1 trên Validation, nhóm chỉ tính trung bình trên **43 lớp có Ground Truth** và ghi chú minh bạch `N/A` cho 9 lớp này để tránh làm méo chỉ số.

### Câu 4: *Tại sao CNN & ResNet18 phân loại crop đạt tới 91.27% – 97.13%, nhưng khi chạy End-to-End Detection thì F1 chỉ còn 20.7% – 23.9%?*
- **Trả lời:** Đây là phát hiện khoa học rất giá trị của đồ án! Nguyên nhân không nằm ở bộ phân loại, mà nằm ở **nút thắt cổ chai của bước đề xuất vùng màu HSV truyền thống (Candidate Generator + Background Gate)**:
  - Trên 805 biển báo thật, bộ lọc màu HSV chỉ tạo được khung phủ tối đa `319/805` (`39.6%`), qua Gate lọc nhiễu chỉ giữ được `240/805` (`29.8%` trần lý thuyết).
  - Với `240` biển báo lọt qua được Gate, **ResNet18 nhận đúng tới `235/240` (98%)**, nhưng không thể cứu được `565` biển báo đã bị mất từ bước lọc màu (do ngược sáng, bạc màu, biển nhỏ). Đây chính là lý do tất yếu phải dùng **End-to-End Object Detector (YOLO11n / RT-DETR-L)**.

### Câu 5: *Tại sao bảng Accuracy 802 crop không có YOLO11n và RT-DETR-L?*
- **Trả lời:** Vì SVM/CNN/ResNet18 là **Image Classifier** (đầu vào là ảnh crop đã biết chắc có 1 biển báo), còn YOLO/RT-DETR là **Object Detector** (đầu vào là ảnh toàn cảnh, tự tìm vị trí + phân loại; vùng nền âm là vô hạn nên không định nghĩa được Accuracy). Để so sánh công bằng, nhóm đưa **tất cả 5 mô hình về cùng bài toán End-to-End Detection trên 355 ảnh toàn cảnh** với cùng ngưỡng khớp `IoU ≥ 0.5` và đo cùng bộ chỉ số Precision, Recall, F1, FPS.

### Câu 6: *Tại sao ở bước HPO của RT-DETR, `trial_1_ultralytics_default` lại thắng áp đảo các trial tự chỉnh `AdamW`?*
- **Trả lời:** Vì RT-DETR có kiến trúc lai gồm **Backbone CNN** và **Encoder/Decoder Transformer**, đòi hỏi tốc độ học khác nhau ở từng tầng (`lr` riêng cho backbone và head) cùng lịch warmup đặc thù. Tham số `optimizer='auto'` của Ultralytics tự tính toán tỷ lệ `lr` phân tầng phù hợp cho từng nhóm lớp, trong khi việc ép cứng 1 mức `AdamW lr0=1e-4 / 2.5e-4` đồng nhất toàn mạng trong 10 epochs làm Transformer hội tụ chậm hơn hẳn.

### Câu 7: *Nên chọn YOLO11n hay RT-DETR-L cho hệ thống thực tế?*
- **Trả lời:** Tùy hạ tầng triển khai:
  - **RT-DETR-L** đạt độ chính xác cao nhất (**84.85% mAP@0.5**, bắt đúng **90.06%** biển báo), phù hợp khi server có **GPU** và ưu tiên không bỏ sót biển báo.
  - **YOLO11n** đạt **79.83% mAP@0.5** với độ chính xác (Precision) nhỉnh hơn (`69.19%`), nhưng nhẹ hơn **12 lần** (`5.25 MB` vs `63.35 MB`), train nhanh hơn **4.4 lần** (`~40 phút` vs `~2h55p`), và **chạy trên CPU nhanh gấp 10 lần** (`19.29 FPS` vs `1.95 FPS`) — là lựa chọn tối ưu nhất cho ứng dụng Web phổ thông và video thời gian thực trên thiết bị hạn chế phần cứng.
