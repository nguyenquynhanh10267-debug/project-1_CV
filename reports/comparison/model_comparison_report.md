# Báo cáo So sánh Toàn diện 5 Mô hình: SVM vs Custom CNN vs ResNet18 vs YOLO11n vs RT-DETR-L

Đánh giá đồng nhất trên bộ dữ liệu sạch `clean_v1` (Validation: **802 ảnh crop** thuộc 43 lớp cho bài toán phân loại; **355 ảnh cảnh giao thông / 805 ground-truth boxes** cho bài toán phát hiện End-to-End với ngưỡng IoU ≥ 0.5). Không truy cập tập test/unknown.

---

## 1. Bảng tổng hợp các chỉ số

### A. Bài toán Phân loại ảnh Crop (802 mẫu Validation)

| Mô hình | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Thời gian Train | Suy luận (802 crops) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SVM Baseline (RBF)** | 68.58% | 64.71% | 59.53% | 57.31% | 67.05% | 10.72 s (CPU) | 5.48 s (146.2 crops/s) |
| **SVM Balanced (RBF)** | 70.57% | 72.23% | 71.29% | 68.45% | 69.44% | 15.75 s (CPU) | 7.02 s (114.2 crops/s) |
| **TrafficSignCNN (Scratch, 64×64)** | 91.27% | 87.91% | 88.60% | 87.58% | 91.68% | 737.9 s (12.3 phút, CPU) | **1.10 s (726.8 crops/s)** |
| **ResNet18 (Pretrained, 96×96)** | **97.13%** | **92.76%** | **93.34%** | **92.15%** | **97.33%** | 959.6 s (16.0 phút, CPU) | 3.18 s (252.3 crops/s) |

### B. Bài toán Phát hiện Biển báo End-to-End (355 ảnh Validation, 805 GT boxes, IoU ≥ 0.5)

| Hệ thống / Mô hình | TP / FP / FN | Micro Precision | Micro Recall | Micro F1 | Macro F1 (43 lớp) | Thời gian Train thực tế (Wall-clock) | Tốc độ CPU | Dung lượng |
|---|---|---:|---:|---:|---:|---|---:|---:|
| **SVM Pipeline** (CandGen + Gate + SVM) | 102 / 1062 / 703 | 8.76% | 12.67% | 10.36% | 9.45% | ~17s (CPU) | 98.5 ms/ảnh (10.16 FPS) | 18.96 MB |
| **CNN Pipeline** (CandGen + Gate + CNN) | 204 / 960 / 601 | 17.53% | 25.34% | 20.72% | 21.37% | 12.3 phút (CPU) | **37.2 ms/ảnh (26.91 FPS)** | **2.21 MB** |
| **ResNet18 Pipeline** (CandGen + Gate + ResNet18) | 235 / 929 / 570 | 20.19% | 29.19% | 23.87% | 23.97% | 16.0 phút (CPU) | 53.3 ms/ảnh (18.77 FPS) | 42.80 MB |
| **YOLO11n** (End-to-End, `conf=0.25`) | 640 / **285** / 165 | **69.19%** | 79.50% | 73.99% | 71.08% | **~40 phút** (GPU T4; loop 27.4p) | 51.8 ms/ảnh (19.29 FPS) | 5.25 MB |
| **RT-DETR-L** (End-to-End, `conf=0.25`) | **725** / 370 / **80** | 66.21% | **90.06%** | **76.32%** | **73.62%** | **~2h55p / 175 phút** (~45p HPO + 2h10p train GPU T4) | 512.6 ms/ảnh (1.95 FPS) | 63.35 MB |

> Chỉ số Ultralytics chuẩn của **YOLO11n** (Epoch 37/47): **mAP@0.5 = 79.83%**, **mAP@0.5:0.95 = 59.17%** | **RT-DETR-L** (Epoch 40/50): **mAP@0.5 = 84.85%**, **mAP@0.5:0.95 = 66.02%**.

---

## 2. Nhận xét chi tiết từng mô hình

### 1) Balanced SVM (Traditional ML)
- Nhanh nhất khi huấn luyện (~17s tổng trên CPU), chi phí 0 USD, nhưng Accuracy crop chỉ đạt 70.57% và suy luận E2E chậm (10.16 FPS) do nhân RBF với 52 lớp; nặng 18.96 MB.

### 2) TrafficSignCNN (Custom CNN train from scratch)
- Cân bằng xuất sắc giữa độ gọn nhẹ (**2.21 MB**), tốc độ CPU nhanh nhất (**26.91 FPS** E2E, **726.8 crops/s**) và độ chính xác cao (**91.27%**). Phù hợp chạy thiết bị yếu/CPU.

### 3) ResNet18 (Transfer Learning ImageNet)
- Đạt độ chính xác phân loại crop cao nhất (97.13% Accuracy, 92.15% Macro-F1) và cải thiện thêm TP cho pipeline E2E (235 TP, Micro-F1 23.87%), chứng minh lợi thế của kết nối dư (Residual) và pretrained ImageNet. Đổi lại file model lớn (42.80 MB) và suy luận trên CPU chậm hơn Custom CNN (18.77 FPS).

### 4) YOLO11n (End-to-End Object Detector)
- Vượt trội về tính thực dụng khi phát hiện trực tiếp trên cảnh đường phố (640/805 TP, Micro-F1 **73.99%**, mAP@0.5 **79.83%**). Tổng thời gian chạy trên Colab T4 GPU khoảng **~40 phút** (nhanh gấp **~4.4 lần** tổng thời gian chạy của RT-DETR-L), suy luận CPU đạt **19.29 FPS** và file chỉ nặng **5.25 MB**.

### 5) RT-DETR-L (Vision Transformer Object Detector)
- Phát hiện trực tiếp không cần NMS với Micro-F1 **76.32%**, Recall **90.06%** (725/805 biển báo), mAP@0.5 **84.85%**, mAP@0.5:0.95 **66.02%**.
- Đổi lại tiêu tốn tài nguyên và thời gian lớn nhất: tổng cộng **~2 giờ 55 phút (~175 phút) trên Colab T4 GPU** (~45 phút tinh chỉnh siêu tham số HPO + ~2 giờ 10 phút huấn luyện 50 epochs — dễ sát giới hạn phiên Colab Free), dung lượng lớn (**63.35 MB**) và tốc độ trên CPU chỉ đạt **1.95 FPS** (cần GPU khi triển khai video real-time).

---

## 3. Biểu đồ đã xuất tại `reports/comparison/`
1. `01_crop_classification_comparison.png`
2. `02_e2e_detection_comparison.png`
3. `03_speed_size_cost_tradeoff.png`
4. `04_per_class_f1_comparison.png`
