# Stage 4 — Audit dữ liệu và tối ưu batch inference

## 1. Phân bố dữ liệu

Audit toàn bộ train/validation đã lưu tại [data_audit.md](data_audit.md), cùng các CSV và biểu đồ trong `reports/stage4/`. Không đọc ảnh/nhãn test.

- Bounding box không hợp lệ: train=0, validation=0.
- Bbox tiny bị loại khỏi classification crop: train=119, validation=4.
- Không có annotation ở train: không có.
- Không có annotation ở validation: [27, 29, 33, 42, 44, 48, 51].
- Các lớp train có dưới 30 annotation: [1, 4, 11, 14, 15, 19, 21, 24, 25, 28, 31, 33, 36, 37, 42, 43, 44, 47, 51].

## Crop classification

- Crop manifest 64×64: train=5903, validation=1005; số hàng kiểm tra=6908.
- File crop thiếu=0, không đọc được/rỗng=0.
- Lớp có annotation nhưng không có crop ở split tương ứng: không có.
- Chênh lệch tổng annotation/crop: train=119, validation=4; xác nhận khớp số bbox tiny bị loại.
- Crop file trên đĩa được kiểm tra trực tiếp và đối chiếu manifest; bbox tiny không được tạo crop theo chính sách Stage 2.
- Các lớp cần chú ý theo ngưỡng <30 crop train hoặc <10 crop validation: [1, 4, 9, 11, 14, 15, 16, 17, 19, 20, 21, 24, 25, 26, 27, 28, 29, 31, 33, 34, 35, 36, 37, 40, 42, 43, 44, 47, 48, 51].

## 2. Batch inference và tính tương đương

- Tập đo: đúng 30 ảnh validation của pilot cũ; cùng candidate detector, HSV, NMS, candidate SVM và cấu hình RGB 32×32/RBF/không PCA.
- Mismatch nhãn: 0; sai khác decision score lớn nhất: 0.
- Candidate count khớp với pilot cũ: True.
- Thời gian tuần tự: trung bình 1.2811s/ảnh, median 0.9321s/ảnh, tổng 38.434s.
- Thời gian batch: trung bình 0.1265s/ảnh, median 0.0956s/ảnh, tổng 3.796s.
- Speedup đo được: 10.12×. Xem `timing_comparison.csv` để biết thời gian từng công đoạn.

## 3. Pilot cùng tập ảnh

- Train/validation: 100/30 ảnh, seed 42; không huấn luyện lại hoặc thay model.
- Classification trên crop ground truth: 45 lớp có ground truth; accuracy=0.3696, macro precision=0.3052, macro recall=0.3852, macro-F1=0.3272, weighted-F1=0.3117.
- Macro-F1 cũ là 0.3201 theo phạm vi nhãn gộp (các lớp xuất hiện ở ground truth hoặc dự đoán); macro-F1 theo 45 lớp có ground truth như yêu cầu là 0.3272. Accuracy không đổi; đây là khác biệt về phạm vi tính macro, không phải thay đổi mô hình.
- Candidate recall@IoU 0,5 (macro trung bình theo ảnh)=0.4375; candidate precision=0.0337.
- End-to-end detection (macro theo ảnh): precision=0.0371, recall=0.2277, F1=0.0566.
- End-to-end detection (micro trên toàn bộ box): precision=0.0332, recall=0.1935, F1=0.0567.
- Proposal trung bình/ảnh=42.93.

## 4. So sánh pilot cũ và batch

`performance_comparison.csv` đối chiếu pilot gốc, chạy lại tuần tự và batch. Các metric có cùng phạm vi giữ nguyên; precision/recall/macro-F1/weighted-F1 mới được tính riêng trên 45 lớp có ground truth, trong khi pilot cũ chỉ lưu macro-F1 trên hợp các lớp ground truth và dự đoán. Candidate recall là chất lượng candidate generator, không phải classification trên crop GT hay detection end-to-end.

## 5. Rà soát lỗi

- Số trường hợp: {"foreground_candidate_unmatched_annotation_unverified": 524, "ground_truth_without_candidate": 54, "matched_candidate_wrong_class": 17, "matched_candidate_predicted_background": 4}.
- Foreground proposal không khớp annotation được đánh dấu **chưa xác minh**, không mặc định là false positive.
- Xem `error_analysis/error_cases.csv` và các ảnh minh họa.

## 6. Kết luận

Batch inference có tương đương nhãn/score trong pilot và speedup đo được ở trên. Tuy nhiên, validation toàn cục thiếu lớp và candidate recall/precision còn hạn chế theo audit. Chưa khuyến nghị chạy full dataset ở bước này; trước đó cần quyết định cách xử lý lớp thiếu validation và cải thiện candidate detector. Không có full run hoặc truy cập test trong Stage 4 này.
