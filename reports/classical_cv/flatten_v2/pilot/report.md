# Báo cáo Flatten + SVM (pilot)

- Ảnh train / validation đã xử lý: 100 / 30.
- Crop train / validation đã xử lý: 267 / 92.
- Thời gian chạy: 449.6 giây.
- Lỗi đọc/xử lý: 0.
- Test đã truy cập: không.
- Cấu hình tốt nhất trên validation: `rgb_32`, kernel `rbf`, PCA `False`.
- Macro-F1 / accuracy validation: 0.320 / 0.370.

## Nhận xét

- Cấu hình tốt nhất trong thí nghiệm này là `rgb_32`; kết quả chỉ áp dụng cho validation của profile hiện tại.
- Grayscale giảm chiều và chi phí; RGB giữ thêm thông tin màu nhưng có nhiều đặc trưng hơn.
- PCA được so sánh riêng và chỉ fit trên train. PCA giảm chiều, không phát hiện biển báo.
- Flatten + SVM nhạy với lệch vị trí, biển nhỏ, ảnh mờ và nền phức tạp; cần đánh giá thêm trước khi chốt.
- Candidate dựa trên màu có thể bỏ sót biển bạc màu/che khuất và tạo nhiều false positive; kết quả dưới đây là baseline.

## Candidate detection trên validation

- Candidate recall@IoU 0,5: 0.437
- Candidate precision@IoU 0,5: 0.034
- Proposal trung bình/ảnh: 42.9
- Thời gian trung bình/ảnh: 1.274 giây
- Detection recall sau phân loại: 0.228

Candidate recall đo khả năng tạo vùng chứa biển; không đồng nghĩa detection hoàn chỉnh.
Điểm `decision_function` của SVM là decision score, không phải xác suất.

## Kết quả tái lập

- Bắt đầu: 2026-11-05T16:38:56+07:00
- Kết thúc: 2026-11-05T16:46:26+07:00
- Seed: 42
