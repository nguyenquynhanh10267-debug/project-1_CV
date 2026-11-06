# Stage 6E — Pilot 30 ảnh clean validation

- Chọn ngẫu nhiên cố định bằng `random.Random(42)` từ danh sách tên ảnh validation đã sắp xếp.
- Kết quả chỉ xác nhận tích hợp và hiệu năng sơ bộ; không dùng để chọn model hay threshold.
- SVM score là decision score, không phải xác suất.

| Chỉ số | Giá trị |
|---|---:|
| Ảnh | 30 |
| Candidate ban đầu | 1421 |
| Gate giữ lại | 85 |
| Gate loại | 1336 |
| Prediction từ Balanced SVM | 85 |
| Detection TP / FP / FN | 10 / 75 / 65 |
| Micro precision / recall / F1 | 0.1176 / 0.1333 / 0.1250 |

## Thời gian trung bình mỗi ảnh

| Công đoạn | Giây/ảnh |
|---|---:|
| Đọc ảnh | 0.005556 |
| Candidate Generator | 0.018862 |
| Preprocessing crop | 0.001874 |
| Background Gate | 0.000263 |
| Balanced SVM | 0.065764 |
| Tổng inference | 0.092591 |

Không có lỗi kỹ thuật làm dừng pilot. Các file CSV và visualization pilot nằm trong thư mục này.
