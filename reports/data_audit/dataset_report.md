# Báo cáo khảo sát dataset

## Tóm tắt
- Dataset: `C:\Users\AWESOME\Downloads\project 1_CV\dataset\raw`
- Định dạng annotation phát hiện: **yolo_txt**
- Tổng số file ảnh: **3,216**
- Ảnh đọc được: **3,216**; ảnh lỗi: **0**
- Số lớp trong danh sách lớp: **52**; số lớp có bbox: **52**
- Tổng số bbox: **8,334**
- Dataset có bbox: **Có**
- Tỉ lệ ảnh có bbox: **99.2%**

## Split và định dạng ảnh

| split | image_count |
| --- | --- |
| train | 2552 |
| test | 639 |
| unknown | 25 |

| extension | image_count |
| --- | --- |
| .jpg | 3216 |

## Kích thước ảnh

| index | width | height | aspect_ratio |
| --- | --- | --- | --- |
| count | 3216.0 | 3216.0 | 3216.0 |
| mean | 1197.59 | 681.6 | 1.76 |
| std | 422.76 | 236.26 | 0.13 |
| min | 540.0 | 540.0 | 0.56 |
| 25% | 960.0 | 540.0 | 1.78 |
| 50% | 960.0 | 540.0 | 1.78 |
| 75% | 1920.0 | 1080.0 | 1.78 |
| max | 1920.0 | 1080.0 | 1.78 |

### 10 kích thước phổ biến nhất

| width | height | image_count |
| --- | --- | --- |
| 960 | 540 | 2364 |
| 1920 | 1080 | 813 |
| 540 | 960 | 39 |

## Đánh giá mô hình

- **YOLO:** tìm thấy 8,334 bbox trên 3,191 ảnh (độ phủ ảnh 99.2%); bbox có thể chuyển sang định dạng YOLO chuẩn hóa từ tọa độ pixel. Bbox lỗi: 29; bbox rất nhỏ: 13. Cần sửa/loại bbox lỗi trước huấn luyện.
- **CNN classification:** có thể crop biển báo từ bbox để tạo tập phân loại (8,334 crop tiềm năng). 29 lớp có dưới 100 ảnh và 13 lớp có dưới 30 ảnh; cân nhắc augmentation có kiểm soát hoặc class weighting.
- **HOG+SVC:** cạnh bbox nhỏ nhất khoảng 5.0px; resize crop về 64×64 grayscale là cấu hình khởi đầu hợp lý; crop quá nhỏ cần kiểm tra chất lượng trước khi phóng to. 13 lớp có ít hơn 30 ảnh. HOG+SVC chỉ phân loại crop; để phát hiện trên ảnh gốc cần thêm sliding window hoặc selective search.
- **Chia dữ liệu:** dùng train/val/test theo stratified split trên class khi phù hợp; gom ảnh trùng MD5 và gần trùng pHash vào cùng một split trước khi chia để giảm leakage. Không dùng test để chọn mô hình/siêu tham số.
