# Audit phân bố dữ liệu Stage 4

## Phạm vi và nguồn

- Split manifest: 2300 ảnh train, 456 ảnh validation.
- Đã đọc 7031 annotation thuộc train/validation; không đọc nhãn/ảnh test.
- Class mapping có 52 lớp, ID 0–51.
- Crop audit dùng crop 64×64; candidate audit chỉ phản ánh 100 ảnh train của pilot đã lưu, không đại diện cho toàn bộ candidate toàn dataset.

## Annotation gốc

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

## Candidate training samples (pilot train)

- Positive proposal được tính là `matched_candidate` (IoU ≥ 0,5): 115 thuộc 36/52 lớp.
- Background sample: 329 (negative proposals=303, random backgrounds=26).
- Tỷ lệ positive/background: 0.350.
- Ảnh đóng góp ít nhất một candidate training sample: 100; ảnh có matched positive proposal: 71.
- Không có positive candidate ở các lớp: [1, 14, 15, 16, 20, 23, 24, 25, 28, 30, 33, 38, 40, 42, 47, 51].
- Các crop ground-truth và jitter không được tính là positive proposal; proposal không chắc chắn không được tự động đổi thành background.

## Nhận xét

- Annotation train có đủ 52 lớp nhưng phân bố không đồng đều; validation toàn cục thiếu hẳn các lớp được liệt kê phía trên.
- Candidate matched từ pilot chỉ bao phủ một tập con lớp; đây là giới hạn của candidate detector màu/hình học và kích thước pilot, không phải bằng chứng rằng các lớp khác không tồn tại trong dataset.
- Trước khi full training, cần xem xét lớp hiếm/thiếu validation và cải thiện candidate recall; không thay đổi split hoặc sampling trong audit này.
