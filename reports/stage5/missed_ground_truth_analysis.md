# Missed Ground Truth — phân tích Candidate Generator

- Phạm vi: đúng 30 ảnh validation pilot, IoU threshold=0.5; không truy cập test.
- Số Ground Truth không có candidate khớp sau NMS: **54**.
- Các nhóm nguyên nhân dưới đây là dấu hiệu từ mask/contour/geometry/NMS, không thay thế rà soát thủ công.

## Phân nhóm có bằng chứng

- `contour_fragmentation_or_ambiguous`: 37.
- `low_hsv_mask_coverage_possible`: 13.
- `morphology_or_contour_change`: 3.
- `nms_suppression`: 1.

Chỉ trường hợp NMS hoặc contour bị geometry filter có thể gán confidence cao nếu một box tương ứng được quan sát ở giai đoạn trước. Nhóm HSV coverage thấp, morphology/contour và trường hợp khác là giả thuyết; không tự động quy nguyên nhân chỉ dựa trên số liệu.
- GT có cạnh nhỏ hơn 16 px: 6.
- GT thuộc ảnh có mean brightness <80: 0; ROI của biển có mean brightness <80: 5.
- ROI có variance Laplacian <50 (proxy mờ, cần xem ảnh): 0.
- Trường hợp confidence thấp/cần xem ảnh: 50.
- Ảnh minh họa được lưu tại `figures/comparison/`; GT màu xanh lá, candidate matched xanh dương, candidate unmatched màu cam và được ghi chú chưa xác minh.

## Định nghĩa cột

- `raw_hsv_mask_max_coverage`: tỷ lệ pixel lớn nhất trong bbox GT được nhận diện bởi một trong ba mask màu trước morphology.
- `best_raw_mask_contour_iou` / `best_morph_contour_iou`: IoU lớn nhất giữa bbox GT và connected contour box trước/sau morphology, chưa áp dụng geometric filter.
- `best_pre_nms_candidate_iou` / `best_post_nms_candidate_iou`: IoU tốt nhất sau geometry filter, trước/sau NMS.
- `possible_primary_cause` là phân loại theo bằng chứng pipeline; `possible_tags` chỉ ghi kích thước/độ sáng/độ mờ proxy.
