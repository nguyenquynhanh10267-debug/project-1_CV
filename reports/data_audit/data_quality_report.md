# Báo cáo chất lượng dữ liệu

## Nhãn và ảnh
- Ảnh không có bbox: **0**
- Nhãn không có ảnh tương ứng: **0**
- Dòng nhãn lỗi khi parse: **0**
- Bbox ngoài biên/không hợp lệ: **29**
- Bbox rất nhỏ (cạnh < 4 px hoặc diện tích < 0.01% ảnh): **13**
- Ảnh lỗi/không đọc được: **0**

## Ảnh trùng và rò rỉ dữ liệu
- Nhóm trùng chính xác MD5: **0**
- Nhóm gần trùng pHash (Hamming <= 6): **521**
- Nhóm trùng/gần trùng giao nhiều split: **234**
- Cảnh báo: các nhóm trùng cần được gom vào cùng split để tránh leakage.

## Mất cân bằng lớp
- Imbalance ratio theo số ảnh/lớp: **343.33**
- Lớp dưới 100 ảnh: **29**
- Lớp dưới 30 ảnh: **13**

### 10 lớp ít mẫu nhất (trong các lớp có mẫu)

| class_id | class_name | image_count | bbox_count |
| --- | --- | --- | --- |
| 44 | Nguy hiểm khác | 3 | 3 |
| 51 | Chú ý chướng ngại vật – vòng tránh sang bên phải | 5 | 5 |
| 21 | Đường bị thu hẹp về phía trái | 11 | 11 |
| 47 | Cấm ô tô quay đầu xe (được rẽ trái) | 16 | 16 |
| 33 | Nhiều chỗ ngoặt nguy hiểm liên tiếp, chỗ đầu tiên sang phải | 19 | 19 |
| 42 | Các xe chỉ được rẽ trái | 21 | 21 |
| 1 | Đường giao nhau (ngã ba bên phải) | 22 | 22 |
| 25 | Chỉ dành cho xe máy* | 25 | 25 |
| 11 | Chỗ quay xe | 26 | 26 |
| 28 | Xe tải và xe công* | 27 | 27 |

## Các tệp chi tiết
- `image_errors.csv`: danh sách ảnh lỗi.
- `annotation_errors.csv`: lỗi parser annotation.
- `orphan_labels.csv`: nhãn không ghép được với ảnh.
- `unlabeled_images.csv`: ảnh không có annotation bbox.
- `bbox_errors.csv`: bbox ngoài ảnh hoặc không hợp lệ.
- `tiny_boxes.csv`: bbox nhỏ cần rà soát.
- `duplicate_groups.csv`: nhóm ảnh trùng/gần trùng và split liên quan.
