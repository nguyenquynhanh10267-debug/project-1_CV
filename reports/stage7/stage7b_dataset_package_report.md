# Stage 7B — Colab dataset package

- **Status:** PASS
- **Created (UTC):** 2026-11-07T11:30:37+00:00
- **Dataset:** clean_v1 images + clean_v2_yolo labels; train/validation only.
- **Layout:** `yolo_clean_dataset/{images,labels}/{train,val}/` plus `data.yaml`.
- **Archive:** `data\processed\yolo_clean_dataset.zip`
- **Archive size:** 538,437,829 bytes (513.49 MiB)
- **SHA-256:** `6900cbca92411736c96bcf33639ca671f94d159cfc92587127811019645dbc19`

| Split | Images | Label files | Boxes |
|---|---:|---:|---:|
| Train | 1,839 | 1,839 | 4,848 |
| Validation | 355 | 355 | 805 |
| Total | 2,194 | 2,194 | 5,653 |

| Class ID | Official Vietnamese name | Train boxes | Validation boxes |
|---:|---|---:|---:|
| 0 | Đường người đi bộ cắt ngang | 182 | 27 |
| 1 | Đường giao nhau (ngã ba bên phải) | 12 | 2 |
| 2 | Cấm đi ngược chiều | 274 | 27 |
| 3 | Phải đi vòng sang bên phải | 271 | 28 |
| 4 | Giao nhau với đường đồng cấp | 8 | 7 |
| 5 | Giao nhau với đường không ưu tiên | 158 | 32 |
| 6 | Chỗ ngoặt nguy hiểm vòng bên trái | 127 | 9 |
| 7 | Cấm rẽ trái | 148 | 17 |
| 8 | Bến xe buýt | 144 | 14 |
| 9 | Nơi giao nhau chạy theo vòng xuyến | 32 | 1 |
| 10 | Cấm dừng và đỗ xe | 660 | 99 |
| 11 | Chỗ quay xe | 12 | 2 |
| 12 | Biển gộp làn đường theo phương tiện | 192 | 21 |
| 13 | Đi chậm | 165 | 66 |
| 14 | Cấm xe tải | 9 | 8 |
| 15 | Đường bị thu hẹp về phía phải | 10 | 7 |
| 16 | Giới hạn chiều cao | 48 | 3 |
| 17 | Cấm quay đầu | 83 | 1 |
| 18 | Cấm ô tô khách và ô tô tải | 121 | 30 |
| 19 | Cấm rẽ phải và quay đầu | 20 | 1 |
| 20 | Cấm ô tô | 44 | 0 |
| 21 | Đường bị thu hẹp về phía trái | 8 | 0 |
| 22 | Gồ giảm tốc phía trước | 45 | 19 |
| 23 | Cấm xe hai và ba bánh | 287 | 42 |
| 24 | Kiểm tra | 16 | 10 |
| 25 | Chỉ dành cho xe máy* | 14 | 6 |
| 26 | Chướng ngoại vật phía trước | 48 | 7 |
| 27 | Trẻ em | 28 | 0 |
| 28 | Xe tải và xe công* | 18 | 1 |
| 29 | Cấm mô tô và xe máy | 39 | 0 |
| 30 | Chỉ dành cho xe tải* | 70 | 42 |
| 31 | Đường có camera giám sát | 12 | 3 |
| 32 | Cấm rẽ phải | 94 | 33 |
| 33 | Nhiều chỗ ngoặt nguy hiểm liên tiếp, chỗ đầu tiên sang phải | 14 | 0 |
| 34 | Cấm xe sơ-mi rơ-moóc | 53 | 5 |
| 35 | Cấm rẽ trái và phải | 69 | 2 |
| 36 | Cấm đi thẳng và rẽ phải | 25 | 34 |
| 37 | Đường giao nhau (ngã ba bên trái) | 24 | 10 |
| 38 | Giới hạn tốc độ (50km/h) | 133 | 11 |
| 39 | Giới hạn tốc độ (60km/h) | 240 | 21 |
| 40 | Giới hạn tốc độ (80km/h) | 109 | 6 |
| 41 | Giới hạn tốc độ (40km/h) | 149 | 29 |
| 42 | Các xe chỉ được rẽ trái | 16 | 0 |
| 43 | Chiều cao tĩnh không thực tế | 17 | 1 |
| 44 | Nguy hiểm khác | 2 | 0 |
| 45 | Đường một chiều | 128 | 20 |
| 46 | Cấm đỗ xe | 244 | 47 |
| 47 | Cấm ô tô quay đầu xe (được rẽ trái) | 6 | 5 |
| 48 | Giao nhau với đường sắt có rào chắn | 35 | 0 |
| 49 | Cấm rẽ trái và quay đầu xe | 122 | 41 |
| 50 | Chỗ ngoặt nguy hiểm vòng bên phải | 59 | 8 |
| 51 | Chú ý chướng ngại vật – vòng tránh sang bên phải | 4 | 0 |

Archive CRC, member list, all image/label pairs, normalized YOLO rows, class IDs/names and per-class counts were verified after packaging.
Original test and unknown data were not included or accessed.
