# Báo cáo tiền xử lý — Giai đoạn 2

## Tóm tắt đầu ra

- Bbox sau clean/group: **8,334**.
- Bbox đã đánh dấu tiny (giữ detection): **167**.
- Bbox bị loại khỏi classification do nhỏ: **167**.
- Crop classification sinh ra trên mọi kích thước: **16,334**.
- Số group frame: **395**; nhóm lớn nhất: **95 ảnh**.

## Phân bố lớp

| class_id | name_vi | name_en | total_images | total_bboxes | is_rare | train_images | train_bboxes | val_images | val_bboxes | test_images | test_bboxes | missing_val | missing_test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Đường người đi bộ cắt ngang | Pedestrian Crossing | 312 | 312 | False | 224 | 224 | 33 | 33 | 55 | 55 | False | False |
| 1 | Đường giao nhau (ngã ba bên phải) | Equal-level Intersection | 22 | 22 | True | 14 | 14 | 4 | 4 | 4 | 4 | False | False |
| 2 | Cấm đi ngược chiều | No Entry | 467 | 470 | False | 336 | 336 | 33 | 33 | 98 | 101 | False | False |
| 3 | Phải đi vòng sang bên phải | Right Turn Only | 454 | 454 | False | 332 | 332 | 35 | 35 | 87 | 87 | False | False |
| 4 | Giao nhau với đường đồng cấp | Intersection | 33 | 33 | False | 12 | 12 | 9 | 9 | 12 | 12 | False | False |
| 5 | Giao nhau với đường không ưu tiên | Intersection with a non-priority road | 256 | 256 | False | 190 | 190 | 37 | 37 | 29 | 29 | False | False |
| 6 | Chỗ ngoặt nguy hiểm vòng bên trái | Danger zone on the left | 163 | 182 | False | 139 | 157 | 12 | 12 | 12 | 13 | False | False |
| 7 | Cấm rẽ trái | No Left Turn | 247 | 247 | False | 186 | 186 | 23 | 23 | 38 | 38 | False | False |
| 8 | Bến xe buýt | Bus Stop | 213 | 213 | False | 185 | 185 | 18 | 18 | 10 | 10 | False | False |
| 9 | Nơi giao nhau chạy theo vòng xuyến | Roundabout | 43 | 43 | False | 39 | 39 | 2 | 2 | 2 | 2 | False | False |
| 10 | Cấm dừng và đỗ xe | No Stopping and No Parking | 1030 | 1071 | False | 789 | 828 | 122 | 123 | 119 | 120 | False | False |
| 11 | Chỗ quay xe | U-Turn Allowed | 26 | 26 | True | 18 | 18 | 3 | 3 | 5 | 5 | False | False |
| 12 | Biển gộp làn đường theo phương tiện | Lane Allocation | 279 | 280 | False | 235 | 236 | 25 | 25 | 19 | 19 | False | False |
| 13 | Đi chậm | Slow Down | 371 | 372 | False | 214 | 214 | 88 | 89 | 69 | 69 | False | False |
| 14 | Cấm xe tải | No Trucks Allowed | 47 | 85 | False | 9 | 11 | 10 | 10 | 28 | 64 | False | False |
| 15 | Đường bị thu hẹp về phía phải | Narrow Road on the Right | 29 | 29 | True | 20 | 20 | 8 | 8 | 1 | 1 | False | False |
| 16 | Giới hạn chiều cao | Height Limit | 73 | 73 | False | 61 | 61 | 3 | 3 | 9 | 9 | False | False |
| 17 | Cấm quay đầu | No U-Turn | 105 | 105 | False | 102 | 102 | 3 | 3 | 0 | 0 | False | True |
| 18 | Cấm ô tô khách và ô tô tải | No Passenger Cars and Trucks | 154 | 214 | False | 109 | 148 | 26 | 34 | 19 | 32 | False | False |
| 19 | Cấm rẽ phải và quay đầu | No U-Turn and No Right Turn | 29 | 29 | True | 25 | 25 | 3 | 3 | 1 | 1 | False | False |
| 20 | Cấm ô tô | No Cars Allowed | 52 | 52 | False | 50 | 50 | 1 | 1 | 1 | 1 | False | False |
| 21 | Đường bị thu hẹp về phía trái | Narrow Road on the Left | 11 | 11 | True | 9 | 9 | 2 | 2 | 0 | 0 | False | True |
| 22 | Gồ giảm tốc phía trước | Uneven Road | 92 | 131 | False | 52 | 52 | 14 | 22 | 26 | 57 | False | False |
| 23 | Cấm xe hai và ba bánh | No Two or Three-wheeled Vehicles | 465 | 465 | False | 357 | 357 | 51 | 51 | 57 | 57 | False | False |
| 24 | Kiểm tra | Customs Checkpoint | 56 | 56 | False | 21 | 21 | 12 | 12 | 23 | 23 | False | False |
| 25 | Chỉ dành cho xe máy* | Motorcycles Only | 25 | 25 | True | 17 | 17 | 7 | 7 | 1 | 1 | False | False |
| 26 | Chướng ngoại vật phía trước | Obstacle on the Road | 80 | 80 | False | 63 | 63 | 9 | 9 | 8 | 8 | False | False |
| 27 | Trẻ em | Children Present | 36 | 36 | False | 36 | 36 | 0 | 0 | 0 | 0 | True | True |
| 28 | Xe tải và xe công* | Trucks and Containers | 27 | 27 | True | 26 | 26 | 1 | 1 | 0 | 0 | False | True |
| 29 | Cấm mô tô và xe máy | No Motorcycles Allowed | 45 | 45 | False | 45 | 45 | 0 | 0 | 0 | 0 | True | True |
| 30 | Chỉ dành cho xe tải* | Trucks Only | 138 | 138 | False | 80 | 80 | 50 | 50 | 8 | 8 | False | False |
| 31 | Đường có camera giám sát | Road with Surveillance Camera | 38 | 38 | False | 16 | 16 | 3 | 3 | 19 | 19 | False | False |
| 32 | Cấm rẽ phải | No Right Turn | 186 | 186 | False | 124 | 124 | 43 | 43 | 19 | 19 | False | False |
| 33 | Nhiều chỗ ngoặt nguy hiểm liên tiếp, chỗ đầu tiên sang phải | Double curve first to right | 19 | 19 | True | 19 | 19 | 0 | 0 | 0 | 0 | True | True |
| 34 | Cấm xe sơ-mi rơ-moóc | No Containers Allowed | 82 | 82 | False | 64 | 64 | 8 | 8 | 10 | 10 | False | False |
| 35 | Cấm rẽ trái và phải | No Left or Right Turn | 87 | 87 | False | 83 | 83 | 3 | 3 | 1 | 1 | False | False |
| 36 | Cấm đi thẳng và rẽ phải | No Straight and Right Turn | 75 | 75 | False | 27 | 27 | 40 | 40 | 8 | 8 | False | False |
| 37 | Đường giao nhau (ngã ba bên trái) | Intersection with T-Junction | 47 | 47 | False | 26 | 26 | 13 | 13 | 8 | 8 | False | False |
| 38 | Giới hạn tốc độ (50km/h) | Speed limit (50km/h) | 114 | 189 | False | 102 | 169 | 9 | 14 | 3 | 6 | False | False |
| 39 | Giới hạn tốc độ (60km/h) | Speed limit (60km/h) | 342 | 459 | False | 216 | 303 | 17 | 23 | 109 | 133 | False | False |
| 40 | Giới hạn tốc độ (80km/h) | Speed limit (80km/h) | 210 | 210 | False | 129 | 129 | 7 | 7 | 74 | 74 | False | False |
| 41 | Giới hạn tốc độ (40km/h) | Speed limit (40km/h) | 274 | 275 | False | 190 | 191 | 40 | 40 | 44 | 44 | False | False |
| 42 | Các xe chỉ được rẽ trái | Left Turn | 21 | 21 | True | 17 | 17 | 0 | 0 | 4 | 4 | True | False |
| 43 | Chiều cao tĩnh không thực tế | Low Clearance | 27 | 27 | True | 24 | 24 | 1 | 1 | 2 | 2 | False | False |
| 44 | Nguy hiểm khác | Other Danger | 3 | 3 | True | 3 | 3 | 0 | 0 | 0 | 0 | True | True |
| 45 | Đường một chiều | One-way street | 190 | 195 | False | 147 | 152 | 25 | 25 | 18 | 18 | False | False |
| 46 | Cấm đỗ xe | No Parking | 423 | 435 | False | 298 | 300 | 58 | 58 | 67 | 77 | False | False |
| 47 | Cấm ô tô quay đầu xe (được rẽ trái) | No U-Turn for Cars | 16 | 16 | True | 10 | 10 | 6 | 6 | 0 | 0 | False | True |
| 48 | Giao nhau với đường sắt có rào chắn | Level Crossing with Barriers | 41 | 41 | False | 41 | 41 | 0 | 0 | 0 | 0 | True | True |
| 49 | Cấm rẽ trái và quay đầu xe | No U-Turn and No Left Turn | 120 | 221 | False | 75 | 150 | 36 | 53 | 9 | 18 | False | False |
| 50 | Chỗ ngoặt nguy hiểm vòng bên phải | Danger zone on the right | 105 | 121 | False | 64 | 75 | 5 | 10 | 36 | 36 | False | False |
| 51 | Chú ý chướng ngại vật – vòng tránh sang bên phải | Warning: Obstacle ahead – pass on the right | 5 | 5 | True | 5 | 5 | 0 | 0 | 0 | 0 | True | True |

## Số crop theo class

| class_id | crop_count |
| --- | --- |
| 0 | 624 |
| 1 | 44 |
| 2 | 806 |
| 3 | 778 |
| 4 | 66 |
| 5 | 512 |
| 6 | 364 |
| 7 | 494 |
| 8 | 426 |
| 9 | 86 |
| 10 | 2074 |
| 11 | 52 |
| 12 | 560 |
| 13 | 744 |
| 14 | 170 |
| 15 | 58 |
| 16 | 146 |
| 17 | 210 |
| 18 | 428 |
| 19 | 58 |
| 20 | 104 |
| 21 | 22 |
| 22 | 262 |
| 23 | 930 |
| 24 | 112 |
| 25 | 50 |
| 26 | 160 |
| 27 | 72 |
| 28 | 54 |
| 29 | 90 |
| 30 | 276 |
| 31 | 76 |
| 32 | 372 |
| 33 | 38 |
| 34 | 162 |
| 35 | 174 |
| 36 | 150 |
| 37 | 94 |
| 38 | 378 |
| 39 | 918 |
| 40 | 420 |
| 41 | 550 |
| 42 | 42 |
| 43 | 54 |
| 44 | 6 |
| 45 | 390 |
| 46 | 870 |
| 47 | 32 |
| 48 | 82 |
| 49 | 442 |
| 50 | 242 |
| 51 | 10 |

## Cấu hình augmentation

- Crop pad: 10%; kích thước crop: (64, 128).
- Augmentation chỉ áp dụng cho train; không dùng horizontal/vertical flip.
- Phép biến đổi: rotate ±10°, brightness/contrast, gamma, affine, Gaussian noise, motion blur, perspective nhẹ và image compression.

## Kết quả ablation

# Kết luận ablation

Biến thể đạt Macro-F1 cao nhất trên validation là **Gaussian Blur** (Macro-F1=0.7355, Accuracy=0.9104). So với không xử lý, Macro-F1 thay đổi +0.0058. Chỉ nên đưa biến thể này vào pipeline chính thức nếu lợi ích lặp lại được trên nhiều seed và test set độc lập; nếu chênh lệch nhỏ, giữ ảnh gốc để tránh làm mất chi tiết/đổi phân bố màu.


## Kiểm tra leakage và split

# Báo cáo chia tập dữ liệu

- Seed được chọn: **72** (SEED=42, 50 lần thử).
- Điểm `(cặp lớp-split thiếu train, cặp lớp-split thiếu val/test, lệch tỉ lệ, lệch phân bố lớp)`: `(0, 17, 0.030348258706467762, 0.02004730090161061)`.

## Quy mô split

| index | image_count | group_count |
| --- | --- | --- |
| train | 2300 | 283 |
| val | 456 | 53 |
| test | 460 | 59 |

| Split | Số bbox | Tỉ lệ ảnh |
|---|---:|---:|
| train | 6022 | 71.5% (mục tiêu 70%) |
| val | 1009 | 14.2% (mục tiêu 15%) |
| test | 1303 | 14.3% (mục tiêu 15%) |

## Phân bố bbox theo lớp và split

| class_id | class_name | image_count | is_rare | train_images | train_bboxes | val_images | val_bboxes | test_images | test_bboxes | missing_val_or_test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | W.224 | 312 | False | 224 | 224 | 33 | 33 | 55 | 55 | False |
| 1 | W.205c | 22 | True | 14 | 14 | 4 | 4 | 4 | 4 | False |
| 2 | P.102 | 467 | False | 336 | 336 | 33 | 33 | 98 | 101 | False |
| 3 | R.302a | 454 | False | 332 | 332 | 35 | 35 | 87 | 87 | False |
| 4 | W.205a | 33 | False | 12 | 12 | 9 | 9 | 12 | 12 | False |
| 5 | W.207 | 256 | False | 190 | 190 | 37 | 37 | 29 | 29 | False |
| 6 | W.201a | 163 | False | 139 | 157 | 12 | 12 | 12 | 13 | False |
| 7 | P.123a | 247 | False | 186 | 186 | 23 | 23 | 38 | 38 | False |
| 8 | I.434a | 213 | False | 185 | 185 | 18 | 18 | 10 | 10 | False |
| 9 | R.303 | 43 | False | 39 | 39 | 2 | 2 | 2 | 2 | False |
| 10 | P.130 | 1030 | False | 789 | 828 | 122 | 123 | 119 | 120 | False |
| 11 | I.409 | 26 | True | 18 | 18 | 3 | 3 | 5 | 5 | False |
| 12 | R.415a | 279 | False | 235 | 236 | 25 | 25 | 19 | 19 | False |
| 13 | W.245a | 371 | False | 214 | 214 | 88 | 89 | 69 | 69 | False |
| 14 | P.106a*Xe tải | 47 | False | 9 | 11 | 10 | 10 | 28 | 64 | False |
| 15 | W.203c | 29 | True | 20 | 20 | 8 | 8 | 1 | 1 | False |
| 16 | P.117* | 73 | False | 61 | 61 | 3 | 3 | 9 | 9 | False |
| 17 | P.124a* | 105 | False | 102 | 102 | 3 | 3 | 0 | 0 | True |
| 18 | P.107 | 154 | False | 109 | 148 | 26 | 34 | 19 | 32 | False |
| 19 | P.124d | 29 | True | 25 | 25 | 3 | 3 | 1 | 1 | False |
| 20 | P.103a | 52 | False | 50 | 50 | 1 | 1 | 1 | 1 | False |
| 21 | W.203b | 11 | True | 9 | 9 | 2 | 2 | 0 | 0 | True |
| 22 | W.221b | 92 | False | 52 | 52 | 14 | 22 | 26 | 57 | False |
| 23 | P.111 | 465 | False | 357 | 357 | 51 | 51 | 57 | 57 | False |
| 24 | P.129 | 56 | False | 21 | 21 | 12 | 12 | 23 | 23 | False |
| 25 | S.505a*Xe máy | 25 | True | 17 | 17 | 7 | 7 | 1 | 1 | False |
| 26 | W.246a | 80 | False | 63 | 63 | 9 | 9 | 8 | 8 | False |
| 27 | W.225 | 36 | False | 36 | 36 | 0 | 0 | 0 | 0 | True |
| 28 | S.505a*Xe tải và công | 27 | True | 26 | 26 | 1 | 1 | 0 | 0 | True |
| 29 | P.104 | 45 | False | 45 | 45 | 0 | 0 | 0 | 0 | True |
| 30 | S.505a*Xe tải | 138 | False | 80 | 80 | 50 | 50 | 8 | 8 | False |
| 31 | Camera | 38 | False | 16 | 16 | 3 | 3 | 19 | 19 | False |
| 32 | P.123b | 186 | False | 124 | 124 | 43 | 43 | 19 | 19 | False |
| 33 | W.202b | 19 | True | 19 | 19 | 0 | 0 | 0 | 0 | True |
| 34 | B.8a | 82 | False | 64 | 64 | 8 | 8 | 10 | 10 | False |
| 35 | P.137 | 87 | False | 83 | 83 | 3 | 3 | 1 | 1 | False |
| 36 | P.139 | 75 | False | 27 | 27 | 40 | 40 | 8 | 8 | False |
| 37 | W.205b | 47 | False | 26 | 26 | 13 | 13 | 8 | 8 | False |
| 38 | P.127*50 | 114 | False | 102 | 169 | 9 | 14 | 3 | 6 | False |
| 39 | P.127*60 | 342 | False | 216 | 303 | 17 | 23 | 109 | 133 | False |
| 40 | P.127*80 | 210 | False | 129 | 129 | 7 | 7 | 74 | 74 | False |
| 41 | P.127*40 | 274 | False | 190 | 191 | 40 | 40 | 44 | 44 | False |
| 42 | R.301e | 21 | True | 17 | 17 | 0 | 0 | 4 | 4 | True |
| 43 | W.239b* | 27 | True | 24 | 24 | 1 | 1 | 2 | 2 | False |
| 44 | W.233 | 3 | True | 3 | 3 | 0 | 0 | 0 | 0 | True |
| 45 | I.407a | 190 | False | 147 | 152 | 25 | 25 | 18 | 18 | False |
| 46 | P.131a | 423 | False | 298 | 300 | 58 | 58 | 67 | 77 | False |
| 47 | P.124b1 | 16 | True | 10 | 10 | 6 | 6 | 0 | 0 | True |
| 48 | W.210 | 41 | False | 41 | 41 | 0 | 0 | 0 | 0 | True |
| 49 | P.124c | 120 | False | 75 | 150 | 36 | 53 | 9 | 18 | False |
| 50 | W.201b | 105 | False | 64 | 75 | 5 | 10 | 36 | 36 | False |
| 51 | W.246c | 5 | True | 5 | 5 | 0 | 0 | 0 | 0 | True |

Lớp được xem là hiếm nếu số ảnh chứa lớp nhỏ hơn 30. Cột `missing_val_or_test` đánh dấu lớp không có bbox ở validation hoặc test.

## Rò rỉ giữa split

- Nhóm vắt qua nhiều split trong split gốc: **180**.
- Nhóm vắt qua nhiều split sau khi chia theo group: **0**.

Ảnh nền được gán nhãn phân tầng riêng. `split_original` chỉ dùng để đối chiếu, không được dùng làm nhãn huấn luyện hoặc đánh giá.

## Làm sạch và group

# Báo cáo làm sạch và gom nhóm

- Ảnh trong inventory: **3,216**
- Bbox còn lại sau làm sạch: **8,334**
- Bbox đã clip: **29**
- Bbox bị loại: **0**
- Ảnh không có bbox được giữ làm nền: **25**
- Số nhóm độc lập: **395**
- Nhóm lớn nhất: **95 ảnh (3.0%)**

## Phân bố kích thước nhóm (ảnh)

| stat | 0 |
| --- | --- |
| count | 395.0 |
| mean | 8.14 |
| std | 13.11 |
| min | 1.0 |
| 25% | 1.0 |
| 50% | 2.0 |
| 75% | 10.0 |
| max | 95.0 |

## Mẫu bbox bị clip

| filename | class_id | before | after | overflow_px | max_overflow_px |
| --- | --- | --- | --- | --- | --- |
| 0217.jpg | 49 | {"xmin": 908.00016, "ymin": 190.00008, "xmax": 960.00048, "ymax": 247.00032} | {"xmin": 908.00016, "ymin": 190.00008, "xmax": 960.0, "ymax": 247.00032} | {"left": 0.0, "top": 0.0, "right": 0.0004800000000386717, "bottom": 0.0} | 0.0004800000000386717 |
| 0248.jpg | 49 | {"xmin": 927.00048, "ymin": 158.99976, "xmax": 978.00048, "ymax": 213.99984} | {"xmin": 927.00048, "ymin": 158.99976, "xmax": 960.0, "ymax": 213.99984} | {"left": 0.0, "top": 0.0, "right": 18.00048000000004, "bottom": 0.0} | 18.00048000000004 |
| 0346.jpg | 7 | {"xmin": 891.00048, "ymin": 106.00011, "xmax": 960.00048, "ymax": 263.00025} | {"xmin": 891.00048, "ymin": 106.00011, "xmax": 960.0, "ymax": 263.00025} | {"left": 0.0, "top": 0.0, "right": 0.0004800000000386717, "bottom": 0.0} | 0.0004800000000386717 |
| 0360.jpg | 6 | {"xmin": 896.00016, "ymin": 243.99981, "xmax": 960.00048, "ymax": 303.99975} | {"xmin": 896.00016, "ymin": 243.99981, "xmax": 960.0, "ymax": 303.99975} | {"left": 0.0, "top": 0.0, "right": 0.0004800000000386717, "bottom": 0.0} | 0.0004800000000386717 |
| 0757.jpg | 43 | {"xmin": 920.00016, "ymin": 218.00016, "xmax": 960.00048, "ymax": 271.00008} | {"xmin": 920.00016, "ymin": 218.00016, "xmax": 960.0, "ymax": 271.00008} | {"left": 0.0, "top": 0.0, "right": 0.0004800000000386717, "bottom": 0.0} | 0.0004800000000386717 |
| 0809.jpg | 24 | {"xmin": 903.00048, "ymin": 376.99992, "xmax": 960.00048, "ymax": 434.00016} | {"xmin": 903.00048, "ymin": 376.99992, "xmax": 960.0, "ymax": 434.00016} | {"left": 0.0, "top": 0.0, "right": 0.0004800000000386717, "bottom": 0.0} | 0.0004800000000386717 |
| 0814.jpg | 16 | {"xmin": 933.00048, "ymin": 514.00008, "xmax": 960.00048, "ymax": 538.99992} | {"xmin": 933.00048, "ymin": 514.00008, "xmax": 960.0, "ymax": 538.99992} | {"left": 0.0, "top": 0.0, "right": 0.0004800000000386717, "bottom": 0.0} | 0.0004800000000386717 |
| 0838.jpg | 32 | {"xmin": 848.00016, "ymin": 143.0001, "xmax": 960.00048, "ymax": 265.00014} | {"xmin": 848.00016, "ymin": 143.0001, "xmax": 960.0, "ymax": 265.00014} | {"left": 0.0, "top": 0.0, "right": 0.0004800000000386717, "bottom": 0.0} | 0.0004800000000386717 |
| 1500.jpg | 32 | {"xmin": 891.00048, "ymin": 119.00034, "xmax": 960.00048, "ymax": 197.0001} | {"xmin": 891.00048, "ymin": 119.00034, "xmax": 960.0, "ymax": 197.0001} | {"left": 0.0, "top": 0.0, "right": 0.0004800000000386717, "bottom": 0.0} | 0.0004800000000386717 |
| 1536.jpg | 41 | {"xmin": 866.00016, "ymin": 31.999859999999995, "xmax": 960.00048, "ymax": 165.99978} | {"xmin": 866.00016, "ymin": 31.999859999999995, "xmax": 960.0, "ymax": 165.99978} | {"left": 0.0, "top": 0.0, "right": 0.0004800000000386717, "bottom": 0.0} | 0.0004800000000386717 |
| 1618.jpg | 37 | {"xmin": 343.00032000000004, "ymin": 410.00013, "xmax": 481.00032, "ymax": 540.00027} | {"xmin": 343.00032000000004, "ymin": 410.00013, "xmax": 481.00032, "ymax": 540.0} | {"left": 0.0, "top": 0.0, "right": 0.0, "bottom": 0.00027000000000043656} | 0.00027000000000043656 |
| 1619.jpg | 37 | {"xmin": 390.99984, "ymin": 398.00025, "xmax": 545.0001599999999, "ymax": 540.00027} | {"xmin": 390.99984, "ymin": 398.00025, "xmax": 545.0001599999999, "ymax": 540.0} | {"left": 0.0, "top": 0.0, "right": 0.0, "bottom": 0.00027000000000043656} | 0.00027000000000043656 |
| 1692.jpg | 20 | {"xmin": 932.00016, "ymin": 249.00021, "xmax": 960.00048, "ymax": 283.00023} | {"xmin": 932.00016, "ymin": 249.00021, "xmax": 960.0, "ymax": 283.00023} | {"left": 0.0, "top": 0.0, "right": 0.0004800000000386717, "bottom": 0.0} | 0.0004800000000386717 |
| 1766.jpg | 5 | {"xmin": 842.00016, "ymin": 127.99998, "xmax": 960.00048, "ymax": 260.99982} | {"xmin": 842.00016, "ymin": 127.99998, "xmax": 960.0, "ymax": 260.99982} | {"left": 0.0, "top": 0.0, "right": 0.0004800000000386717, "bottom": 0.0} | 0.0004800000000386717 |
| 2141.jpg | 5 | {"xmin": 921.00048, "ymin": 22.00014, "xmax": 960.00048, "ymax": 79.00038} | {"xmin": 921.00048, "ymin": 22.00014, "xmax": 960.0, "ymax": 79.00038} | {"left": 0.0, "top": 0.0, "right": 0.0004800000000386717, "bottom": 0.0} | 0.0004800000000386717 |
| 2412.jpg | 10 | {"xmin": 1811.00064, "ymin": 257.99958, "xmax": 1920.00096, "ymax": 383.99994} | {"xmin": 1811.00064, "ymin": 257.99958, "xmax": 1920.0, "ymax": 383.99994} | {"left": 0.0, "top": 0.0, "right": 0.0009600000000773434, "bottom": 0.0} | 0.0009600000000773434 |
| 2470.jpg | 45 | {"xmin": 1835.00064, "ymin": 372.00006, "xmax": 1920.00096, "ymax": 489.99978} | {"xmin": 1835.00064, "ymin": 372.00006, "xmax": 1920.0, "ymax": 489.99978} | {"left": 0.0, "top": 0.0, "right": 0.0009600000000773434, "bottom": 0.0} | 0.0009600000000773434 |
| 2489.jpg | 12 | {"xmin": 1636.00032, "ymin": 1.000079999999996, "xmax": 1920.00096, "ymax": 183.9996} | {"xmin": 1636.00032, "ymin": 1.000079999999996, "xmax": 1920.0, "ymax": 183.9996} | {"left": 0.0, "top": 0.0, "right": 0.0009600000000773434, "bottom": 0.0} | 0.0009600000000773434 |
| 2490.jpg | 12 | {"xmin": 1653.0, "ymin": 1.000079999999996, "xmax": 1920.00096, "ymax": 184.99968} | {"xmin": 1653.0, "ymin": 1.000079999999996, "xmax": 1920.0, "ymax": 184.99968} | {"left": 0.0, "top": 0.0, "right": 0.0009600000000773434, "bottom": 0.0} | 0.0009600000000773434 |
| 2491.jpg | 12 | {"xmin": 1686.00096, "ymin": 1.000079999999996, "xmax": 1920.00096, "ymax": 160.99991999999995} | {"xmin": 1686.00096, "ymin": 1.000079999999996, "xmax": 1920.0, "ymax": 160.99991999999995} | {"left": 0.0, "top": 0.0, "right": 0.0009600000000773434, "bottom": 0.0} | 0.0009600000000773434 |

## Ghi chú

- Ngưỡng pHash: Hamming <= 6.
- Ngưỡng liên tiếp theo tên file: gap <= 3, Hamming <= 14.
- Bbox có cạnh nhỏ hơn MIN_CROP_PX được giữ cho detection và đánh dấu `is_tiny=True`.

## Cảnh báo cần rà soát

- 13 lớp hiếm (<30 ảnh): 1 Đường giao nhau (ngã ba bên phải), 11 Chỗ quay xe, 15 Đường bị thu hẹp về phía phải, 19 Cấm rẽ phải và quay đầu, 21 Đường bị thu hẹp về phía trái, 25 Chỉ dành cho xe máy*, 28 Xe tải và xe công*, 33 Nhiều chỗ ngoặt nguy hiểm liên tiếp, chỗ đầu tiên sang phải, 42 Các xe chỉ được rẽ trái, 43 Chiều cao tĩnh không thực tế, 44 Nguy hiểm khác, 47 Cấm ô tô quay đầu xe (được rẽ trái), 51 Chú ý chướng ngại vật – vòng tránh sang bên phải
- Lớp thiếu bbox ở validation/test: 17 Cấm quay đầu (val=False, test=True), 21 Đường bị thu hẹp về phía trái (val=False, test=True), 27 Trẻ em (val=True, test=True), 28 Xe tải và xe công* (val=False, test=True), 29 Cấm mô tô và xe máy (val=True, test=True), 33 Nhiều chỗ ngoặt nguy hiểm liên tiếp, chỗ đầu tiên sang phải (val=True, test=True), 42 Các xe chỉ được rẽ trái (val=True, test=False), 44 Nguy hiểm khác (val=True, test=True), 47 Cấm ô tô quay đầu xe (được rẽ trái) (val=False, test=True), 48 Giao nhau với đường sắt có rào chắn (val=True, test=True), 51 Chú ý chướng ngại vật – vòng tránh sang bên phải (val=True, test=True)
- 0248.jpg có bbox vượt biên tối đa 18px; cần xem lại bằng mắt trước khi chốt dữ liệu.

## Quy tắc dùng dữ liệu

- Chỉ dùng `split` mới trong `split_manifest.csv`; `split_original` chỉ để so sánh.
- Detection dùng toàn bộ bbox đã clip, gồm cả bbox tiny.
- Classification chỉ dùng crop không tiny; HOG/SVC dùng 64×64 grayscale và cấu hình HOG trong `classification/64/hog_config.json`.
- File `data.yaml` trỏ tới bộ detection mới; không dùng split cũ để đánh giá.