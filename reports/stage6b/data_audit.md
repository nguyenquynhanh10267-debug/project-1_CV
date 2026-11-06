# Stage 6B — Giai đoạn A: Audit dữ liệu trước huấn luyện

- Thời điểm audit: 2026-11-06T00:05:25+07:00.
- Phạm vi thực thi: crop train/validation 64×64 và artifact pilot Stage 4 đã lưu.
- Không huấn luyện, không fit preprocessing, không sửa annotation/crop manifest/class mapping.
- Không mở hoặc xử lý dữ liệu ngoài hai split train và validation.

## A1. Dữ liệu crop

- Manifest đã đối chiếu: `reports\preprocessing\tables\classification_manifest.csv`.
- Thư mục crop được Stage 4 sử dụng: `data\processed\classification\64`.
- Đường dẫn dự kiến trong yêu cầu (`dataset\processed\classification\64`) có train=0, validation=0 file; crop thực tế đầy đủ nằm dưới `data/processed/...`.
- Crop trong manifest: train **5,903**, validation **1,005**; khớp crop distribution Stage 4: **True**.
- File hiện có ở hai thư mục split: train **5,903**, validation **1,005**.
- Số crop manifest khớp với số file trên đĩa theo từng class: **True**.
- Ảnh thiếu theo manifest: **0**; crop trên đĩa không có manifest entry: **0**; ảnh không giải mã được/rỗng hoặc lỗi đọc: **0**.
- Kích thước/format đọc được: {(64, 64, 3): 6908}; phần mở rộng: {'.png': 6908}.
- Nhóm MD5 trùng chính xác: **0** nhóm, **0** file thuộc nhóm trùng.
- Group ID giao nhau train/validation: **0**; source image giao nhau: **0**.
- Class mapping có đúng 52 class ID 0–51; mapping class name khớp Stage 4: **có**.
- Thư mục class có file: train **52/52**, validation **45/52**.
- Phân bố crop train: min **3** (class 44), max **797** (class 10), max/min **265.67**.
- Class có train crop <10: **3**; <30: **19**; <50: **23**.
- Số annotation train/validation theo class được đối chiếu từ bảng audit Stage 4 (`class_distribution.csv`), không đọc lại annotation nguồn.

### Kết quả theo từng lớp

| Class ID | Tên class | Train annotations | Train crops | Validation annotations | Validation crops |
|---:|---|---:|---:|---:|---:|
| 0 | Pedestrian Crossing | 224 | 224 | 33 | 33 |
| 1 | Equal-level Intersection | 14 | 14 | 4 | 4 |
| 2 | No Entry | 336 | 293 | 33 | 32 |
| 3 | Right Turn Only | 332 | 288 | 35 | 35 |
| 4 | Intersection | 12 | 12 | 9 | 9 |
| 5 | Intersection with a non-priority road | 190 | 190 | 37 | 37 |
| 6 | Danger zone on the left | 157 | 157 | 12 | 12 |
| 7 | No Left Turn | 186 | 186 | 23 | 23 |
| 8 | Bus Stop | 185 | 185 | 18 | 18 |
| 9 | Roundabout | 39 | 39 | 2 | 2 |
| 10 | No Stopping and No Parking | 828 | 797 | 123 | 120 |
| 11 | U-Turn Allowed | 18 | 18 | 3 | 3 |
| 12 | Lane Allocation | 236 | 236 | 25 | 25 |
| 13 | Slow Down | 214 | 214 | 89 | 89 |
| 14 | No Trucks Allowed | 11 | 11 | 10 | 10 |
| 15 | Narrow Road on the Right | 20 | 20 | 8 | 8 |
| 16 | Height Limit | 61 | 61 | 3 | 3 |
| 17 | No U-Turn | 102 | 102 | 3 | 3 |
| 18 | No Passenger Cars and Trucks | 148 | 148 | 34 | 34 |
| 19 | No U-Turn and No Right Turn | 25 | 25 | 3 | 3 |
| 20 | No Cars Allowed | 50 | 50 | 1 | 1 |
| 21 | Narrow Road on the Left | 9 | 9 | 2 | 2 |
| 22 | Uneven Road | 52 | 52 | 22 | 22 |
| 23 | No Two or Three-wheeled Vehicles | 357 | 357 | 51 | 51 |
| 24 | Customs Checkpoint | 21 | 21 | 12 | 12 |
| 25 | Motorcycles Only | 17 | 17 | 7 | 7 |
| 26 | Obstacle on the Road | 63 | 63 | 9 | 9 |
| 27 | Children Present | 36 | 36 | 0 | 0 |
| 28 | Trucks and Containers | 26 | 26 | 1 | 1 |
| 29 | No Motorcycles Allowed | 45 | 45 | 0 | 0 |
| 30 | Trucks Only | 80 | 80 | 50 | 50 |
| 31 | Road with Surveillance Camera | 16 | 16 | 3 | 3 |
| 32 | No Right Turn | 124 | 124 | 43 | 43 |
| 33 | Double curve first to right | 19 | 19 | 0 | 0 |
| 34 | No Containers Allowed | 64 | 63 | 8 | 8 |
| 35 | No Left or Right Turn | 83 | 83 | 3 | 3 |
| 36 | No Straight and Right Turn | 27 | 27 | 40 | 40 |
| 37 | Intersection with T-Junction | 26 | 26 | 13 | 13 |
| 38 | Speed limit (50km/h) | 169 | 169 | 14 | 14 |
| 39 | Speed limit (60km/h) | 303 | 303 | 23 | 23 |
| 40 | Speed limit (80km/h) | 129 | 129 | 7 | 7 |
| 41 | Speed limit (40km/h) | 191 | 191 | 40 | 40 |
| 42 | Left Turn | 17 | 17 | 0 | 0 |
| 43 | Low Clearance | 24 | 24 | 1 | 1 |
| 44 | Other Danger | 3 | 3 | 0 | 0 |
| 45 | One-way street | 152 | 152 | 25 | 25 |
| 46 | No Parking | 300 | 300 | 58 | 58 |
| 47 | No U-Turn for Cars | 10 | 10 | 6 | 6 |
| 48 | Level Crossing with Barriers | 41 | 41 | 0 | 0 |
| 49 | No U-Turn and No Left Turn | 150 | 150 | 53 | 53 |
| 50 | Danger zone on the right | 75 | 75 | 10 | 10 |
| 51 | Warning: Obstacle ahead – pass on the right | 5 | 5 | 0 | 0 |

## A2. Model pilot và background

- Model classification Stage 4: `models\classical_cv\flatten_v2\pilot\svm.joblib`; pilot summary ghi **267** crop train trên 100 ảnh, không phải toàn bộ 5,903 crop.
- Model classification nhận **52 class**, ID từ 0 đến 51; **không có background class**.
- Tham số thực tế `svm.joblib`: kernel=rbf, C=1.0, gamma=scale, class_weight=balanced, PCA/scaler theo selected config đều tắt.
- Preprocessing pilot: RGB, resize 32×32, Flatten 3,072 feature, float [0,1], không blur/CLAHE; xác nhận từ `models\classical_cv\flatten_v2\pilot\selected_config.json` và hàm preprocessing.
- Có model candidate riêng `models\classical_cv\flatten_v2\pilot\candidate_svm.joblib` với **53 class ID 0–52**; ID 52 là background theo candidate config, không thuộc 52 lớp biển.
- Candidate model pilot dùng 988 crop-record: foreground 659, background 329. Nguồn background: negative candidate 303, random background 26; foreground gồm crop GT, jitter và matched candidate.
- Tham số candidate SVM: kernel=rbf, C=1.0, gamma=scale, class_weight=balanced; decision score không phải xác suất.
- Kết luận: không được gán background cho 5,903 classification crop. Full-data classifier theo thiết kế hiện tại là bài toán 52 lớp; background handling cho end-to-end phải được xác định riêng, không thể giả định model phân loại crop GT có class 53.

## A3. Mất cân bằng và điều kiện trước khi tiếp tục

- Train crop theo class: nhỏ nhất 3, lớn nhất 797, tỷ lệ max/min 265.67. Xem `class_distribution.csv` để biết lớp nào dưới 10/30/50 crop.
- Validation có crop cho **45/52** class; lớp không có validation crop giữ count 0, không thể tính metric validation cho các lớp đó.
- Baseline train/evaluation có thể tiếp tục với split hiện hữu sau xác nhận; validation chỉ để so sánh model, không fit scaler/PCA hay training step.
- Trước phần end-to-end Stage 6B cần quyết định semantics background: giữ candidate SVM Stage 4 làm gate riêng, hay một protocol khác có nhãn/dữ liệu background đã được phê duyệt. Audit này không tạo nhãn hay thay pipeline.

## Artifacts

- `data_audit.md`
- `class_distribution.csv`
- `crop_integrity.csv`
