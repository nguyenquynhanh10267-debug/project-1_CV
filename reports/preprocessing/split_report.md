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