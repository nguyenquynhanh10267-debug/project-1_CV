# Stage 6B — Audit nguồn gốc validation

## Kết luận chính

95/456 ảnh trong `data/processed/detection/images/val/` thực sự thuộc danh sách test gốc, không phải nhãn metadata sai. Nguyên nhân là split hiện tại được tạo lại trên cả danh sách train và test gốc, thay vì giữ nguyên test gốc ngoài phạm vi phát triển.

Vì vậy:

- Validation sạch có nguồn gốc xác nhận là **355 ảnh**, **805 bounding box** và **802 crop 64×64**.
- **95 ảnh / 204 bounding box / 203 crop** phải loại khỏi validation do thuộc test gốc.
- **6 ảnh còn lại** có `split_original=unknown` và không có annotation; không đủ bằng chứng để xác nhận chúng không thuộc test, nên cũng cần loại khỏi đánh giá cho đến khi xác minh được nguồn.
- Trong 5.903 crop train Stage 6B, **1.148 crop** được tạo từ ảnh test gốc. Vì thế model Stage 6B, việc chọn hyperparameter và metric validation trước đây không đáp ứng điều kiện “không dùng test”.
- **Không chạy Phase E**. Không đọc pixel ảnh test, không train/inference, không dùng test để đánh giá và không sửa dữ liệu/model/artifact hiện hữu.

## Phạm vi và phương pháp

Đây là audit read-only. Đã đối chiếu tên file, metadata nguồn/split, annotation counts, crop manifest, pilot source manifest và các báo cáo provenance đã có. Đã đọc danh sách tên file trong `data/raw/vietnam_traffic_sign/split_dataset/test_files.txt` để xác nhận provenance; không mở nội dung ảnh test.

Không đọc ảnh test bằng OpenCV/PIL, không tính lại hash trên ảnh test, không chạy inference/training, không sửa hoặc xóa dữ liệu hay artifact hiện hữu. Báo cáo này là file mới duy nhất được tạo trong audit.

## Bằng chứng provenance

`train_files.txt` có 2.552 tên file và `test_files.txt` có 639 tên file. Tập filename tương ứng khớp chính xác với `split_original=train` và `split_original=test` trong `data/processed/metadata/split_manifest.csv` (lần lượt 2.552 và 639 file; không có giao nhau). Vì vậy trường `split_original` được xác nhận bằng split lists gốc, không phải suy đoán từ tên thư mục.

456 tên file trong thư mục validation khớp chính xác với 456 dòng `split=val` trong split manifest. Trong số đó, 95 tên có mặt trong `test_files.txt`; 355 tên có mặt trong `train_files.txt`; 6 tên không thuộc danh sách nào và có `split_original=unknown`.

| Split hiện tại | Ảnh tổng | Nguồn train gốc: ảnh / bbox | Nguồn test gốc: ảnh / bbox | Không rõ nguồn: ảnh / bbox |
|---|---:|---:|---:|---:|
| train | 2.300 | 1.839 / 4.848 | 445 / 1.174 | 16 / 0 |
| val | 456 | 355 / 805 | 95 / 204 | 6 / 0 |
| test | 460 | 358 / 1.036 | 99 / 267 | 3 / 0 |

Tổng cộng 639 ảnh từ `test_files.txt` được phân phối vào cả ba split hiện tại: **445 train + 95 val + 99 test**. Đây là bằng chứng trực tiếp rằng split hiện tại đã gộp nguồn train/test gốc rồi chia lại. 95 ảnh validation bị ảnh hưởng là test gốc thật; không có bằng chứng cho giả thuyết metadata bị gán nhầm.

Các con số bbox lấy từ split manifest khớp số dòng annotation khi lọc theo 456 filename validation: 805 dòng từ nguồn train gốc và 204 dòng từ nguồn test gốc. Sáu ảnh `unknown` không có annotation.

## Phạm vi validation có thể giữ lại

| Phân nhóm validation hiện tại | Ảnh | Annotation bbox | Crop 64×64 | Quyết định |
|---|---:|---:|---:|---|
| Nguồn train gốc đã xác nhận | 355 | 805 | 802 | Có thể dùng làm validation sạch sau khi tái tạo manifest/artifact |
| Nguồn test gốc đã xác nhận | 95 | 204 | 203 | Loại khỏi mọi train/validation; giữ ngoài phạm vi |
| Không rõ nguồn (`unknown`) | 6 | 0 | 0 | Cách ly, chưa dùng cho đến khi xác minh provenance |
| **Tổng hiện tại** | **456** | **1.009** | **1.005** | Không dùng nguyên trạng |

Nếu chỉ loại 95 ảnh có nhãn test gốc, còn 361 ảnh và 805 bbox; tuy nhiên sáu ảnh `unknown` vẫn không đủ căn cứ để tính là validation sạch. Con số an toàn được xác nhận hiện tại là **355 ảnh / 805 bbox**.

## Ảnh hưởng đến các giai đoạn đã chạy

Các con số dưới đây được tính bằng đối chiếu manifest và filename, không bằng cách đọc lại ảnh:

- Crop dataset Stage 6B train: 5.903 crop; 1.148 từ test gốc và 4.755 từ train gốc.
- Crop dataset Stage 6B validation: 1.005 crop; 203 từ test gốc và 802 từ train gốc.
- Stage 4 pilot source manifest: 25/100 ảnh train thuộc test gốc; 69/267 train crop tương ứng thuộc test gốc.
- Stage 4 pilot validation: 8/30 ảnh thuộc test gốc; 35/92 validation crop tương ứng thuộc test gốc.
- Do đó Stage 6B Phase B đã fit trên dữ liệu test gốc; Phase C đã dùng crop test gốc để chọn cấu hình; Phase D đã báo cáo metric trên một validation có 203 crop test gốc. Các metric/model này không thể được xem là đánh giá độc lập với test.
- Stage 4/Stage 6 pilot artifacts trước đó cũng bao gồm một phần test gốc theo cùng nguồn filename. Phase E được dừng trước khi inference, nên không phát sinh kết quả Phase E trên 456 ảnh.

Các artifact cũ được giữ nguyên, không ghi đè hay xóa. Cần đánh dấu chúng là kết quả từ split hiện tại có provenance nhiễm test, không dùng làm bằng chứng hiệu năng test-independent.

## Rà soát trùng ảnh và rò rỉ giữa split

- `split_manifest.csv` và `image_groups.csv` chứa 3.216 ảnh, 395 `group_id`. Số group theo split hiện tại là train=283, val=53, test=59.
- Không có `group_id` giao nhau giữa train/val, train/test hoặc val/test. Theo group metadata hiện có, các ảnh cùng nhóm được giữ trong cùng một split hiện tại.
- Tuy nhiên, các group chứa cả nhãn nguồn train và test: 126 group train, 26 group val, 28 group test. Điều này phù hợp với việc nhóm các ảnh liên quan trước khi chia lại, nhưng không làm cho ảnh nguồn test trở thành dữ liệu train/validation hợp lệ.
- Báo cáo audit dataset cũ ghi nhận 0 nhóm trùng MD5, 521 nhóm gần trùng pHash (Hamming ≤ 6), trong đó 234 nhóm giao qua split nguồn. Báo cáo preprocessing sau đó ghi 180 group giao qua split gốc và 0 group giao qua split mới. Hai báo cáo dùng thống kê/định nghĩa khác nhau; không thể đối chiếu chính xác hơn từ các artifact tổng hợp hiện có.
- Không chạy hash mới trên ảnh test theo giới hạn của audit này. Do đó kết luận duplicate ở đây dựa trên group metadata và báo cáo hash đã lưu; chưa phải một lần xác minh pixel/hash độc lập cho toàn bộ ba split.

## Nguyên nhân gốc

Quy trình tiền xử lý dùng `split` mới trong `split_manifest.csv` để chia theo group, còn `split_original` chỉ được dùng để đối chiếu. Cách làm này đã phân phối các file từ danh sách test gốc vào train và validation hiện tại. Các audit Stage 4/6B trước đây xác nhận số lượng theo split mới nhưng không chặn nguồn `split_original=test`, nên nhiễm provenance không được phát hiện trước khi train/evaluate.

## Phương án khắc phục đề xuất

1. Giữ nguyên, không dùng 639 filename trong `test_files.txt` cho bất kỳ train, validation, tuning hay pilot nào.
2. Tạm cách ly sáu ảnh validation `unknown`; chỉ đưa vào sau khi xác minh được nguồn và annotation policy.
3. Với dữ liệu đã tách sẵn, phạm vi bảo thủ có thể dùng mà không đụng thư mục test hiện tại là:
   - Train: 1.839 ảnh nguồn train gốc trong split hiện tại train, 4.848 bbox, 4.755 crop 64×64.
   - Validation: 355 ảnh nguồn train gốc trong split hiện tại val, 805 bbox, 802 crop 64×64.
   - Các group hiện disjoint giữa hai split này theo `group_id`.
4. Tạo manifest/versioned outputs mới cho tập đã lọc, chạy lại audit Stage 6B và các phase train/tuning/classification trên phạm vi sạch. Không ghi đè model/report cũ; ghi rõ các kết quả cũ bị ảnh hưởng.
5. Chỉ xem xét end-to-end Phase E sau khi người dùng duyệt manifest sạch và phạm vi đánh giá mới. Phase E hiện chưa chạy.

## Artifact và nguồn tham chiếu

- `data/processed/metadata/split_manifest.csv`
- `data/processed/metadata/image_groups.csv`
- `data/processed/metadata/annotations_fixed.csv`
- `data/raw/vietnam_traffic_sign/split_dataset/train_files.txt`
- `data/raw/vietnam_traffic_sign/split_dataset/test_files.txt`
- `reports/preprocessing/tables/classification_manifest.csv`
- `data/processed/flatten_v2/pilot/selected_source_images.csv`
- `reports/preprocessing/split_report.md`
- `reports/data_audit/data_quality_report.md`
- `reports/stage6b/data_audit.md`
