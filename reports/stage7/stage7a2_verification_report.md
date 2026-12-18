# Stage 7A.2 — Independent YOLO Dataset Verification

## Trạng thái

**PASS** — label tree `clean_v2_yolo` đã được kiểm tra độc lập; `data.yaml` đã
được tạo và xác nhận đường dẫn ảnh/nhãn theo cơ chế của Ultralytics.

Không lặp lại conversion Stage 7A.1. Không chỉnh sửa ảnh hoặc label trong
`clean_v1` / `clean_v2_yolo`; không chạy training, inference hoặc benchmark.

## Kết quả kiểm tra dữ liệu

| Split | Ảnh | Label files | Bounding boxes |
|---|---:|---:|---:|
| Train | 1.839 | 1.839 | 4.848 |
| Validation | 355 | 355 | 805 |
| **Tổng** | **2.194** | **2.194** | **5.653** |

- Có đủ 52 class ID, từ 0 đến 51.
- Mọi dòng nhãn có đúng 5 trường; class ID nguyên, tọa độ số và chuẩn hóa trong
  `[0,1]`; width/height dương; cạnh bbox nằm trong biên ảnh.
- Tập filename ảnh và label khớp hoàn toàn cho cả hai split.
- Số bbox mỗi class ở train/validation khớp `detection_manifest.csv` và
  `metadata/class_mapping.csv`; class names trong cấu hình dùng đúng tên tiếng
  Việt theo class ID.
- Group overlap train/validation = 0. Manifest chỉ bao gồm train/val với
  provenance original-train; metadata ghi `test_accessed=false` và
  `unknown_accessed=false`.
- 9 class không có validation GT: `20, 21, 27, 29, 33, 42, 44, 48, 51`.
- Không phát hiện sai lệch trong các kiểm tra trên.

## Cấu hình và đường dẫn Ultralytics

Đã tạo `configs/yolo/clean_v1/data.yaml`. Do Ultralytics suy ra label path bằng
cách thay đoạn `images` thành `labels`, các ảnh và label phải có một root chung.
Để giữ nguyên dataset nguồn, cấu hình dùng một layout liên kết trong
`configs/yolo/clean_v1/dataset/`:

- 2.194 **hard link** file ảnh trỏ đến ảnh clean_v1; không sao chép nội dung file.
- Junction `labels/train` và `labels/val` trỏ đến label clean_v2_yolo.
- Ảnh nguồn và label đích không bị chỉnh sửa.

`data.yaml` dùng `path` tuyệt đối cho workspace hiện tại. Nếu chuyển project sang
máy khác, cần cập nhật `path` trong YAML và dựng lại các hard link/junction tương
ứng; không dùng trực tiếp cấu hình đường dẫn này ở Colab.

Đã parse YAML và đối chiếu đủ 52 tên với class mapping chính thức. Đã gọi
Ultralytics `check_det_dataset(..., autodownload=False)` với bước tải font Unicode
bị vô hiệu hóa, rồi xác nhận đường dẫn train/val và `img2label_paths` cho toàn bộ
2.194 cặp. Không tải model, font, dataset hoặc tài nguyên mạng.

## Môi trường cục bộ được quan sát

| Thành phần | Giá trị |
|---|---|
| Python | 3.14.2 |
| Ultralytics | 8.4.113 |
| PyTorch | 2.13.0 |
| CUDA khả dụng | Không |
| GPU / VRAM | Không có GPU CUDA |
| CPU | AMD Ryzen 5 3600 6-Core Processor |
| RAM tổng / khả dụng lúc kiểm tra | 31,95 / 12,74 GiB |
| Disk trống | 88,22 GiB |

Thông số trên là của môi trường đang mở workspace, không phải laptop i5/8GB mà
người dùng mô tả. Môi trường hiện tại không có CUDA; nên dùng Google Colab GPU
cho Stage 7B thay vì tự động chuyển sang CPU training.

## Artifact

- Cấu hình: `configs/yolo/clean_v1/data.yaml`
- Báo cáo kiểm tra: `reports/stage7/stage7a2_verification_report.md`
- Label đã xác minh: `data/processed/clean_v2_yolo/detection/labels/{train,val}/`

Chưa tạo hoặc chạy training script. Stage 7B chỉ nên tiếp tục sau khi người dùng
xác nhận kết quả và chuẩn bị môi trường GPU phù hợp.
