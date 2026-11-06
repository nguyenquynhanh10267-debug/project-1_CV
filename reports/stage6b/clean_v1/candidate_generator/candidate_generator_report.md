# Candidate Generator — clean_v1 validation

- Candidate Generator hiện có được tái sử dụng nguyên trạng; không dùng SVM/background gate.
- HSV thresholds được calibrate từ clean train, lưu và SHA-256 khóa trước lần đọc validation đầu tiên.
- Validation: 355 ảnh / 805 GT; IoU≥0,5, stable score-descending greedy one-to-one, class-agnostic.
- Precision = matched candidate / proposals; recall = matched GT / GT; F1 là harmonic mean. Macro = trung bình per-image; micro = aggregate counts.
- Candidate chưa matched không được mặc định diễn giải là false positive đã xác minh.
- Validation manifest được đọc trước freeze để kiểm tra split/count; không đọc validation pixels/metrics trước khi freeze. Calibration dùng pixels và GT từ clean train.

## HSV calibration (clean train only)

- Nguồn calibration: **1839 ảnh, 4848 bbox**; số pixel được lấy mẫu theo màu nằm trong bảng dưới.
- Hue range được ước lượng theo percentile 1–99 (circular cho đỏ); S_min/V_min theo percentile 10. Cấu hình trong YAML đã được freeze trước validation.

| Màu | H ranges | S_min | V_min | Bbox có mẫu | Pixel mẫu |
|---|---|---:|---:|---:|---:|
| red | `[[0, 12], [168, 179]]` | 48 | 75 | 3508 | 1057473 |
| yellow | `[[13, 42]]` | 46 | 53 | 2289 | 484344 |
| blue | `[[95, 134]]` | 47 | 80 | 2719 | 839364 |

## Tổng thể

| Ảnh | GT | Proposals | Matched | Missed | Recall macro | Recall micro | Precision macro/micro | F1 macro/micro | Proposals/ảnh | Runtime mean/ảnh (s) | Runtime p95 (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 355 | 805 | 17667 | 319 | 486 | 0.4466 | 0.3963 | 0.0205/0.0181 | 0.0376/0.0345 | 49.77 | 0.0197 | 0.0439 |

## Recall theo kích thước cạnh ngắn

| Nhóm | GT | Matched | Missed | Recall |
|---|---:|---:|---:|---:|
| <16 px | 52 | 9 | 43 | 0.17307692307692307 |
| 16–31 px | 244 | 50 | 194 | 0.20491803278688525 |
| >=32 px | 509 | 260 | 249 | 0.5108055009823183 |

## Recall theo class

Chi tiết đủ 52 lớp nằm trong `per_class_recall.csv`; lớp không có validation GT có recall `N/A`.

## Misses

- Missed GT: **486**; các nguyên nhân ghi trong CSV là chẩn đoán hình học theo matching, không phải xác nhận lỗi nhãn.
- Ảnh visualization được lưu: **260** trong `missed_visualizations/` (đỏ=GT bị bỏ sót, xanh=candidate).
- Nếu best candidate IoU≥0,5 nhưng GT vẫn unmatched, ghi `candidate_conflict_after_greedy_assignment`; nếu không, `no_candidate_iou_at_least_0.5`.

## Kết luận/giới hạn

- Đây là baseline hình học/màu không phân lớp; candidate recall cần đủ trước khi thêm background gate/classifier.
- Validation chỉ chứa GT của 43/52 lớp; 9 lớp còn lại không thể có recall validation có ý nghĩa.
- Nhóm <16 px có ít mẫu; kết quả nhóm này cần được cân nhắc cùng support và từng miss.
- Threshold đã freeze trước validation; mọi thay đổi sau khi xem kết quả sẽ là tuning và cần được ghi nhận riêng.
- Không truy cập test/unknown; không training, HPO hoặc sử dụng Candidate SVM Stage 4.

## Sẵn sàng chuyển sang huấn luyện SVM?

- **Chưa đủ cho pipeline end-to-end**: candidate chỉ khớp 319/805 GT (micro recall 39.6%); SVM không thể phân loại 486 GT mà generator chưa đề xuất.
- Nhóm cạnh ngắn <16 px chỉ đạt 17.3% recall (9/52); đây là điểm yếu rõ rệt cần được xử lý trước khi kỳ vọng detection tốt.
- Đây không phải ngưỡng pass/fail đã định trước; kết luận dựa trên số liệu thực nghiệm và giới hạn không thể khôi phục proposal bị bỏ sót. Có thể huấn luyện classifier riêng trên crop, nhưng chưa nên coi candidate pipeline này là đầu vào detection đủ tin cậy.

## Reproducibility

- Frozen config: `candidate_generator_config.json`; thresholds SHA-256: `8ddd75c3952d9daae6a4b624c602ca3de9711c14e6652c748ddb2aee2e14ac30`.
- Generator source SHA-256: `ed72bdeab9c7cc53e30dafd406b04c30731eb85e460bfffd3fb37539e25cde88`.
- Hình học: blur 3×3, open/close ellipse 3×3 ×1, min side 12, contour area 18, aspect 0,5–2,0, no max side, NMS IoU 0,45.
