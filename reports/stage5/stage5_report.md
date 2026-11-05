# Stage 5 — Tinh chỉnh Candidate Generator

## Phạm vi và giữ nguyên

- Dùng đúng 100 ảnh train pilot đã lưu để thống kê màu bbox và đúng 30 ảnh validation pilot để đánh giá.
- Không đọc test, không chạy full, không huấn luyện lại hoặc thay đổi SVM.
- Dùng nguyên annotations, seed 42, IoU matching threshold 0.5, crop BGR gốc và Stage 4 batch preprocessing RGB 32×32 của candidate SVM.
- Kết quả chỉ là pilot trên 30 ảnh; không được diễn giải như khả năng tổng quát hóa toàn bộ dataset.

## Cấu hình baseline đã xác nhận

- HSV: red H=1–18/163–179 S≥48 V≥61; blue H=101–132 S≥49 V≥69; yellow H=10–41 S≥47 V≥53.
- Gaussian blur 3×3 trước HSV. Opening rồi closing một lần, ellipse 3×3.
- `RETR_EXTERNAL` + `CHAIN_APPROX_SIMPLE`; bbox từ `cv2.boundingRect`.
- Filter: cạnh nhỏ nhất ≥12 px; contour area ≥max(18, scale theo ảnh); aspect ratio 0,5–2,0; không có giới hạn kích thước tối đa. Solidity/circularity chỉ chấm score.
- NMS greedy, suppress khi IoU >0,45.
- Baseline đối chiếu trực tiếp 30 dòng Stage 4; số candidate và matched TP phải khớp từng ảnh.
- Mean macro recall=0.4375, macro precision=0.0337, micro recall=0.4194, micro precision=0.0303, proposals/image=42.93, generator seconds/image=0.0148.

## Định nghĩa metric

- Macro recall/precision: tính trên từng ảnh rồi lấy trung bình không trọng số; ảnh không có proposal có precision 0.
- Macro F1 là trung bình F1 riêng của từng ảnh, không phải harmonic mean của hai giá trị macro.
- Micro recall = tổng GT ghép một-một IoU≥0,5 / tổng GT. Micro precision = tổng match / tổng proposal.
- Proposal chưa ghép được ghi là cần rà soát; do annotation có thể chưa đầy đủ, không xem là false positive đã xác minh.
- Recall biển nhỏ dùng cạnh ngắn bbox: <16, 16–32, 32–64, ≥64 px. Nhóm sáng/tối dùng mean grayscale toàn ảnh: tối <80, bình thường 80–150, sáng ≥150.
- Ghi chú missed GT cũng đo mean grayscale và variance Laplacian trong chính bbox; ngưỡng <80 / <50 chỉ là proxy để ưu tiên rà soát, không phải chẩn đoán chắc chắn tối/mờ.
- Hỗ trợ theo kích thước baseline: <16=9, 16–32=33, 32–64=31, ≥64=20. Phân nhóm sáng: tối=0, bình thường=24, sáng=6; nếu nhóm rỗng thì recall để trống, không suy diễn.

## Missed Ground Truth

- GT không có candidate sau NMS: 54.
- Nhóm bằng chứng: `{"contour_fragmentation_or_ambiguous": 37, "low_hsv_mask_coverage_possible": 13, "morphology_or_contour_change": 3, "nms_suppression": 1}`.
- Nhỏ hơn 16 px: 6; ROI tối: 5; ROI có proxy mờ: 0; nhóm confidence thấp: 50.
- Phân tích chi tiết và ghi chú độ chắc chắn: `missed_ground_truth_analysis.md`; CSV: `missed_ground_truth.csv`.

## Experiment và lựa chọn

Mỗi experiment thay một nhóm tham số: HSV → morphology → geometry → NMS; các nhóm sau giữ nguyên thay đổi được chấp nhận ở nhóm trước. Mỗi biến thể có per-image CSV riêng trong `experiments/`; bảng tổng hợp là `experiment_results.csv`.

- Cấu hình được chọn: **hue_plus_2+morph_close_only+geometry_max_side_half_frame**.
- Luật chọn được định trước: macro recall không thấp hơn baseline, không quá 1,20× baseline proposal count, macro-F1 phải tăng; nếu không nhóm đó giữ cấu hình tích lũy trước đó. Nếu không có thay đổi thỏa điều kiện, baseline được giữ.
- Candidate counts và precision/recall trên 30 ảnh không đủ để xác nhận tổng quát hóa; cần đánh giá thêm trước khi full.
- Cấu hình đã chọn (cũng lưu trong `selected_generator_config.json`): `{"config": {"morphology_mode": "close_only", "kernel_size": 3, "morphology_iterations": 1, "min_side": 12, "min_contour_area": 18.0, "aspect_ratio_min": 0.5, "aspect_ratio_max": 2.0, "max_side_fraction": 0.5, "nms_iou_threshold": 0.45}, "thresholds": {"red": {"h_ranges": [[0, 20], [161, 179]], "s_min": 48, "v_min": 61, "sampled_pixels": 142690}, "blue": {"h_ranges": [[99, 134]], "s_min": 49, "v_min": 69, "sampled_pixels": 67743}, "yellow": {"h_ranges": [[8, 43]], "s_min": 47, "v_min": 53, "sampled_pixels": 75591}}}`.

### Kết quả từng experiment

| Giai đoạn | Thử nghiệm | Recall macro | Precision macro | Proposals/ảnh | giây/ảnh | GT mất sau NMS |
|---|---|---:|---:|---:|---:|---:|
| HSV | hue_plus_2 | 0.4722 | 0.0400 | 42.90 | 0.0146 | 0 |
| HSV | s_minus_10 | 0.4517 | 0.0391 | 53.07 | 0.0155 | 1 |
| HSV | v_minus_10 | 0.4227 | 0.0312 | 46.17 | 0.0144 | 1 |
| Morphology | morph_none | 0.4785 | 0.0394 | 43.90 | 0.0137 | 1 |
| Morphology | morph_open_only | 0.4685 | 0.0379 | 44.17 | 0.0128 | 1 |
| Morphology | morph_close_only | 0.4785 | 0.0399 | 42.70 | 0.0150 | 1 |
| Morphology | morph_kernel_5 | 0.4318 | 0.0407 | 36.73 | 0.0134 | 0 |
| Morphology | morph_iterations_2 | 0.4418 | 0.0375 | 40.77 | 0.0162 | 0 |
| Geometry | geometry_min_side_8 | 0.4785 | 0.0289 | 55.00 | 0.0152 | 1 |
| Geometry | geometry_area_8 | 0.4785 | 0.0395 | 44.77 | 0.0153 | 1 |
| Geometry | geometry_aspect_wide | 0.4785 | 0.0342 | 49.90 | 0.0154 | 1 |
| Geometry | geometry_max_side_half_frame | 0.4785 | 0.0402 | 42.37 | 0.0143 | 1 |
| NMS | nms_0.30 | 0.4452 | 0.0384 | 41.80 | 0.0150 | 2 |
| NMS | nms_0.60 | 0.4822 | 0.0396 | 43.07 | 0.0148 | 0 |

- NMS chỉ có thể gây miss khi GT khớp một candidate sau geometry nhưng không còn candidate khớp sau NMS; bảng trên ghi tổng trường hợp này. Thay đổi NMS chỉ nên giữ nếu có trade-off đo được.

## End-to-end với SVM Stage 4

- Baseline: candidate recall macro=0.4375, detection precision/recall/F1 macro=0.0371/0.2277/0.0566, proposal/ảnh=42.93, thời gian=0.1310s/ảnh.
- Cấu hình chọn: candidate recall macro=0.4785, detection precision/recall/F1 macro=0.0312/0.2127/0.0503, proposal/ảnh=42.37, thời gian=0.1296s/ảnh.
- Candidate khớp GT nhưng SVM sai/background: baseline=21 (background=4, sai lớp=17); cấu hình chọn=27 (background=8, sai lớp=19). Tăng candidate recall không đồng nghĩa tăng end-to-end recall.

## Kết luận

Chưa đề xuất chạy full ngay chỉ dựa trên pilot 30 ảnh. Chỉ chuyển cấu hình sang pipeline chính sau khi xem hình mask/candidate, rà các missed GT và xác nhận trade-off candidate recall, proposal count, thời gian, cùng end-to-end detection.
