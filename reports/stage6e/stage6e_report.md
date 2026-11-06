# Stage 6E — Traditional ML End-to-End Detection

## Phạm vi và tính toàn vẹn

- Inference/evaluation chỉ chạy trên 355 ảnh clean validation; không truy cập test hoặc unknown.
- Không huấn luyện, HPO, thay đổi model, HSV threshold, geometry, gate threshold hay kiến trúc.
- Balanced SVM decision score được dùng để xếp hạng detection; đây không phải xác suất.
- Matching dùng greedy one-to-one, IoU ≥ 0,5. Config A/B class-agnostic; Config C yêu cầu class trùng GT.
- Score để xếp thứ tự: A dùng Candidate Generator `score`, B dùng Gate decision score, C dùng OVR SVM decision score của class được dự đoán; tie-break theo candidate index.
- Không áp dụng NMS lần hai sau classifier; Candidate Generator đã chạy NMS theo cấu hình frozen.
- Ảnh đối chiếu: GT màu xanh lá; prediction box màu đỏ; nhãn trạng thái phân biệt đúng, sai lớp và không khớp.
- Macro A/B là mean theo ảnh; macro C là mean theo 43 lớp có GT. Chín lớp không có validation GT được ghi N/A.
- Confusion matrix là 53×53 (52 lớp + Background), ghép theo hình học class-agnostic để thể hiện nhầm lớp và miss.

## Kết quả tổng thể

| Giai đoạn | Count |
|---|---:|
| Ảnh clean validation | 355 |
| GT boxes | 805 |
| Candidate Generator proposals | 17667 |
| Candidate được Gate giữ | 1164 |
| Candidate bị Gate loại | 16503 (93.4%) |
| Prediction của Balanced SVM | 1164 |
| Candidate recall trước Gate (greedy TP / GT) | 0.3963 |
| Candidate recall sau Gate (greedy TP / GT) | 0.2981 |
| GT coverage trước Gate (ít nhất một proposal IoU≥0,5) | 319/805 |
| GT coverage sau Gate | 240/805 |
| GT mất do Gate trong nhóm đã có proposal | 79 |
| End-to-end detection TP / FP / FN | 102 / 1062 / 703 |
| End-to-end micro Precision / Recall / F1 | 0.0876 / 0.1267 / 0.1036 |
| End-to-end macro Precision / Recall / F1 (43 lớp có GT) | 0.1011 / 0.1199 / 0.0945 |
| Candidate proposals / ảnh (trước → sau Gate) | 49.77 → 3.28 |
| Balanced SVM predictions / ảnh | 3.28 |
| Tổng inference trung bình / ảnh | 0.098450 s |

### So sánh ba cấu hình

| Cấu hình | Proposals/predictions | Micro P | Micro R | Micro F1 | Macro P | Macro R | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A — Candidate Generator | 17667 | 0.0181 | 0.3963 | 0.0345 | 0.0205 | 0.4466 | 0.0376 |
| B — Candidate Generator + Background Gate | 1164 | 0.2062 | 0.2981 | 0.2438 | 0.2298 | 0.3407 | 0.2484 |
| C — Candidate Generator + Background Gate + Balanced SVM | 1164 | 0.0876 | 0.1267 | 0.1036 | 0.1011 | 0.1199 | 0.0945 |

Macro A/B được tính theo ảnh cho matching class-agnostic; macro C được tính theo lớp có GT. Không so sánh trực tiếp các macro khác định nghĩa.

## Thời gian mỗi ảnh

| Công đoạn | Giây/ảnh trung bình |
|---|---:|
| Đọc ảnh | 0.005620 |
| Candidate Generator | 0.019040 |
| Preprocessing candidate crops | 0.001786 |
| Background Gate | 0.000247 |
| Balanced SVM | 0.071500 |
| Tổng pipeline | 0.098450 |

## Chẩn đoán lỗi

- Candidate Generator không tạo proposal phù hợp cho 486 GT.
- Gate loại proposal duy nhất cho 79 GT đã được Candidate Generator bao phủ.
- End-to-end chưa detect đúng class cho 703 GT (bao gồm GT bị miss ở generator, gate hoặc sai class).
- Phân loại các error case được ghi trong `full_validation/error_cases.csv`: candidate_generator_miss: 486; gate_removed_all_matching_candidates: 79; no_correct_class_prediction: 138; unmatched_prediction_unverified: 924; wrong_class_prediction: 138.
- False positive tính theo matching với annotation; proposal chưa match không được xem là false positive đã xác minh vì annotation có thể chưa đầy đủ.
- Các class không có validation GT: 20, 21, 27, 29, 33, 42, 44, 48, 51; không diễn giải metric của các class này.

## Kết luận

1. **Pipeline ổn định:** smoke test 5 ảnh, pilot 30 ảnh và full validation 355 ảnh chạy hết; model/config/hash/class mapping/preprocessing được kiểm tra trước inference.
2. Candidate Generator đề xuất 17667 vùng; greedy candidate recall micro là 39.6%.
3. Background Gate giảm số proposal 93.4%; mất 79 GT vốn có proposal. Các GT không có proposal từ generator không thể được khôi phục.
4. Balanced SVM tạo 1164 class predictions; end-to-end có 102 detection đúng trên 805 GT.
5. End-to-end micro F1=0.1036; kết quả chỉ áp dụng cho clean validation, không chứng minh tổng quát hóa trên dữ liệu độc lập.
6. **Demo:** phù hợp để demo kỹ thuật có kiểm soát trên ảnh validation hoặc ảnh minh họa đã được phép, nhưng cần nêu rõ các giới hạn recall/false positives; chưa nên trình bày như hệ thống detection hoàn thiện.
7. Trước Stage 7 YOLO, giữ nguyên các artifact Traditional ML làm baseline; không tuning theo validation nếu chưa thiết kế phase riêng. Với YOLO, dùng split/provenance clean tương ứng và đánh giá độc lập, đồng thời ghi rõ 9 lớp validation thiếu GT.

### Phân biệt chất lượng từng thành phần

- Candidate Generator: recall micro 0.3963; đây là trần coverage trước Gate/Classifer.
- Background Gate: 1164/17667 proposal còn lại; coverage GT giảm từ 319 xuống 240.
- Balanced SVM crop classifier: chỉ chạy trên 1164 proposal gate-pass; end-to-end TP 102 không đồng nghĩa với crop classification accuracy.
- Detection end-to-end: precision 0.0876, recall 0.1267, F1 0.1036, IoU≥0,5 và class-match.

## Reproducibility

- Seed pilot: 42; 30 ảnh trong `pilot_30/pilot_30_image_list.csv`.
- Candidate Generator source SHA-256: `ed72bdeab9c7cc53e30dafd406b04c30731eb85e460bfffd3fb37539e25cde88`.
- HSV thresholds SHA-256: `8ddd75c3952d9daae6a4b624c602ca3de9711c14e6652c748ddb2aee2e14ac30`.
- Background Gate SHA-256: `5431ce5d0091def4b159e55061f9b7623458905e4ed7fd9ebd9fec183ae6c7e8`.
- Balanced SVM SHA-256: `daaf515596f291471ef5922cfbeb3d4c9a60ae38db925bed3d272e73eb3e3c82`.
- Chỉ dùng Candidate Generator HSV clean_v1 đã freeze; morphology/geometry/NMS và decision threshold không đổi.

## Artifacts

- `smoke_test/`: smoke test, model reload/prediction consistency.
- `pilot_30/`: danh sách ảnh, prediction CSV, metrics, visualizations và contact sheet.
- `full_validation/`: prediction/GT comparison cho toàn bộ validation, confusion matrix, class/image metrics, error cases, runtime và contact sheet.

Không chạy training, HPO, inference trên test/unknown hoặc Stage 7 trong phase này.
