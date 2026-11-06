# Stage 6 — Visual Error Analysis (pilot validation)

## Phạm vi và dữ liệu

- Chỉ đọc artifact inference Stage 6 đã xác nhận cho đúng 30 ảnh validation; không chạy inference mới.
- Không truy cập test, không chạy full, không thay model, preprocessing, annotations hoặc evaluator.
- Pilot có 93 annotation GT trên 30 ảnh. Baseline và experimental đều được kiểm tra nhất quán trước phân tích.
- Artifact nguồn: `inference_20261105_195351/`; consistency flag: `True`.
- NMS matcher và detection matcher giữ quy tắc Stage 4/5: score giảm dần, greedy one-to-one, IoU ≥ 0,5; detection yêu cầu đúng class.
- Decision score của SVM là decision function, không phải xác suất.

## So sánh định lượng

| Metric | Baseline | Stage 5 experimental |
|---|---:|---:|
| Candidate macro recall | 0.4375 | 0.4785 |
| Candidate macro precision | 0.0337 | 0.0402 |
| Candidate macro F1 | 0.0586 | 0.0693 |
| Candidate micro recall | 0.4194 | 0.4624 |
| Candidate micro precision | 0.0303 | 0.0338 |
| Proposals/ảnh | 42.9333 | 42.3667 |
| Detection macro precision | 0.0371 | 0.0312 |
| Detection macro recall | 0.2277 | 0.2127 |
| Detection macro F1 | 0.0566 | 0.0503 |
| Detection micro precision | 0.0332 | 0.0335 |
| Detection micro recall | 0.1935 | 0.1720 |
| Detection micro F1 | 0.0567 | 0.0560 |
| Generator giây/ảnh | 0.0155 | 0.0161 |
| SVM batch giây/ảnh | 0.1151 | 0.1150 |
| Generator + SVM giây/ảnh | 0.1306 | 0.1311 |

Runtime chỉ gồm generation và batch SVM; không gồm I/O ảnh, crop, vẽ hình và audit. Candidate precision là proxy theo matching trên annotation; unmatched không được khẳng định là false positive.

## Missed Ground Truth và giai đoạn lỗi

- Baseline miss: **54 GT**; Stage 5 experimental phục hồi **7/54** theo one-to-one matching.
- Phân loại bằng chứng (các nhóm có thứ tự ưu tiên; không suy luận từ overlay đơn lẻ):

| suspected_failure_stage | Số GT | Mức bằng chứng |
|---|---:|---|
| contour_fragmentation | 14 | supported_hypothesis |
| hsv | 23 | supported_hypothesis |
| insufficient_evidence | 13 | unknown |
| morphology | 3 | supported_hypothesis |
| nms | 1 | direct trace |

NMS được xác định khi GT khớp với accepted geometry candidates trước NMS bằng matcher tham chiếu nhưng không còn match sau NMS. Geometry được xác định khi bbox contour sau morphology đạt IoU ≥ 0,5 nhưng trace ghi reject_reason. Morphology là giả thuyết khi raw-mask component khớp nhưng contour sau morphology không khớp. HSV coverage dưới 15% là ngưỡng rà soát định tính, không chứng minh ngưỡng HSV là nguyên nhân duy nhất. `insufficient_evidence` nghĩa là trace không cô lập được một bước.

CSV có nearest IoU và coverage theo mask. Ảnh missed GT gồm ROI phóng to để quan sát (không dùng để đánh giá model), mask raw/morph hai cấu hình, cùng candidate gần nhất. 

## Biển nhỏ

- GT có cạnh ngắn <16 px: **9**.

| Nhóm cạnh ngắn | Số GT | Baseline candidate recall | Stage 5 candidate recall | Baseline detection recall | Stage 5 detection recall |
|---|---:|---:|---:|---:|---:|
| <16 | 9 | 0.333 | 0.222 | 0.222 | 0.111 |
| 16-32 | 33 | 0.303 | 0.394 | 0.091 | 0.061 |
| 32-64 | 31 | 0.419 | 0.452 | 0.194 | 0.194 |
| >=64 | 20 | 0.650 | 0.700 | 0.350 | 0.350 |

Các hình theo từng GT nhỏ cho thấy kích thước crop gốc/phóng đại, candidate gần nhất và trạng thái detection. Nhận xét che khuất, phối cảnh hoặc nền lẫn chỉ ghi nhận quan sát cụ thể; không ngoại suy định lượng.

## SVM và foreground chưa ghép annotation

- Baseline: 0.437 macro candidate recall; có 17 GT-matched candidate sai lớp và 4 GT-matched candidate dự đoán background.
- Experimental: 0.478 macro candidate recall; có 19 sai lớp và 8 background.
- Correct-class detections: baseline 18, experimental 16.
- Foreground candidate chưa khớp annotation cùng lớp: baseline 507, experimental 443. Đây là nhóm cần rà soát, không phải false positives đã xác minh.
- Các nhóm trong bảng audit này loại trừ nhau: matched-wrong-class được tách riêng. Vì vậy unmatched foreground riêng cộng 17/19 wrong-class tương ứng với Stage 4/5 review count 524/462; các con số không phải false-positive labels.
- Các crop SVM sai/background được lưu song song với preprocessing RGB 32×32. Các contact sheet unmatched hiển thị crop nhỏ để rà soát.

## Kết luận theo mức độ bằng chứng

- **observed:** candidate recall tăng trên pilot từ 0.437 lên 0.478, nhưng detection macro recall là 0.228 so với 0.213; detector experimental có 7 lần phục hồi GT baseline bị miss.
- **observed:** các lỗi phân loại đã xác minh gồm sai lớp và dự đoán background ở candidate geometry-matched; danh sách cụ thể có score và IoU trong `svm_error_analysis.csv`.
- **supported_hypothesis:** với những GT được gắn `hsv`, `morphology` hoặc `contour_fragmentation`, trace hỗ trợ giả thuyết tương ứng nhưng không đủ chứng minh nguyên nhân duy nhất.
- **unknown:** tính tổng quát ngoài 30 ảnh validation, ảnh hưởng với các điều kiện/cỡ biển ít xuất hiện, và tính đầy đủ của annotation đối với foreground unmatched.
- **unknown:** các nguyên nhân vật lý như che khuất, biến dạng góc nhìn hoặc màu nền tương tự không được suy ra tự động; cần review ảnh gốc.

Kết quả này chỉ là audit mô tả trên pilot, không đề xuất tuning hay khẳng định experimental phù hợp để thay baseline. Chưa có cơ sở chạy full hoặc chuyển cấu hình chính chỉ từ 30 ảnh.

## Artifact

- Overview: 30 ảnh (30 ảnh validation).
- Missed GT: 54 ảnh; bảng: `missed_gt_visual_audit.csv`.
- Small signs: 9 ảnh; nhóm `<16 px`.
- Hình ảnh lưu tại `visualizations/`.
- SVM cases: `svm_error_analysis.csv`; crop pairs dưới `visualizations/svm_errors/`.
- Unmatched foreground contact sheets: 30 trang; mọi candidate có trong CSV, không kết luận false positive.
- Metrics: `detection_comparison.csv`; kích thước: `size_group_comparison.csv`.

### Giới hạn trace

- Artifact contour có 7086 contour baseline và 15302 experimental; 5743 contour baseline bị geometry reject và 55 candidate geometry baseline bị NMS bỏ.
- Raw HSV components được tái trích xuất offline từ mask PNG đã lưu; không chạy lại generator, không dùng chúng làm prediction.
- Kết quả chỉ phản ánh metric/evaluator đã lưu. Không đánh giá mức độ đầy đủ annotation bằng cách coi unmatched là âm tính.
