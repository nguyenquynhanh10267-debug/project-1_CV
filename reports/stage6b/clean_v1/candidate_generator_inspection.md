# Stage 6B clean_v1 — Candidate Generator inspection

## Phạm vi

Đây là inspection code và metadata, không chạy Candidate Generator trên ảnh. Không inference, tuning, training, truy cập test, dùng 6 ảnh unknown, dùng Candidate SVM Stage 4 cũ, hoặc sửa/ghi đè artifact hiện tại. Các thống kê kích thước dưới đây chỉ đọc manifest annotation của `clean_v1`.

## Kiến trúc hiện tại

Implementation ở [`src/image_processing.py`](../../../src/image_processing.py):

1. Nhận một `numpy.ndarray` ảnh OpenCV theo thứ tự kênh **BGR**; từ chối ảnh rỗng.
2. Gaussian blur 3×3, sau đó đổi BGR → HSV.
3. Với từng màu trong threshold dictionary, hợp các `cv2.inRange` mask theo những dải Hue và ngưỡng tối thiểu Saturation/Value.
4. Morphology với kernel ellipse; mặc định open rồi close, mỗi phép một iteration.
5. Tìm contour ngoài (`RETR_EXTERNAL`, `CHAIN_APPROX_SIMPLE`) và lấy bounding rectangle.
6. Geometry filter theo cạnh nhỏ nhất, contour area, aspect ratio, và optional max side.
7. Chấm điểm contour từ solidity/circularity rồi NMS theo score giảm dần.

`find_candidates()` trả list box sau NMS. Mỗi box có `x`, `y`, `w`, `h` dạng pixel nguyên, `color`, `score`, `contour_area`, `solidity`; gốc tọa độ ở góc trên trái. Đây là candidate generator không class-aware, không phát ra nhãn lớp. NMS giữ thứ tự score giảm dần.

### Tham số mặc định đang được gọi

Các lời gọi `find_candidates(image, thresholds)` trong Stage 4 dùng mặc định:

| Tham số | Giá trị |
|---|---:|
| Blur trước HSV | Gaussian 3×3 |
| Morphology | `open_close` |
| Kernel | ellipse 3×3 |
| Morphology iterations | 1 |
| Minimum side | 12 px |
| Minimum contour area | 18 px², có scale theo diện tích ảnh nhưng giữ floor 18 |
| Aspect ratio | 0,5–2,0 |
| Maximum side | Không giới hạn |
| NMS IoU threshold | 0,45 |
| NMS suppression condition | IoU **lớn hơn** threshold; bằng threshold thì không suppression |
| Màu mặc định khi không truyền config | Red, blue, yellow; fallback values trong `run_image_processing.py` |

Contour score là `0.5 * solidity + 0.5 * min(circularity, 1.0)`. Candidate matching là bước riêng; IoU threshold 0,5 cho đánh giá không đồng nghĩa với NMS threshold 0,45.

## Tương thích với clean_v1 annotations

`clean_v1` detection manifest chứa bbox `xmin,ymin,xmax,ymax` dạng pixel và kích thước ảnh; candidate output dùng `x,y,w,h`. Chuyển đổi chính xác bằng `x=xmin`, `y=ymin`, `w=xmax-xmin`, `h=ymax-ymin`, như helper `xyxy_to_xywh` hiện dùng. Cả hai cùng hệ pixel ảnh gốc; IoU helper nhận xywh nên không cần scale theo crop 64×64.

Dataset mới có:

- Train: 1.839 ảnh, 4.848 GT bbox; validation: 355 ảnh, 805 GT bbox.
- Train/validation group IDs disjoint.
- Các annotation bbox đã được đối chiếu kích thước và bounds trong quá trình chuẩn bị clean dataset.
- Validation có GT bbox ở **43/52 lớp**. Chín lớp ID **20, 21, 27, 29, 33, 42, 44, 48, 51** không có GT bbox trong validation; vì thế recall của các lớp này phải là `N/A`, không phải 0.
- Hai bbox validation nhỏ bị loại khỏi classification crop nhưng vẫn có trong detection manifest: class 2 có 27 GT / 26 crops; class 10 có 99 GT / 97 crops. Candidate recall vẫn tính theo toàn bộ GT detection bbox, bao gồm các bbox này.

Metadata hiện có xác nhận validation sạch chỉ có 802 classification crops và thiếu crop ở cùng chín lớp không có validation GT. Đây không phải lý do để loại các bbox detection nhỏ; classification crop manifest và detection annotation manifest có mục đích khác nhau.

## Audit HSV thresholds cũ

File [`models/classical_cv/pilot/hsv_thresholds.yaml`](../../../models/classical_cv/pilot/hsv_thresholds.yaml) chứa:

- Red: Hue `[1,18]` và `[163,179]`, `S_min=48`, `V_min=61`.
- Blue: Hue `[101,132]`, `S_min=49`, `V_min=69`.
- Yellow: Hue `[10,41]`, `S_min=47`, `V_min=53`.
- Có thêm `adaptive_brightness` và ghi chú ước lượng percentile từ crop train.
- Metadata chỉ ghi `source_split=train`, `source_images=70`; không lưu danh sách 70 filename, sample-to-source mapping, hoặc hash input.

Audit provenance xác nhận pilot train cũ có 25/100 ảnh từ test gốc; candidate training samples cũ có 251/988 records từ ảnh test gốc. Tuy nhiên, không có bằng chứng đủ để khẳng định chính xác 70 ảnh dùng tạo thresholds là chính xác nhóm nào. Không thể xác nhận chúng đều thuộc original-train. Vì vậy các thresholds cũ **không đủ provenance để làm cấu hình chính thức cho clean_v1**; đây là thiếu bằng chứng provenance, không phải kết luận rằng mọi con số threshold chắc chắn lấy từ test.

Ngoài ra, generator chỉ nhận nested `thresholds` red/blue/yellow. `load_hsv_thresholds()` bóc phần `thresholds` khỏi YAML, còn `generate_candidate_proposals()` không đọc `adaptive_brightness`; các cấu hình brightness trong file cũ không được áp dụng bởi đường gọi đang kiểm tra.

## Code có thể tái sử dụng và phần cần xác định lại

### Có thể tái sử dụng

- HSV conversion/mask, morphology, contour extraction, geometry filtering, contour scoring và NMS implementation trong `src/image_processing.py`.
- API BGR input → candidate boxes theo pixel, cùng schema xywh.
- IoU helper và greedy score-ordered one-to-one matcher trong `run_stage4_batch.py` làm điểm tham chiếu evaluator.
- Cấu hình code đơn giản như ellipse kernel và NMS implementation có thể giữ nguyên trong lần đầu; cần version/freeze rõ ràng để kết quả tái lập.

### Cần xác định hoặc xác nhận trên clean_v1

- HSV bands, Saturation/Value floors và quyết định có/không adaptive brightness.
- `min_side`, `min_contour_area`, `aspect_ratio_min/max`, optional max side và NMS threshold nếu có đề xuất thay đổi. Hiện tại không có clean validation evidence để khẳng định các giá trị pilot tối ưu.
- Candidate threshold score chỉ phục vụ thứ tự greedy matching; nếu thay đổi score/NMS, cần version config vì recall có thể đổi.
- Pin config YAML/JSON cùng hash, mã generator version, OpenCV version, split manifest hash và seed trong lần đánh giá.

## Đề xuất xác định HSV thresholds mới

Không đưa ra số threshold mới trong inspection này: không đọc pixel clean train và không chạy thresholding/tuning theo yêu cầu phạm vi. Đề xuất quy trình sau khi được duyệt:

1. Chỉ đọc ảnh train trong clean_v1. Dùng GT bbox để lập tập mẫu vùng màu; lấy mẫu có kiểm soát ở viền/mặt biển thay vì gộp mọi pixel bbox (nền có thể chiếm đa số). Gắn màu mục tiêu red/blue/yellow theo một quy tắc được ghi nhận và rà soát mẫu đại diện.
2. Giữ mẫu theo từng ảnh/biển cân bằng để ảnh lớn hoặc biển nhiều pixel không chi phối percentile. Ghi rõ filename train, bbox, màu gán, số pixel và hash nguồn trong calibration manifest.
3. Tính phân bố Hue/Saturation/Value trên train-only; xử lý Hue đỏ theo hai dải vòng qua 0/179. Chọn percentile/biên nới cố định trước khi xem validation. Kiểm tra trên train các vùng màu nhầm lẫn như ánh sáng/đổ bóng, nhưng không dùng ảnh test hay `unknown`.
4. Nếu cần chọn giữa một số phương án, tách một calibration/selection subset theo `group_id` bên trong train; không dùng clean validation để vừa tuning threshold vừa báo cáo kết quả cuối. Lưu threshold YAML mới có danh sách nguồn/hash và protocol.
5. Đóng băng thresholds/config trước lần evaluation clean validation. Mọi thay đổi sau khi xem validation được coi là tuning; khi đó cần một holdout sạch khác hoặc báo cáo validation là tập phát triển, không phải đánh giá cuối độc lập.

## Protocol đánh giá Candidate Generator

1. Chạy generator đã freeze chỉ trên 355 validation images của clean_v1; GT lấy từ `metadata/detection_manifest.csv`. Xác nhận không có đường dẫn ngoài `clean_v1/detection/images/val/`.
2. Dùng IoU `>= 0.5` và greedy one-to-one matching như Stage 4: xử lý candidate theo generator score giảm dần; mỗi candidate gán GT chưa dùng có IoU cao nhất nếu đạt ngưỡng. Không xét class trong candidate matching.
3. Candidate recall mỗi ảnh = số GT được gán / số GT; micro recall = tổng GT matched / tổng GT; macro recall = trung bình recall từng ảnh. Ảnh không có GT, nếu có, được bỏ khỏi macro recall và báo riêng. Báo thêm GT count, proposal count, proposals/image và unmatched GT; không gọi mọi unmatched candidate là false positive đã xác minh.
4. Báo cáo recall theo class ID: `matched GT / total GT` trong class. Class không có validation GT (9 lớp nêu trên) ghi `N/A`. Có thể thêm macro recall trên các lớp có GT, nhưng luôn ghi số lớp được tính và không diễn giải nó là đủ coverage 52 lớp.
5. Báo cáo recall theo kích thước GT dùng cạnh ngắn `min(bbox_w,bbox_h)` để nhóm cố định trước khi chạy: `<16 px`, `16–31 px`, `>=32 px`. Trên metadata validation hiện có, lần lượt có **52**, **244**, **509** GT bbox. Mẫu của nhóm nhỏ tương đối ít, nên luôn ghi số lượng cùng recall; không kết luận chắc chắn từ tỷ lệ đơn lẻ.
6. Lưu per-image candidate counts/GT matches, per-class và per-size tables, config + hashes, summary macro/micro. Dùng bootstrap theo ảnh/group nếu cần khoảng bất định; không bootstrap từng bbox độc lập vì bbox cùng ảnh không độc lập.

Candidate recall theo lớp và kích thước khả thi vì generator độc lập với classifier và evaluator đối chiếu bbox hình học. Không thể báo cáo validation recall cho lớp không có GT, và nhóm nhỏ `<16 px` chỉ có 52 GT.

## Kế hoạch bước tiếp theo — cần xác nhận trước khi thực thi

1. Phê duyệt quy tắc lấy mẫu/gán màu trên clean train và cách xử lý adaptive brightness.
2. Tạo calibration manifest train-only và xác định/freeze HSV threshold phiên bản mới; chưa đọc validation để chọn threshold nếu muốn giữ validation làm đánh giá cuối.
3. Đóng băng toàn bộ tham số geometry/NMS, giữ nguyên code trừ khi có lý do và phê duyệt rõ.
4. Chạy một lần Candidate Generator trên clean validation và xuất per-image, per-class, per-size metrics theo protocol trên.
5. Rà soát candidate recall, nhất là `<16 px` và các lớp ít GT; sau khi chấp nhận kết quả mới xem xét thiết kế/huấn luyện background gate mới.

Chưa thực hiện các bước trên trong inspection này. Không dùng Candidate SVM Stage 4 cũ làm background gate.

## Nguồn tham chiếu

- `src/image_processing.py`
- `scripts/classical_cv/run_image_processing.py`
- `scripts/classical_cv/run_stage4_batch.py`
- `data/processed/clean_v1/metadata/dataset_metadata.json`
- `data/processed/clean_v1/metadata/detection_manifest.csv`
- `data/processed/clean_v1/metadata/class_mapping.csv`
- `models/classical_cv/pilot/hsv_thresholds.yaml`
- `models/classical_cv/flatten_v2/pilot/candidate_config.json`
- `data/interim/classical_cv/flatten_v2/pilot/candidate_training_samples.csv`
- `reports/stage6b/validation_provenance_audit.md`
- `reports/stage6b/clean_reset_plan.md`
