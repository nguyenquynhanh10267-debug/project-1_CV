# Clean v1 — HSV calibration

- Chỉ dùng train pixels/GT để tính ngưỡng. Validation manifest được đọc trước freeze để kiểm tra split/count; không đọc validation pixels hoặc metrics trước khi threshold/config được hash.
- Calibration set: **1839 ảnh / 4848 GT bbox / 52 lớp**.
- Mỗi GT bbox được làm blur 3×3 theo generator trước khi chuyển BGR→HSV. Pixel lấy trong chính ROI bbox; prior H/S rộng, không dùng Candidate SVM hoặc ảnh test.
- Mỗi bbox/color tối đa 512 pixel, chọn đều theo chỉ số tuyến tính để bbox lớn không chi phối. Manifest ghi pixel count trước/sau cap.
- Hue priors calibration (HSV OpenCV H∈[0,179]): red [0,12]∪[168,179], yellow [13,42], blue [90,135]; S≥40. Đây là vùng lấy mẫu ban đầu, không phải threshold cuối.
- Threshold H là percentile 1–99 của pixel train phù hợp (circular unwrapping cho red); S/V là percentile 10 của pixel cùng prior. Không có grid search hoặc xem validation trong lúc chọn.

## Thresholds đã đóng băng

| Nhóm màu | H ranges | S_min | V_min | Bbox có pixel mẫu | Pixel đã lấy mẫu |
|---|---|---:|---:|---:|---:|
| red | `[[0, 12], [168, 179]]` | 48 | 75 | 3508 | 1057473 |
| yellow | `[[13, 42]]` | 46 | 53 | 2289 | 484344 |
| blue | `[[95, 134]]` | 47 | 80 | 2719 | 839364 |

## Coverage và giới hạn

- Lớp không có pixel khớp bất kỳ prior màu nào: không có.
- Không có pixel trong một prior màu không đồng nghĩa lớp đó không mang màu trên toàn biển; đây chỉ là coverage theo prior Hue/Saturation và ROI bbox.
- Pixel trong bbox có thể chứa nền/viền ngoài biển và sampling dùng HSV priors rộng; threshold là calibration weakly supervised, không phải segmentation GT cấp pixel.
- Quy tắc percentile là quyết định calibration được ghi trước khi mở validation; metrics validation dùng đúng YAML đã hash, không sửa threshold theo kết quả.
- Ngưỡng file cũ không được đọc hoặc dùng.

## Artifacts

- `calibration_manifest.csv`: 3 dòng mỗi bbox (một dòng/color), class/source/group, bbox, số pixel và quy tắc sampling.
- `hsv_distribution.csv`: số bbox/pixel và percentile H/S/V cho mỗi color group.
- `hsv_thresholds.yaml`: ngưỡng cuối cùng cùng provenance calibration.
- `candidate_generator_config.json`: geometry/evaluation config và SHA-256 để chứng minh freeze trước validation.
- Test/pixel access: false; validation metadata được dùng riêng cho kiểm tra split/count trước freeze.
