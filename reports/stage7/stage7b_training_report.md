# Stage 7B — YOLO11n baseline training

## Status: COMPLETED (EARLY STOP AT EPOCH 47/50) — ARTIFACTS VERIFIED LOCALLY

The YOLO11n baseline training completed on Google Colab (Tesla T4 GPU) and stopped early at epoch 47 of 50 (`patience=10`), with best validation performance achieved at **epoch 37**. The trained checkpoint (`best.pt`), training metrics (`results.csv`), and resolved configuration (`args.yaml`) have been downloaded and organized under `models/yolo/clean_v1/yolo11n/`.

No test or unknown images were accessed.

## Verified Artifacts

- **Weights (`best.pt`):** `models/yolo/clean_v1/yolo11n/weights/best.pt`
  - Size: `5,508,314` bytes (`5.25 MiB`)
  - SHA-256: `3e6cf06a960d9e90f2106d8dc2a55cd66f7c0d2f9a5bd9cad33fe08b66e7b594`
- **Training log (`results.csv`):** `models/yolo/clean_v1/yolo11n/results.csv` (47 epochs recorded)
- **Resolved config (`args.yaml`):** `models/yolo/clean_v1/yolo11n/args.yaml`

## Dataset Package

- **Audit:** PASS.
- **Source:** verified `clean_v1` train/validation images and `clean_v2_yolo` labels only.
- **Train:** 1,839 images, 4,848 bounding boxes.
- **Validation:** 355 images, 805 bounding boxes.
- **Classes:** 52, IDs 0–51.
- **Archive:** `data/processed/yolo_clean_dataset.zip`
- **Size:** 538,437,829 bytes.
- **SHA-256:** `6900cbca92411736c96bcf33639ca671f94d159cfc92587127811019645dbc19`
- **Package audit details:** `reports/stage7/stage7b_dataset_package_report.md`

## Training Configuration (`args.yaml`)

- **Model:** `yolo11n.pt` (pretrained)
- **Image size (`imgsz`):** `640`
- **Epochs:** `50` max (`patience=10`, early stopped at `47`, inner epoch loop `1,641.3 s` ≈ `27.4 min`, tổng thời gian thực tế phiên chạy trên Colab GPU **~40 phút**)
- **Batch size:** AutoBatch (`batch=-1`)
- **Optimizer / Seed:** `auto` / `42` (`deterministic=true`, `amp=true`, `device="0"`)

## Validation Metrics (`results.csv`)

| Checkpoint | Epoch | Precision (B) | Recall (B) | mAP@0.5 (B) | mAP@0.5:0.95 (B) | Val Box Loss | Val Cls Loss | Val DFL Loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Best mAP@0.5 / mAP@0.5:0.95** | 37 | 0.80364 | 0.72914 | **0.79832** | **0.59174** | 0.85084 | 1.02666 | 0.89710 |
| **Final epoch** | 47 | **0.84214** | 0.71665 | 0.79068 | 0.58225 | 0.84917 | 1.11596 | 0.89807 |

> Note: 9 classes (`20, 21, 27, 29, 33, 42, 44, 48, 51`) have 0 validation GT boxes in `clean_v1`. Test/unknown splits remain untouched.
