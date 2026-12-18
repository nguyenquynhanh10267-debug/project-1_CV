"""CLI runner for Vietnamese traffic sign recognition on images and videos."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from video.pipeline import MODEL_REGISTRY, TrafficSignPipeline  # noqa: E402


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO11n / RT-DETR-L traffic sign recognition on image or video.")
    parser.add_argument("--source", required=True, help="Path to input image or video file.")
    parser.add_argument("--output", required=True, help="Path to save annotated output image or MP4 video.")
    default_model = "yolo11n_v2" if Path(MODEL_REGISTRY["yolo11n_v2"]["weights"]).is_file() else "yolo11n"
    parser.add_argument("--model", choices=list(MODEL_REGISTRY), default=default_model)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--no-track", action="store_true", help="Disable ByteTrack object tracking on video.")
    parser.add_argument("--stride", type=int, default=1, help="Process every N-th frame on video.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on processed frames.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    src = Path(args.source)
    dst = Path(args.output)
    if not src.is_file():
        raise FileNotFoundError(f"Không tìm thấy file đầu vào: {src}")

    pipeline = TrafficSignPipeline(model_key=args.model)
    dst.parent.mkdir(parents=True, exist_ok=True)

    if src.suffix.lower() in IMAGE_EXTS:
        bgr = cv2.imread(str(src))
        if bgr is None:
            raise RuntimeError(f"Không đọc được ảnh: {src}")
        annotated, detections, elapsed_ms = pipeline.predict_image(
            bgr, conf=args.conf, iou=args.iou, imgsz=args.imgsz
        )
        cv2.imwrite(str(dst), annotated)
        print(f"Ảnh đã lưu: {dst} | {len(detections)} biển báo | {elapsed_ms:.1f} ms")
        for det in detections:
            print(f" - [{det['class_id']}] {det['name_vi']} ({det['confidence']:.2f})")
        return 0

    result = pipeline.process_video(
        src,
        dst,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        use_tracking=not args.no_track,
        frame_stride=args.stride,
        max_frames=args.max_frames,
    )
    csv_path = dst.with_suffix(".csv")
    if not result.detections_df.empty:
        result.detections_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    print(
        f"Video đã lưu: {result.output_video_path} | "
        f"Frames: {result.total_frames} | "
        f"Speed: {result.processing_fps:.2f} FPS ({result.processing_seconds:.1f}s) | "
        f"Detections: {result.total_detections} | Unique tracks: {result.unique_tracks}"
    )
    if not result.class_summary_df.empty:
        print(result.class_summary_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
