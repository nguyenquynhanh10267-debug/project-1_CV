"""YOLO11n (and optional RT-DETR-L) image & video recognition pipeline with ByteTrack."""

from __future__ import annotations

import math
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import RTDETR, YOLO

from .annotator import draw_detections, load_class_names


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "yolo11n_v2": {
        "label": "YOLO11n v2 — clean_v2_aug (Khuyên dùng — Nhanh & Chính xác hơn)",
        "arch": "yolo",
        "cls": YOLO,
        "weights": PROJECT_ROOT / "models" / "yolo" / "clean_v2_aug" / "yolo11n" / "weights" / "best.pt",
    },
    "rtdetr_l_v2": {
        "label": "RT-DETR-L v2 — clean_v2_aug (mAP cao nhất 87.5% — Nặng trên CPU)",
        "arch": "rtdetr",
        "cls": RTDETR,
        "weights": PROJECT_ROOT / "models" / "rtdetr" / "clean_v2_aug" / "rtdetr_l" / "weights" / "best.pt",
    },
    "yolo11n": {
        "label": "YOLO11n v1 — clean_v1 (Bản gốc đối chứng)",
        "arch": "yolo",
        "cls": YOLO,
        "weights": PROJECT_ROOT / "models" / "yolo" / "clean_v1" / "yolo11n" / "weights" / "best.pt",
    },
    "rtdetr_l": {
        "label": "RT-DETR-L v1 — clean_v1 (Bản gốc đối chứng)",
        "arch": "rtdetr",
        "cls": RTDETR,
        "weights": PROJECT_ROOT / "models" / "rtdetr" / "clean_v1" / "rtdetr_l" / "weights" / "best.pt",
    },
}


@dataclass
class VideoProcessResult:
    output_video_path: Path
    total_frames: int
    processed_frames: int
    source_fps: float
    processing_seconds: float
    processing_fps: float
    total_detections: int
    unique_tracks: int | None
    detections_df: pd.DataFrame
    class_summary_df: pd.DataFrame


def _transcode_to_h264(raw_mp4: Path, final_mp4: Path) -> bool:
    """Re-encode OpenCV mp4v output to browser-compatible H.264 (yuv420p) if ffmpeg is available."""
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return False

    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(raw_mp4),
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-movflags",
        "+faststart",
        str(final_mp4),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return proc.returncode == 0 and final_mp4.is_file() and final_mp4.stat().st_size > 0


class TrafficSignPipeline:
    """Unified detector + ByteTrack video pipeline for Vietnamese traffic signs."""

    def __init__(
        self,
        model_key: str = "yolo11n_v2",
        device: str | None = None,
    ) -> None:
        if model_key not in MODEL_REGISTRY:
            raise ValueError(f"Model không hợp lệ: {model_key}. Chọn trong {list(MODEL_REGISTRY)}.")
        spec = MODEL_REGISTRY[model_key]
        weights_path = Path(spec["weights"])
        if not weights_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy trọng số {model_key}: {weights_path}")

        self.model_key = model_key
        self.weights_path = weights_path
        self.device = device or ("0" if torch.cuda.is_available() else "cpu")
        self.model = spec["cls"](str(weights_path))
        self.class_names = load_class_names()

    @staticmethod
    def _apply_agnostic_nms(
        detections: list[dict[str, Any]],
        iou_threshold: float,
    ) -> list[dict[str, Any]]:
        """Keep only the highest-confidence box when multiple classes overlap at the same sign."""
        if len(detections) <= 1:
            return detections
        ordered = sorted(detections, key=lambda d: d["confidence"], reverse=True)
        kept: list[dict[str, Any]] = []
        for cand in ordered:
            ax1, ay1, ax2, ay2 = cand["x1"], cand["y1"], cand["x2"], cand["y2"]
            area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
            duplicate = False
            for sel in kept:
                bx1, by1, bx2, by2 = sel["x1"], sel["y1"], sel["x2"], sel["y2"]
                iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
                ih = max(0.0, min(ay2, by2) - max(ay1, by1))
                inter = iw * ih
                area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
                union = area_a + area_b - inter
                if union > 0 and (inter / union) >= iou_threshold:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(cand)
        return kept

    def _extract_detections(
        self,
        result: Any,
        *,
        iou_threshold: float = 0.45,
        agnostic_nms: bool = True,
    ) -> list[dict[str, Any]]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy_arr = boxes.xyxy.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)
        conf_arr = boxes.conf.cpu().numpy()
        track_ids = (
            boxes.id.cpu().numpy().astype(int).tolist()
            if getattr(boxes, "id", None) is not None
            else [None] * len(xyxy_arr)
        )

        detections: list[dict[str, Any]] = []
        for box, cid, sc, tid in zip(xyxy_arr, cls_arr, conf_arr, track_ids):
            meta = self.class_names.get(int(cid), {"name_vi": f"Class {cid}", "name_en": f"Class {cid}"})
            detections.append({
                "track_id": int(tid) if tid is not None else None,
                "class_id": int(cid),
                "name_vi": meta["name_vi"],
                "name_en": meta["name_en"],
                "confidence": float(sc),
                "x1": float(box[0]),
                "y1": float(box[1]),
                "x2": float(box[2]),
                "y2": float(box[3]),
            })
        if agnostic_nms:
            detections = self._apply_agnostic_nms(detections, iou_threshold)
        return detections

    @staticmethod
    def _resolve_imgsz(model_key: str, bgr_frame: np.ndarray, imgsz: int | None) -> int:
        """Resolve inference size; 'None' adapts to frame resolution (multiple of 32, capped at 1280)."""
        if MODEL_REGISTRY.get(model_key, {}).get("arch") == "rtdetr":
            return 640
        if imgsz is not None:
            return int(imgsz)
        max_dim = max(bgr_frame.shape[:2])
        aligned = int(round(max_dim / 32.0)) * 32
        return max(320, min(1280, aligned))

    def predict_image(
        self,
        bgr_image: np.ndarray,
        *,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int | None = 640,
        agnostic_nms: bool = True,
    ) -> tuple[np.ndarray, list[dict[str, Any]], float]:
        """Detect traffic signs in a single BGR image and return (annotated_bgr, detections, ms)."""
        target_imgsz = self._resolve_imgsz(self.model_key, bgr_image, imgsz)
        t0 = time.perf_counter()
        results = self.model.predict(
            bgr_image,
            imgsz=target_imgsz,
            conf=conf,
            iou=iou,
            verbose=False,
            device=self.device,
        )
        detections = self._extract_detections(results[0], iou_threshold=iou, agnostic_nms=agnostic_nms)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        hud = f"{self.model_key.upper()} | {len(detections)} biển báo | {elapsed_ms:.1f} ms"
        annotated = draw_detections(bgr_image, detections, hud_text=hud)
        return annotated, detections, elapsed_ms

    @staticmethod
    def _filter_transient_detections(
        sampled_dets: dict[int, list[dict[str, Any]]],
        *,
        min_confirm_frames: int,
        frame_stride: int,
    ) -> dict[int, list[dict[str, Any]]]:
        """Remove transient false-positive bouts (e.g. blurry street-name signs flashing for 1-4 frames)."""
        if min_confirm_frames <= 1 or not sampled_dets:
            return sampled_dets

        gap_limit = max(6, 3 * frame_stride)
        frames_by_cls: dict[int, list[int]] = defaultdict(list)
        for f_idx in sorted(sampled_dets):
            seen_cls = {int(d["class_id"]) for d in sampled_dets[f_idx]}
            for cid in seen_cls:
                frames_by_cls[cid].append(f_idx)

        valid_cls_frames: set[tuple[int, int]] = set()
        for cid, f_list in frames_by_cls.items():
            bout: list[int] = []
            for f_idx in f_list:
                if bout and (f_idx - bout[-1]) > gap_limit:
                    if len(bout) * frame_stride >= min_confirm_frames:
                        for bf in bout:
                            valid_cls_frames.add((cid, bf))
                    bout = [f_idx]
                else:
                    bout.append(f_idx)
            if bout and len(bout) * frame_stride >= min_confirm_frames:
                for bf in bout:
                    valid_cls_frames.add((cid, bf))

        return {
            f_idx: [d for d in dets if (int(d["class_id"]), f_idx) in valid_cls_frames]
            for f_idx, dets in sampled_dets.items()
        }

    def process_video(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int | None = 640,
        agnostic_nms: bool = True,
        use_tracking: bool = True,
        frame_stride: int = 1,
        min_confirm_frames: int = 5,
        max_frames: int | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> VideoProcessResult:
        """Process a traffic video frame-by-frame with optional ByteTrack tracking."""
        src = Path(input_path)
        dst = Path(output_path)
        if not src.is_file():
            raise FileNotFoundError(f"Không tìm thấy video đầu vào: {src}")
        if frame_stride < 1:
            raise ValueError("frame_stride phải >= 1.")

        dst.parent.mkdir(parents=True, exist_ok=True)
        raw_tmp = dst.with_name(f"{dst.stem}_raw_mp4v{dst.suffix}")

        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise RuntimeError(f"Không thể mở video: {src}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        source_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        is_yolo = MODEL_REGISTRY.get(self.model_key, {}).get("arch") == "yolo"
        is_rtdetr = MODEL_REGISTRY.get(self.model_key, {}).get("arch") == "rtdetr"
        target_imgsz = (
            640
            if is_rtdetr
            else (
                int(imgsz)
                if imgsz is not None
                else max(320, min(1280, int(round(max(width, height) / 32.0)) * 32))
            )
        )

        writer = cv2.VideoWriter(
            str(raw_tmp),
            cv2.VideoWriter_fourcc(*"mp4v"),
            source_fps,
            (width, height),
        )
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Không thể khởi tạo OpenCV VideoWriter.")

        # Reset predictor & tracker state cleanly between independent videos / predict calls
        if hasattr(self.model, "predictor"):
            self.model.predictor = None

        sampled_dets: dict[int, list[dict[str, Any]]] = {}
        processed_frames = 0
        frame_idx = 0
        start_time = time.perf_counter()

        try:
            # Pass 1: Neural network inference across video frames
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if max_frames is not None and frame_idx >= max_frames:
                    break

                if frame_idx % frame_stride == 0:
                    if use_tracking and is_yolo:
                        res = self.model.track(
                            frame,
                            imgsz=target_imgsz,
                            conf=conf,
                            iou=iou,
                            persist=True,
                            tracker="bytetrack.yaml",
                            verbose=False,
                            device=self.device,
                        )
                    else:
                        res = self.model.predict(
                            frame,
                            imgsz=target_imgsz,
                            conf=conf,
                            iou=iou,
                            verbose=False,
                            device=self.device,
                        )
                    sampled_dets[frame_idx] = self._extract_detections(
                        res[0], iou_threshold=iou, agnostic_nms=agnostic_nms
                    )
                    processed_frames += 1

                frame_idx += 1
                if progress_callback is not None and total_frames > 0:
                    progress_callback(min(frame_idx, total_frames), total_frames)
        finally:
            cap.release()

        actual_frames = frame_idx
        clean_sampled = self._filter_transient_detections(
            sampled_dets,
            min_confirm_frames=min_confirm_frames,
            frame_stride=frame_stride,
        )

        # Pass 2: Fast annotation render with transient false positives removed
        records: list[dict[str, Any]] = []
        last_detections: list[dict[str, Any]] = []
        infer_seconds = max(1e-6, time.perf_counter() - start_time)
        avg_fps = actual_frames / infer_seconds
        mode_tag = "ByteTrack" if (use_tracking and is_yolo) else "Detect"

        cap2 = cv2.VideoCapture(str(src))
        render_idx = 0
        try:
            while render_idx < actual_frames:
                ok, frame = cap2.read()
                if not ok:
                    break
                if render_idx in clean_sampled:
                    last_detections = clean_sampled[render_idx]
                    timestamp_s = render_idx / source_fps
                    for det in last_detections:
                        records.append({
                            "frame": render_idx,
                            "timestamp_s": round(timestamp_s, 3),
                            **det,
                        })

                hud = (
                    f"{self.model_key.upper()} ({mode_tag}) | Frame {render_idx + 1}"
                    f"{f'/{total_frames}' if total_frames else ''} | {avg_fps:.1f} FPS | {len(last_detections)} biển báo"
                )
                annotated = draw_detections(frame, last_detections, hud_text=hud)
                writer.write(annotated)
                render_idx += 1
        finally:
            cap2.release()
            writer.release()

        total_seconds = time.perf_counter() - start_time

        if _transcode_to_h264(raw_tmp, dst):
            raw_tmp.unlink(missing_ok=True)
        else:
            raw_tmp.replace(dst)

        det_df = pd.DataFrame(records)
        if det_df.empty:
            summary_df = pd.DataFrame(columns=["class_id", "name_vi", "detections", "unique_tracks", "avg_conf"])
            unique_tracks = 0 if (use_tracking and is_yolo) else None
        else:
            if use_tracking and is_yolo and det_df["track_id"].notna().any():
                unique_tracks = int(det_df["track_id"].dropna().nunique())
                grouped = det_df.groupby(["class_id", "name_vi"], as_index=False).agg(
                    detections=("class_id", "count"),
                    unique_tracks=("track_id", "nunique"),
                    avg_conf=("confidence", "mean"),
                )
            else:
                unique_tracks = None
                grouped = det_df.groupby(["class_id", "name_vi"], as_index=False).agg(
                    detections=("class_id", "count"),
                    avg_conf=("confidence", "mean"),
                )
                grouped["unique_tracks"] = "N/A"
            summary_df = grouped.sort_values("detections", ascending=False).reset_index(drop=True)

        return VideoProcessResult(
            output_video_path=dst,
            total_frames=frame_idx,
            processed_frames=processed_frames,
            source_fps=source_fps,
            processing_seconds=total_seconds,
            processing_fps=frame_idx / total_seconds if total_seconds > 0 else 0.0,
            total_detections=len(records),
            unique_tracks=unique_tracks,
            detections_df=det_df,
            class_summary_df=summary_df,
        )
