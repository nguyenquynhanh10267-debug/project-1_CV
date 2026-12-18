"""Streamlit Web Application for Vietnam Traffic Sign Recognition (YOLO11n + ByteTrack)."""

from __future__ import annotations

import importlib
import io
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageGrab

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import video.pipeline as video_pipeline  # noqa: E402
from video.pipeline import MODEL_REGISTRY, TrafficSignPipeline  # noqa: E402


PIPELINE_FILE = SRC_DIR / "video" / "pipeline.py"
VAL_IMAGES_DIR = ROOT / "data" / "processed" / "clean_v1" / "detection" / "images" / "val"
COMPARISON_DIR = ROOT / "reports" / "comparison"

st.set_page_config(
    page_title="Nhận diện Biển báo Giao thông Việt Nam",
    page_icon="🚦",
    layout="wide",
)


@st.cache_resource(show_spinner="Đang tải mô hình...")
def get_pipeline(model_key: str, _code_mtime: float) -> TrafficSignPipeline:
    importlib.reload(video_pipeline)
    return video_pipeline.TrafficSignPipeline(model_key=model_key)


def get_sample_images(limit: int = 20) -> list[Path]:
    if not VAL_IMAGES_DIR.is_dir():
        return []
    return sorted(VAL_IMAGES_DIR.glob("*.jpg"))[:limit]


def main() -> None:
    st.title("🚦 Hệ thống Nhận diện Biển báo Giao thông Việt Nam")
    st.caption("Powered by **YOLO11n** (và tùy chọn đối chứng **RT-DETR-L**) • 52 loại biển báo Việt Nam • Theo dõi đối tượng **ByteTrack**")

    with st.sidebar:
        st.header("⚙️ Cấu hình suy luận")
        available_models = [
            key for key, spec in MODEL_REGISTRY.items() if Path(spec["weights"]).is_file()
        ]
        if not available_models:
            st.error("Không tìm thấy file trọng số trong models/.")
            st.stop()

        model_key = st.selectbox(
            "Chọn mô hình",
            options=available_models,
            format_func=lambda k: MODEL_REGISTRY[k]["label"],
            index=0,
        )
        conf_thres = st.slider("Ngưỡng tin cậy (Confidence)", 0.10, 0.90, 0.35, 0.05)
        iou_thres = st.slider("Ngưỡng lọc trùng (IoU NMS)", 0.10, 0.90, 0.45, 0.05)
        agnostic_nms = st.checkbox(
            "Chống chồng nhãn (Class-Agnostic NMS)",
            value=True,
            help="Khi 1 biển báo bị đoán thành 2–3 nhãn chồng lên nhau, chỉ giữ lại nhãn có độ tin cậy cao nhất.",
        )
        imgsz_choice = st.selectbox(
            "Độ phân giải xử lý nội bộ (imgsz)",
            options=[640, "Tự động (Free size theo ảnh gốc)", 800, 960],
            index=0,
            disabled=(MODEL_REGISTRY[model_key].get("arch") == "rtdetr"),
            help="Ảnh/video mọi thiết bị đều giữ nguyên tỷ lệ gốc. Chọn 640 để xử lý nhanh nhất (~20 FPS); chọn 960 hoặc Tự động nếu muốn soi biển ở rất xa.",
        )
        imgsz = None if imgsz_choice == "Tự động (Free size theo ảnh gốc)" else int(imgsz_choice)

        st.divider()
        st.subheader("🎬 Tùy chọn xử lý Video")
        use_tracking = st.checkbox(
            "Bật theo dõi ByteTrack (gán ID & đếm biển duy nhất)",
            value=True,
            disabled=(MODEL_REGISTRY[model_key].get("arch") != "yolo"),
        )
        frame_stride = st.selectbox(
            "Bước nhảy khung hình (Frame Stride)",
            options=[1, 2, 3],
            index=0,
            help="Chọn 2 hoặc 3 để tăng tốc xử lý trên CPU khi video dài.",
        )
        min_confirm_frames = st.slider(
            "Lọc nhiễu thời gian (Số frame liên tiếp tối thiểu)",
            min_value=1,
            max_value=15,
            value=5,
            help="Loại bỏ trực tiếp khỏi cả hình vẽ trên Video lẫn bảng thống kê các bảng hiệu/biển tên đường bị nhòe chỉ lóe lên 1–4 frame (< 0.2s).",
        )

    code_mtime = PIPELINE_FILE.stat().st_mtime if PIPELINE_FILE.is_file() else 0.0
    pipeline = get_pipeline(model_key, code_mtime)

    tab_img, tab_vid, tab_cam, tab_bench = st.tabs([
        "🖼️ Nhận diện Ảnh",
        "🎥 Nhận diện Video",
        "📹 Camera trực tiếp",
        "📊 So sánh 5 Mô hình",
    ])

    # ================= TAB 1: IMAGE =================
    with tab_img:
        col_up, col_clip, col_clear = st.columns([3, 1.4, 1.0])
        with col_up:
            uploaded_img = st.file_uploader(
                "Tải ảnh giao thông từ máy tính (.jpg, .png, .webp)",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
                key="img_uploader",
            )
        with col_clip:
            st.write("")
            st.write("")
            paste_clicked = st.button(
                "📋 Dán ảnh từ Clipboard",
                use_container_width=True,
                help="Copy ảnh (Win+Shift+S, Ctrl+C ảnh hoặc file ảnh) rồi bấm nút này.",
            )
        with col_clear:
            st.write("")
            st.write("")
            clear_clicked = st.button(
                "🗑️ Xóa ảnh",
                use_container_width=True,
                disabled="img_bytes" not in st.session_state,
            )

        if clear_clicked:
            st.session_state.pop("img_bytes", None)
            st.session_state.pop("img_name", None)
            st.rerun()

        if paste_clicked:
            try:
                clip_data = ImageGrab.grabclipboard()
                pasted_bytes: bytes | None = None
                pasted_name = "clipboard_image.png"
                if isinstance(clip_data, Image.Image):
                    buf = io.BytesIO()
                    clip_data.convert("RGB").save(buf, format="PNG")
                    pasted_bytes = buf.getvalue()
                elif isinstance(clip_data, list):
                    for item in clip_data:
                        p = Path(item)
                        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                            pasted_bytes = p.read_bytes()
                            pasted_name = p.name
                            break

                if pasted_bytes:
                    st.session_state["img_bytes"] = pasted_bytes
                    st.session_state["img_name"] = pasted_name
                else:
                    st.warning("Clipboard hiện không có ảnh. Hãy copy ảnh (Win+Shift+S hoặc chuột phải → Sao chép hình ảnh) rồi thử lại.")
            except Exception as exc:
                st.error(f"Không thể đọc ảnh từ clipboard: {exc}")

        sample_paths = get_sample_images(24)
        sample_choice = None
        if sample_paths:
            sample_names = ["-- Không dùng ảnh mẫu --"] + [p.name for p in sample_paths]
            picked = st.selectbox("Hoặc chọn nhanh ảnh mẫu từ tập Clean Validation:", sample_names)
            if picked != "-- Không dùng ảnh mẫu --":
                sample_choice = VAL_IMAGES_DIR / picked

        if uploaded_img is not None:
            up_token = f"upload:{getattr(uploaded_img, 'file_id', uploaded_img.name)}:{uploaded_img.size}"
            if up_token != st.session_state.get("last_seen_upload_token"):
                st.session_state["last_seen_upload_token"] = up_token
                st.session_state["img_bytes"] = uploaded_img.getvalue()
                st.session_state["img_name"] = uploaded_img.name
        else:
            st.session_state.pop("last_seen_upload_token", None)

        if sample_choice is not None:
            sample_token = f"sample:{sample_choice.name}"
            if sample_token != st.session_state.get("last_seen_sample_token"):
                st.session_state["last_seen_sample_token"] = sample_token
                st.session_state["img_bytes"] = sample_choice.read_bytes()
                st.session_state["img_name"] = sample_choice.name
        else:
            st.session_state.pop("last_seen_sample_token", None)

        bgr_input: np.ndarray | None = None
        img_name = st.session_state.get("img_name", "image.jpg")
        cached_bytes = st.session_state.get("img_bytes")
        if cached_bytes:
            file_bytes = np.frombuffer(cached_bytes, dtype=np.uint8)
            bgr_input = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        col_left, col_right = st.columns([1, 1])

        if bgr_input is not None:
            annotated_bgr, detections, elapsed_ms = pipeline.predict_image(
                bgr_input, conf=conf_thres, iou=iou_thres, imgsz=imgsz, agnostic_nms=agnostic_nms
            )
            with col_left:
                st.subheader("Ảnh gốc")
                st.image(cv2.cvtColor(bgr_input, cv2.COLOR_BGR2RGB), use_container_width=True)
            with col_right:
                st.subheader(f"Kết quả ({len(detections)} biển báo • {elapsed_ms:.1f} ms)")
                st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

            if detections:
                det_df = pd.DataFrame([
                    {
                        "Class ID": d["class_id"],
                        "Tên biển báo (Tiếng Việt)": d["name_vi"],
                        "Tên tiếng Anh": d["name_en"],
                        "Độ tin cậy": round(d["confidence"], 4),
                        "Tọa độ (x1, y1, x2, y2)": f"({int(d['x1'])}, {int(d['y1'])}, {int(d['x2'])}, {int(d['y2'])})",
                    }
                    for d in detections
                ])
                st.dataframe(det_df, use_container_width=True, hide_index=True)
            else:
                st.info("Không phát hiện biển báo nào vượt ngưỡng tin cậy hiện tại.")

            ok_enc, enc_buf = cv2.imencode(".png", annotated_bgr)
            if ok_enc:
                st.download_button(
                    "⬇️ Tải ảnh đã gắn nhãn (.png)",
                    data=enc_buf.tobytes(),
                    file_name=f"detected_{Path(img_name).stem}.png",
                    mime="image/png",
                )

    # ================= TAB 2: VIDEO =================
    with tab_vid:
        uploaded_vid = st.file_uploader(
            "Tải video giao thông lên (.mp4, .avi, .mov, .mkv)",
            type=["mp4", "avi", "mov", "mkv"],
            key="vid_uploader",
        )

        if uploaded_vid is not None:
            st.write(f"**File đã chọn:** `{uploaded_vid.name}` ({uploaded_vid.size / (1024**2):.2f} MB)")
            if st.button("🚀 Bắt đầu nhận diện Video", type="primary"):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_path = Path(tmp_dir)
                    in_video = tmp_path / uploaded_vid.name
                    out_video = tmp_path / f"annotated_{Path(uploaded_vid.name).stem}.mp4"
                    in_video.write_bytes(uploaded_vid.getbuffer())

                    progress_bar = st.progress(0.0, text="Đang xử lý khung hình...")

                    def _on_progress(done: int, total: int) -> None:
                        pct = min(1.0, done / max(1, total))
                        progress_bar.progress(pct, text=f"Đang xử lý frame {done}/{total} ({pct*100:.0f}%)")

                    result = pipeline.process_video(
                        in_video,
                        out_video,
                        conf=conf_thres,
                        iou=iou_thres,
                        imgsz=imgsz,
                        agnostic_nms=agnostic_nms,
                        use_tracking=use_tracking,
                        frame_stride=frame_stride,
                        min_confirm_frames=min_confirm_frames,
                        progress_callback=_on_progress,
                    )
                    progress_bar.progress(1.0, text="✅ Hoàn tất xử lý video!")

                    st.session_state["last_video_bytes"] = out_video.read_bytes()
                    st.session_state["last_video_name"] = out_video.name
                    st.session_state["last_video_df"] = result.detections_df
                    st.session_state["last_video_params"] = {
                        "model_key": model_key,
                        "conf": conf_thres,
                        "iou": iou_thres,
                        "imgsz": imgsz,
                        "use_tracking": use_tracking,
                        "frame_stride": frame_stride,
                        "min_confirm_frames": min_confirm_frames,
                    }
                    st.session_state["last_video_meta"] = {
                        "total_frames": result.total_frames,
                        "processing_seconds": result.processing_seconds,
                        "processing_fps": result.processing_fps,
                        "total_detections": result.total_detections,
                        "unique_tracks": result.unique_tracks,
                    }

        if "last_video_bytes" in st.session_state:
            meta = st.session_state["last_video_meta"]
            run_params = st.session_state.get("last_video_params", {})
            raw_df: pd.DataFrame = st.session_state.get("last_video_df", pd.DataFrame())

            # Cảnh báo rõ khi người dùng đổi tham số sau khi đã render xong video
            changed = (
                run_params.get("model_key") != model_key
                or run_params.get("conf") != conf_thres
                or run_params.get("iou") != iou_thres
                or run_params.get("use_tracking") != use_tracking
            )
            if changed:
                st.warning(
                    f"⚠️ Video đang hiển thị được vẽ với cấu hình trước đó "
                    f"(**{run_params.get('model_key')}**, `conf={run_params.get('conf')}`). "
                    "Bảng thống kê bên dưới tự lọc theo ngưỡng mới nếu `conf` tăng lên; "
                    "bấm lại **🚀 Bắt đầu nhận diện Video** ở trên nếu muốn **vẽ lại khung hình video**."
                )

            min_frames_filter = st.slider(
                "Lọc nhiễu bảng thống kê — Số frame xuất hiện tối thiểu của một loại biển báo",
                min_value=1,
                max_value=30,
                value=max(5, int(run_params.get("min_confirm_frames", 5))),
                help="Các biển báo chỉ lóe lên 1–4 frame thường là nhận diện nhầm từ biển tên đường/bảng hiệu nhòe. Tăng giá trị này để bảng thống kê chỉ giữ các biển báo xuất hiện ổn định.",
            )

            # Lọc trực tiếp bảng thống kê & số liệu theo conf_thres hiện tại và min_frames_filter
            filtered_df = raw_df.copy()
            if not filtered_df.empty:
                if conf_thres > float(run_params.get("conf", 0.0)):
                    filtered_df = filtered_df[filtered_df["confidence"] >= conf_thres]
                counts_per_cls = filtered_df.groupby("class_id")["frame"].transform("nunique")
                filtered_df = filtered_df[counts_per_cls >= min_frames_filter]

            if filtered_df.empty:
                live_total_det = 0
                live_unique_tracks = 0 if run_params.get("use_tracking") else None
                live_summary_df = pd.DataFrame()
            else:
                live_total_det = len(filtered_df)
                has_tracks = "track_id" in filtered_df.columns and filtered_df["track_id"].notna().any()
                live_unique_tracks = int(filtered_df["track_id"].dropna().nunique()) if has_tracks else None
                agg_spec = {
                    "detections": ("frame", "count"),
                    "first_s": ("timestamp_s", "min"),
                    "last_s": ("timestamp_s", "max"),
                    "avg_conf": ("confidence", "mean"),
                }
                if has_tracks:
                    agg_spec["unique_tracks"] = ("track_id", "nunique")
                live_summary_df = (
                    filtered_df.groupby(["class_id", "name_vi"], as_index=False)
                    .agg(**agg_spec)
                    .sort_values("detections", ascending=False)
                    .reset_index(drop=True)
                )
                live_summary_df["Khoảng thời gian"] = live_summary_df.apply(
                    lambda r: f"{r['first_s']:.1f}s – {r['last_s']:.1f}s", axis=1
                )
                live_summary_df["avg_conf"] = live_summary_df["avg_conf"].round(3)
                cols_order = ["class_id", "name_vi", "detections"]
                if "unique_tracks" in live_summary_df.columns:
                    cols_order.append("unique_tracks")
                cols_order.extend(["avg_conf", "Khoảng thời gian"])
                live_summary_df = live_summary_df[cols_order]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tổng số frame", f"{meta['total_frames']}")
            m2.metric("Tốc độ xử lý", f"{meta['processing_fps']:.2f} FPS")
            m3.metric("Tổng lượt phát hiện (đã lọc)", f"{live_total_det}")
            m4.metric(
                "Biển báo duy nhất (ByteTrack)",
                str(live_unique_tracks) if live_unique_tracks is not None else "N/A",
            )

            st.subheader("Video kết quả")
            st.video(st.session_state["last_video_bytes"])

            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    "⬇️ Tải Video đã gắn nhãn (.mp4)",
                    data=st.session_state["last_video_bytes"],
                    file_name=st.session_state["last_video_name"],
                    mime="video/mp4",
                )
            with dl2:
                if not filtered_df.empty:
                    csv_bytes = filtered_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
                    st.download_button(
                        "⬇️ Tải Log nhận diện (.csv)",
                        data=csv_bytes,
                        file_name=f"{Path(st.session_state['last_video_name']).stem}.csv",
                        mime="text/csv",
                    )

            if not live_summary_df.empty:
                st.subheader("Thống kê các loại biển báo xuất hiện trong Video")
                st.dataframe(live_summary_df, use_container_width=True, hide_index=True)
            else:
                st.info("Không có biển báo nào thỏa điều kiện lọc hiện tại.")

    # ================= TAB 3: LIVE CAMERA =================
    with tab_cam:
        st.subheader("Nhận diện trực tiếp qua Camera / Webcam")
        cam_mode = st.radio(
            "Chọn chế độ Camera:",
            ["Stream trực tiếp (Webcam máy tính)", "Chụp nhanh qua trình duyệt"],
            horizontal=True,
        )

        if cam_mode == "Stream trực tiếp (Webcam máy tính)":
            cam_index = st.number_input("Camera Index (mặc định 0)", min_value=0, max_value=5, value=0, step=1)
            run_cam = st.toggle("🟢 Bật Camera trực tiếp", value=False)
            frame_slot = st.empty()
            info_slot = st.empty()

            if run_cam:
                cap = cv2.VideoCapture(int(cam_index))
                if not cap.isOpened():
                    st.error(f"Không mở được Camera index {cam_index}. Hãy kiểm tra kết nối webcam hoặc chọn chế độ 'Chụp nhanh qua trình duyệt'.")
                else:
                    try:
                        while run_cam:
                            ok, frame = cap.read()
                            if not ok:
                                st.warning("Mất tín hiệu từ camera.")
                                break
                            annotated_bgr, dets, ms = pipeline.predict_image(
                                frame, conf=conf_thres, iou=iou_thres, imgsz=imgsz, agnostic_nms=agnostic_nms
                            )
                            frame_slot.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
                            if dets:
                                summary_txt = " | ".join(f"{d['name_vi']} ({d['confidence']:.2f})" for d in dets)
                                info_slot.success(f"Phát hiện ({ms:.0f} ms): {summary_txt}")
                            else:
                                info_slot.info(f"Đang quét ({ms:.0f} ms) — Chưa thấy biển báo vượt ngưỡng {conf_thres:.2f}")
                    finally:
                        cap.release()
        else:
            cam_pic = st.camera_input("Đưa ảnh biển báo trước camera rồi bấm chụp")
            if cam_pic is not None:
                pic_bytes = np.frombuffer(cam_pic.getvalue(), dtype=np.uint8)
                bgr_pic = cv2.imdecode(pic_bytes, cv2.IMREAD_COLOR)
                annotated_bgr, dets, ms = pipeline.predict_image(
                    bgr_pic, conf=conf_thres, iou=iou_thres, imgsz=imgsz, agnostic_nms=agnostic_nms
                )
                st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), caption=f"Kết quả ({ms:.1f} ms)", use_container_width=True)
                if dets:
                    st.dataframe(
                        pd.DataFrame([
                            {"Class ID": d["class_id"], "Tên biển báo": d["name_vi"], "Độ tin cậy": round(d["confidence"], 3)}
                            for d in dets
                        ]),
                        use_container_width=True,
                        hide_index=True,
                    )

    # ================= TAB 4: BENCHMARK =================
    with tab_bench:
        st.subheader("Kết quả đối sánh 5 mô hình trên tập Clean Validation (`clean_v1`)")
        summary_csv = COMPARISON_DIR / "model_comparison_summary.csv"
        if summary_csv.is_file():
            df_cmp = pd.read_csv(summary_csv)
            st.dataframe(df_cmp, use_container_width=True, hide_index=True)

        chart_files = [
            ("01_crop_classification_comparison.png", "Phân loại ảnh crop (802 mẫu)"),
            ("02_e2e_detection_comparison.png", "Phát hiện End-to-End (355 ảnh, IoU >= 0.5)"),
            ("03_speed_size_cost_tradeoff.png", "Tốc độ, Thời gian Train, Dung lượng & Hiệu năng"),
            ("04_per_class_f1_comparison.png", "F1-score theo từng lớp biển báo"),
        ]
        for fname, caption in chart_files:
            p = COMPARISON_DIR / fname
            if p.is_file():
                st.image(str(p), caption=caption, use_container_width=True)

        v2_csv = COMPARISON_DIR / "clean_v1_vs_v2_aug_summary.csv"
        v2_chart = COMPARISON_DIR / "05_clean_v1_vs_v2_aug_comparison.png"
        if v2_csv.is_file() or v2_chart.is_file():
            st.divider()
            st.subheader("📈 Đối chiếu trước (`clean_v1`) và sau tăng cường dữ liệu (`clean_v2_aug`)")
            if v2_csv.is_file():
                st.dataframe(pd.read_csv(v2_csv), use_container_width=True, hide_index=True)
            if v2_chart.is_file():
                st.image(str(v2_chart), caption="So sánh YOLO11n & RT-DETR-L: clean_v1 vs clean_v2_aug", use_container_width=True)


if __name__ == "__main__":
    main()
