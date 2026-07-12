"""
app.py
------
Streamlit UI for the YOLOv8n + YOLOv8s Ensemble Object Detector.

Runs both models on an input (image / video / webcam snapshot), fuses
their predictions with Weighted Box Fusion, and displays the annotated
result alongside detection statistics, FPS, and inference time.

Run locally:
    streamlit run app.py
"""

import os
import tempfile
import time

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from detector import load_models, run_dual_inference
from ensemble import fuse_predictions, denormalize_boxes
from utils import draw_detections, count_classes, bgr_to_rgb, \
    encode_image_for_download, FPSTracker

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="YOLO Ensemble Detection",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Dark, professional UI styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
    }
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        text-align: center;
        color: #f5f5f5;
        letter-spacing: 1px;
        margin-bottom: 0.1rem;
    }
    .sub-title {
        text-align: center;
        color: #8b949e;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(145deg, #161b22, #1c2129);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 14px 18px;
        text-align: center;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #58a6ff;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .class-badge {
        display: inline-block;
        background-color: #1c2129;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 6px 12px;
        margin: 4px 4px 0 0;
        color: #e6edf3;
        font-size: 0.9rem;
    }
    section[data-testid="stSidebar"] {
        background-color: #10141b;
        border-right: 1px solid #30363d;
    }
    div.stButton > button {
        background-color: #238636;
        color: white;
        border-radius: 8px;
        border: none;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🎯 YOLO ENSEMBLE OBJECT DETECTION</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">YOLOv8n + YOLOv8s &nbsp;|&nbsp; '
    'Weighted Box Fusion &nbsp;|&nbsp; Real-time Statistics</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar: model paths + inference controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    st.markdown("**Model Weights**")
    model_n_path = st.text_input(
        "YOLOv8n weights path", value="models/best_n.pt",
        help="Path to your first trained model, e.g. best.pt"
    )
    model_s_path = st.text_input(
        "YOLOv8s weights path", value="models/best_s.pt",
        help="Path to your second trained model, e.g. best (1).pt"
    )

    st.markdown("---")
    st.markdown("**Detection Parameters**")
    confidence = st.slider("Confidence threshold", 0.05, 1.0, 0.25, 0.05)
    iou_threshold = st.slider("IoU threshold (WBF + NMS)", 0.05, 0.95, 0.55, 0.05)

    st.markdown("---")
    st.markdown("**Model Trust Weights (WBF)**")
    weight_n = st.slider("YOLOv8n weight", 0.1, 3.0, 1.0, 0.1)
    weight_s = st.slider("YOLOv8s weight", 0.1, 3.0, 1.0, 0.1)

    st.markdown("---")
    input_mode = st.radio(
        "Input Source",
        ["🖼️ Upload Image", "🎞️ Upload Video", "📷 Webcam Snapshot"],
    )

    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.8rem;color:#8b949e;'>"
        "Model Used:<br>✔ YOLOv8n<br>✔ YOLOv8s<br>✔ Weighted Box Fusion"
        "</div>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Load models (cached — only actually loads weights once per session)
# ---------------------------------------------------------------------------
def get_models():
    if not os.path.exists(model_n_path) or not os.path.exists(model_s_path):
        st.error(
            f"⚠️ Model weights not found.\n\n"
            f"- YOLOv8n path: `{model_n_path}` {'✅' if os.path.exists(model_n_path) else '❌ missing'}\n"
            f"- YOLOv8s path: `{model_s_path}` {'✅' if os.path.exists(model_s_path) else '❌ missing'}\n\n"
            f"Place your two trained `.pt` files in the `models/` folder "
            f"(or update the paths in the sidebar) and rerun."
        )
        st.stop()
    with st.spinner("Loading YOLOv8n + YOLOv8s models..."):
        return load_models(model_n_path, model_s_path)


model_n, model_s = get_models()


# ---------------------------------------------------------------------------
# Shared metrics renderer
# ---------------------------------------------------------------------------
def render_metrics(num_detections, fps, timings, class_counts):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value">{num_detections}</div>'
            f'<div class="metric-label">Detections</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value">{fps:.1f}</div>'
            f'<div class="metric-label">FPS</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value">{timings["total_ms"]:.0f} ms</div>'
            f'<div class="metric-label">Inference Time</div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value">{len(class_counts)}</div>'
            f'<div class="metric-label">Classes Found</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("#### 📊 Detected Objects")
    if class_counts:
        badges = "".join(
            f'<span class="class-badge">{name}: <b>{count}</b></span>'
            for name, count in class_counts.items()
        )
        st.markdown(badges, unsafe_allow_html=True)
    else:
        st.info("No objects detected above the current confidence threshold.")

    with st.expander("🔧 Per-model timing breakdown"):
        st.write(f"YOLOv8n inference: **{timings['yolov8n_ms']} ms**")
        st.write(f"YOLOv8s inference: **{timings['yolov8s_ms']} ms**")
        st.write(f"Total (dual model): **{timings['total_ms']} ms**")


def process_frame(image_bgr: np.ndarray):
    """Full pipeline: dual inference -> WBF fusion -> draw -> stats.
    Returns (annotated_bgr, class_counts, timings, fps)."""
    t0 = time.time()

    result = run_dual_inference(
        model_n, model_s, image_bgr, conf=confidence, iou=iou_threshold
    )

    fused_boxes, fused_scores, fused_labels = fuse_predictions(
        result["boxes_list"],
        result["scores_list"],
        result["labels_list"],
        weights=[weight_n, weight_s],
        iou_thr=iou_threshold,
    )

    h, w = image_bgr.shape[:2]
    boxes_abs = denormalize_boxes(fused_boxes, w, h)

    annotated = draw_detections(
        image_bgr, boxes_abs, fused_scores, fused_labels, result["class_names"]
    )

    class_counts = count_classes(fused_labels, result["class_names"])
    elapsed = time.time() - t0
    fps = 1.0 / elapsed if elapsed > 0 else 0.0

    return annotated, class_counts, result["timings"], fps, len(fused_labels)


# ---------------------------------------------------------------------------
# MODE 1: Image Upload
# ---------------------------------------------------------------------------
if input_mode == "🖼️ Upload Image":
    uploaded_file = st.file_uploader(
        "Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"]
    )

    if uploaded_file is not None:
        pil_image = Image.open(uploaded_file).convert("RGB")
        image_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        with st.spinner("Running ensemble detection..."):
            annotated, class_counts, timings, fps, n_det = process_frame(image_bgr)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Original Image")
            st.image(pil_image, use_container_width=True)
        with col2:
            st.markdown("#### Ensemble Prediction")
            st.image(bgr_to_rgb(annotated), use_container_width=True)

        st.markdown("---")
        render_metrics(n_det, fps, timings, class_counts)

        st.markdown("---")
        download_bytes = encode_image_for_download(annotated, ext=".png")
        st.download_button(
            "⬇️ Download Annotated Image",
            data=download_bytes,
            file_name=f"annotated_{uploaded_file.name.rsplit('.', 1)[0]}.png",
            mime="image/png",
        )
    else:
        st.info("👆 Upload an image to run ensemble detection.")


# ---------------------------------------------------------------------------
# MODE 2: Video Upload
# ---------------------------------------------------------------------------
elif input_mode == "🎞️ Upload Video":
    uploaded_video = st.file_uploader(
        "Upload a video", type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded_video is not None:
        tmp_in = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp_in.write(uploaded_video.read())
        tmp_in.close()

        cap = cv2.VideoCapture(tmp_in.name)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        out_path = os.path.join(tempfile.gettempdir(), "annotated_output.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, src_fps, (width, height))

        frame_placeholder = st.empty()
        progress_bar = st.progress(0)
        metrics_placeholder = st.empty()

        fps_tracker = FPSTracker(window=15)
        frame_idx = 0
        overall_class_totals = {}
        last_timings = {"yolov8n_ms": 0, "yolov8s_ms": 0, "total_ms": 0}

        stop_btn_col, _ = st.columns([1, 5])
        with stop_btn_col:
            stop = st.button("⏹ Stop processing")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or stop:
                break

            t0 = time.time()
            annotated, class_counts, timings, _, n_det = process_frame(frame)
            frame_time = time.time() - t0
            live_fps = fps_tracker.tick(frame_time)

            writer.write(annotated)
            frame_idx += 1
            last_timings = timings

            for name, cnt in class_counts.items():
                overall_class_totals[name] = overall_class_totals.get(name, 0) + cnt

            if frame_idx % 2 == 0 or frame_idx == total_frames:
                frame_placeholder.image(
                    bgr_to_rgb(annotated), use_container_width=True,
                    caption=f"Frame {frame_idx}/{total_frames} | FPS: {live_fps:.1f}"
                )
                if total_frames > 0:
                    progress_bar.progress(min(frame_idx / total_frames, 1.0))

        cap.release()
        writer.release()
        os.unlink(tmp_in.name)

        st.success(f"✅ Processed {frame_idx} frames.")
        render_metrics(
            sum(overall_class_totals.values()),
            live_fps if frame_idx else 0.0,
            last_timings,
            dict(sorted(overall_class_totals.items(), key=lambda kv: kv[1], reverse=True)),
        )

        with open(out_path, "rb") as f:
            st.download_button(
                "⬇️ Download Annotated Video",
                data=f.read(),
                file_name="annotated_output.mp4",
                mime="video/mp4",
            )
    else:
        st.info("👆 Upload a video to run ensemble detection frame-by-frame.")


# ---------------------------------------------------------------------------
# MODE 3: Webcam Snapshot
# ---------------------------------------------------------------------------
elif input_mode == "📷 Webcam Snapshot":
    st.caption(
        "Captures a single frame from your browser's webcam and runs "
        "ensemble detection on it. (Continuous live-stream detection "
        "requires `streamlit-webrtc` + a TURN server for cloud "
        "deployments — this snapshot mode works everywhere out of the box.)"
    )
    camera_image = st.camera_input("Take a photo")

    if camera_image is not None:
        pil_image = Image.open(camera_image).convert("RGB")
        image_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

        with st.spinner("Running ensemble detection..."):
            annotated, class_counts, timings, fps, n_det = process_frame(image_bgr)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Original Capture")
            st.image(pil_image, use_container_width=True)
        with col2:
            st.markdown("#### Ensemble Prediction")
            st.image(bgr_to_rgb(annotated), use_container_width=True)

        st.markdown("---")
        render_metrics(n_det, fps, timings, class_counts)

        st.markdown("---")
        download_bytes = encode_image_for_download(annotated, ext=".png")
        st.download_button(
            "⬇️ Download Annotated Snapshot",
            data=download_bytes,
            file_name="annotated_webcam.png",
            mime="image/png",
        )
