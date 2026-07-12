"""
detector.py
-----------
Handles loading of the two YOLO models (YOLOv8n + YOLOv8s) and running
raw inference on a single frame/image. Returns normalized boxes, scores,
and labels in the format expected by ensemble.py (Weighted Box Fusion).
"""

import time
import numpy as np
import streamlit as st
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# Model loading (cached so we don't reload weights on every Streamlit rerun)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_models(model_n_path: str, model_s_path: str):
    """
    Load both YOLO models once and cache them in memory for the
    lifetime of the Streamlit session.

    Args:
        model_n_path: path to the nano model weights (e.g. best.pt)
        model_s_path: path to the small model weights (e.g. best (1).pt)

    Returns:
        (model_n, model_s) tuple of loaded ultralytics.YOLO instances
    """
    model_n = YOLO(model_n_path)
    model_s = YOLO(model_s_path)
    return model_n, model_s


def _to_normalized(boxes_xyxy: np.ndarray, img_w: int, img_h: int) -> list:
    """Convert absolute pixel xyxy boxes to normalized [0, 1] coordinates,
    which is the format Weighted Box Fusion expects."""
    normalized = []
    for x1, y1, x2, y2 in boxes_xyxy:
        normalized.append([
            max(0.0, x1 / img_w),
            max(0.0, y1 / img_h),
            min(1.0, x2 / img_w),
            min(1.0, y2 / img_h),
        ])
    return normalized


def run_single_model(model: YOLO, image: np.ndarray, conf: float, iou: float):
    """
    Run inference with a single YOLO model on one BGR image (numpy array).

    Returns:
        boxes_norm (list[list[float]]): normalized xyxy boxes
        scores (list[float])
        labels (list[int]): class ids
        class_names (dict): id -> class name mapping for this model
        inference_ms (float)
    """
    h, w = image.shape[:2]

    t0 = time.time()
    results = model.predict(
        source=image,
        conf=conf,
        iou=iou,
        verbose=False,
    )
    inference_ms = (time.time() - t0) * 1000.0

    result = results[0]
    class_names = result.names

    if result.boxes is None or len(result.boxes) == 0:
        return [], [], [], class_names, inference_ms

    boxes_xyxy = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy().tolist()
    labels = result.boxes.cls.cpu().numpy().astype(int).tolist()

    boxes_norm = _to_normalized(boxes_xyxy, w, h)

    return boxes_norm, scores, labels, class_names, inference_ms


def run_dual_inference(model_n: YOLO, model_s: YOLO, image: np.ndarray,
                        conf: float, iou: float):
    """
    Run both models on the same image and package results for the
    ensemble (WBF) step.

    Returns:
        dict with keys: boxes_list, scores_list, labels_list,
        class_names, timings (dict of per-model ms + total ms)
    """
    t_start = time.time()

    boxes_n, scores_n, labels_n, names_n, ms_n = run_single_model(
        model_n, image, conf, iou
    )
    boxes_s, scores_s, labels_s, names_s, ms_s = run_single_model(
        model_s, image, conf, iou
    )

    total_ms = (time.time() - t_start) * 1000.0

    # Prefer the class-name mapping from whichever model actually detected
    # something; fall back to model_n's names if both are empty.
    class_names = names_n if names_n else names_s

    return {
        "boxes_list": [boxes_n, boxes_s],
        "scores_list": [scores_n, scores_s],
        "labels_list": [labels_n, labels_s],
        "class_names": class_names,
        "timings": {
            "yolov8n_ms": round(ms_n, 2),
            "yolov8s_ms": round(ms_s, 2),
            "total_ms": round(total_ms, 2),
        },
    }
