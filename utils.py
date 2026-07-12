"""
utils.py
--------
Shared helper functions: bounding-box drawing, color palette generation,
class-count aggregation, and image encode/decode helpers used by app.py.
"""

from collections import Counter

import cv2
import numpy as np

# A fixed, visually distinct color palette (BGR) so classes keep the
# same color across frames/runs instead of flickering randomly.
_PALETTE = [
    (66, 135, 245),   # blue
    (66, 245, 135),   # green
    (245, 66, 66),    # red
    (245, 188, 66),   # orange
    (188, 66, 245),   # purple
    (66, 245, 230),   # cyan
    (245, 66, 194),   # pink
    (170, 245, 66),   # lime
    (66, 90, 245),    # indigo
    (245, 149, 66),   # amber
]


def get_color(class_id: int):
    """Deterministic color per class id, cycling through the palette."""
    return _PALETTE[int(class_id) % len(_PALETTE)]


def draw_detections(image: np.ndarray, boxes_abs: np.ndarray, scores, labels,
                     class_names: dict, thickness: int = 2) -> np.ndarray:
    """
    Draw bounding boxes, class labels, and confidence scores on a copy of
    the input image.

    Args:
        image: BGR numpy image (as read by OpenCV)
        boxes_abs: Nx4 absolute-pixel xyxy boxes
        scores: N confidence scores
        labels: N class ids
        class_names: dict mapping class id -> class name
        thickness: line thickness for boxes

    Returns:
        Annotated copy of the image (BGR numpy array).
    """
    annotated = image.copy()

    for box, score, label in zip(boxes_abs, scores, labels):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        color = get_color(label)
        class_name = class_names.get(int(label), f"class_{int(label)}")
        text = f"{class_name} {score:.2f}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        (text_w, text_h), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        label_y1 = max(y1 - text_h - baseline - 4, 0)
        cv2.rectangle(
            annotated,
            (x1, label_y1),
            (x1 + text_w + 4, label_y1 + text_h + baseline + 4),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            text,
            (x1 + 2, label_y1 + text_h + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return annotated


def count_classes(labels, class_names: dict) -> dict:
    """Return a {class_name: count} dict sorted by count descending."""
    counts = Counter(int(l) for l in labels)
    named = {
        class_names.get(cls_id, f"class_{cls_id}"): count
        for cls_id, count in counts.items()
    }
    return dict(sorted(named.items(), key=lambda kv: kv[1], reverse=True))


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """OpenCV loads BGR; Streamlit/PIL expect RGB."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def encode_image_for_download(image_bgr: np.ndarray, ext: str = ".png") -> bytes:
    """Encode a BGR numpy image to bytes for use with st.download_button."""
    success, buffer = cv2.imencode(ext, image_bgr)
    if not success:
        raise RuntimeError("Failed to encode image for download.")
    return buffer.tobytes()


class FPSTracker:
    """Simple rolling-average FPS tracker for video/webcam streams."""

    def __init__(self, window: int = 30):
        self.window = window
        self._frame_times = []

    def tick(self, frame_time_s: float) -> float:
        """Register a frame's processing time (seconds) and return the
        current rolling-average FPS."""
        self._frame_times.append(frame_time_s)
        if len(self._frame_times) > self.window:
            self._frame_times.pop(0)
        avg_time = sum(self._frame_times) / len(self._frame_times)
        return 1.0 / avg_time if avg_time > 0 else 0.0
