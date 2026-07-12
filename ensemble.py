"""
ensemble.py
-----------
Weighted Box Fusion (WBF) logic that merges predictions from the two
YOLO models (YOLOv8n + YOLOv8s) into a single, higher-quality set of
detections.

WBF (Solovyev et al., 2021) is generally superior to standard NMS or
Soft-NMS when fusing boxes from multiple different detectors, because it
averages box coordinates weighted by confidence instead of just
discarding overlapping boxes.
"""

import numpy as np
from ensemble_boxes import weighted_boxes_fusion


def fuse_predictions(
    boxes_list,
    scores_list,
    labels_list,
    weights=None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.0001,
):
    """
    Fuse detections from multiple models using Weighted Box Fusion.

    Args:
        boxes_list: list of per-model box lists, each box normalized xyxy [0,1]
        scores_list: list of per-model confidence score lists
        labels_list: list of per-model class-id lists
        weights: optional list of per-model weights (e.g. [1.0, 1.5] to
                 trust YOLOv8s slightly more than YOLOv8n). Defaults to
                 equal weighting.
        iou_thr: IoU threshold above which boxes are considered the same object
        skip_box_thr: boxes with score below this are discarded before fusion

    Returns:
        fused_boxes (np.ndarray): Nx4 normalized xyxy boxes
        fused_scores (np.ndarray): N confidence scores
        fused_labels (np.ndarray): N class ids (as ints)
    """
    # If every model returned zero boxes, short-circuit to avoid WBF errors.
    if all(len(b) == 0 for b in boxes_list):
        return np.empty((0, 4)), np.empty((0,)), np.empty((0,), dtype=int)

    if weights is None:
        weights = [1.0] * len(boxes_list)

    fused_boxes, fused_scores, fused_labels = weighted_boxes_fusion(
        boxes_list,
        scores_list,
        labels_list,
        weights=weights,
        iou_thr=iou_thr,
        skip_box_thr=skip_box_thr,
    )

    return fused_boxes, fused_scores, fused_labels.astype(int)


def denormalize_boxes(boxes_norm: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """Convert normalized [0,1] xyxy boxes back to absolute pixel coordinates
    for drawing on the original image."""
    if len(boxes_norm) == 0:
        return boxes_norm

    boxes_abs = boxes_norm.copy()
    boxes_abs[:, [0, 2]] *= img_w
    boxes_abs[:, [1, 3]] *= img_h
    return boxes_abs
