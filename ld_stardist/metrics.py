from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from skimage.measure import regionprops


def binary_dice(prediction: np.ndarray, ground_truth: np.ndarray) -> float:
    pred = prediction > 0
    gt = ground_truth > 0
    denominator = int(pred.sum() + gt.sum())
    return float(2 * np.logical_and(pred, gt).sum() / denominator) if denominator else 1.0


def intersection_over_union_matrix(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
) -> np.ndarray:
    pred = prediction.astype(np.int64, copy=False)
    gt = ground_truth.astype(np.int64, copy=False)
    pred_ids = np.unique(pred[pred > 0])
    gt_ids = np.unique(gt[gt > 0])
    matrix = np.zeros((len(pred_ids), len(gt_ids)), dtype=np.float32)
    if matrix.size == 0:
        return matrix
    pred_areas = {label_id: int(np.sum(pred == label_id)) for label_id in pred_ids}
    gt_areas = {label_id: int(np.sum(gt == label_id)) for label_id in gt_ids}
    for i, pred_id in enumerate(pred_ids):
        overlapping = np.unique(gt[pred == pred_id])
        for gt_id in overlapping:
            if gt_id == 0:
                continue
            j = int(np.searchsorted(gt_ids, gt_id))
            intersection = int(np.sum((pred == pred_id) & (gt == gt_id)))
            union = pred_areas[pred_id] + gt_areas[gt_id] - intersection
            matrix[i, j] = intersection / union if union else 0.0
    return matrix


def greedy_instance_f1(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    iou_threshold: float = 0.5,
) -> dict:
    """Reproduce the greedy instance matching used in the study."""
    iou = intersection_over_union_matrix(prediction, ground_truth)
    n_pred, n_gt = iou.shape
    matched_gt: set[int] = set()
    true_positive = 0
    for pred_index in range(n_pred):
        if n_gt == 0:
            continue
        gt_index = int(np.argmax(iou[pred_index]))
        if iou[pred_index, gt_index] >= iou_threshold and gt_index not in matched_gt:
            matched_gt.add(gt_index)
            true_positive += 1
    false_positive = n_pred - true_positive
    false_negative = n_gt - true_positive
    precision = true_positive / (true_positive + false_positive) if n_pred else 0.0
    recall = true_positive / (true_positive + false_negative) if n_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _centroids(labels: np.ndarray) -> np.ndarray:
    regions = regionprops(labels)
    if not regions:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray([region.centroid for region in regions], dtype=np.float32)


def centroid_f1(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    tolerance_px: float = 5.0,
) -> dict:
    pred_centroids = _centroids(prediction)
    gt_centroids = _centroids(ground_truth)
    true_positive = 0
    if len(pred_centroids) and len(gt_centroids):
        distances = cdist(pred_centroids, gt_centroids)
        pred_indices, gt_indices = linear_sum_assignment(distances)
        true_positive = int(np.sum(distances[pred_indices, gt_indices] <= tolerance_px))
    false_positive = len(pred_centroids) - true_positive
    false_negative = len(gt_centroids) - true_positive
    precision = true_positive / len(pred_centroids) if len(pred_centroids) else 0.0
    recall = true_positive / len(gt_centroids) if len(gt_centroids) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate_instance_labels(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    image_name: str = "",
) -> dict:
    if prediction.shape != ground_truth.shape:
        raise ValueError(
            f"Prediction and GT shapes differ: {prediction.shape} vs {ground_truth.shape}"
        )
    iou03 = greedy_instance_f1(prediction, ground_truth, 0.3)
    iou05 = greedy_instance_f1(prediction, ground_truth, 0.5)
    center = centroid_f1(prediction, ground_truth, 5.0)
    pred_areas = [region.area for region in regionprops(prediction)]
    gt_areas = [region.area for region in regionprops(ground_truth)]
    return {
        "filename": image_name,
        "n_pred": len(pred_areas),
        "n_gt": len(gt_areas),
        "binary_dice": binary_dice(prediction, ground_truth),
        "precision_iou_0.3": iou03["precision"],
        "recall_iou_0.3": iou03["recall"],
        "f1_iou_0.3": iou03["f1"],
        "precision_iou_0.5": iou05["precision"],
        "recall_iou_0.5": iou05["recall"],
        "f1_iou_0.5": iou05["f1"],
        "centroid_f1_5px": center["f1"],
        "pred_median_area_px": float(np.median(pred_areas)) if pred_areas else 0.0,
        "gt_median_area_px": float(np.median(gt_areas)) if gt_areas else 0.0,
    }
