"""Unified pycocotools evaluator, operating-point P/R/F1, class AP, and confusion matrix."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import CLASS_NAMES, IMG_HEIGHT, IMG_WIDTH, NUM_CLASSES


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N,4) and (M,4) boxes in [x1, y1, x2, y2] format."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)


def predictions_to_coco_dets(
    preds_by_stem: Dict[str, List[dict]],
    coco_gt_dict: dict,
    min_score: float = 0.0,
    max_det: Optional[int] = None,
) -> List[dict]:
    """Convert normalized xyxy prediction dicts to COCO absolute-pixel detections.

    Each item in preds_by_stem[stem] must contain:
      {"class": int, "x1": float, "y1": float, "x2": float, "y2": float, "score": float}
    """
    stem_to_meta = {Path(img["file_name"]).stem: img for img in coco_gt_dict["images"]}
    dets = []
    for stem, meta in stem_to_meta.items():
        w, h = float(meta["width"]), float(meta["height"])
        image_id = int(meta["id"])
        items = [p for p in preds_by_stem.get(stem, []) if float(p["score"]) >= min_score]
        items.sort(key=lambda p: float(p["score"]), reverse=True)
        if max_det is not None:
            items = items[:max_det]
        for p in items:
            x1 = float(np.clip(p["x1"], 0.0, 1.0)) * w
            y1 = float(np.clip(p["y1"], 0.0, 1.0)) * h
            x2 = float(np.clip(p["x2"], 0.0, 1.0)) * w
            y2 = float(np.clip(p["y2"], 0.0, 1.0)) * h
            bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
            if bw <= 0 or bh <= 0:
                continue
            dets.append(
                {
                    "image_id": image_id,
                    "category_id": int(p["class"]),
                    "bbox": [x1, y1, bw, bh],
                    "score": float(p["score"]),
                }
            )
    return dets


def evaluate_coco(
    coco_gt_path: str | Path,
    preds_by_stem: Dict[str, List[dict]],
    min_score: float = 0.0,
    max_det: int = 100,
) -> Dict[str, object]:
    """Run official pycocotools evaluation and return overall + per-class AP metrics."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with open(coco_gt_path, "r", encoding="utf-8") as f:
        gt_dict = json.load(f)

    dets = predictions_to_coco_dets(preds_by_stem, gt_dict, min_score=min_score, max_det=max_det)
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(coco_gt_path))
        if len(dets) == 0:
            return {
                "mAP50_95": 0.0,
                "mAP50": 0.0,
                "mAP75": 0.0,
                "mAP_small": -1.0,
                "mAP_medium": -1.0,
                "mAP_large": -1.0,
                "per_class_ap50_95": {str(c): 0.0 for c in range(NUM_CLASSES)},
                "per_class_ap50": {str(c): 0.0 for c in range(NUM_CLASSES)},
                "n_dets": 0,
            }
        coco_dt = coco_gt.loadRes(dets)
        ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
        ev.params.maxDets = [1, 10, max_det]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    precisions = ev.eval["precision"]  # shape: [T, R, K, A, M]
    per_class_ap = {}
    per_class_ap50 = {}
    for k_idx, cat_id in enumerate(ev.params.catIds):
        p_all = precisions[:, :, k_idx, 0, -1]
        p_all = p_all[p_all > -1]
        per_class_ap[str(int(cat_id))] = float(np.mean(p_all)) if p_all.size else 0.0
        p_50 = precisions[0, :, k_idx, 0, -1]
        p_50 = p_50[p_50 > -1]
        per_class_ap50[str(int(cat_id))] = float(np.mean(p_50)) if p_50.size else 0.0

    stats = ev.stats
    return {
        "mAP50_95": float(stats[0]),
        "mAP50": float(stats[1]),
        "mAP75": float(stats[2]),
        "mAP_small": float(stats[3]),
        "mAP_medium": float(stats[4]),
        "mAP_large": float(stats[5]),
        "AR100": float(stats[8]),
        "per_class_ap50_95": per_class_ap,
        "per_class_ap50": per_class_ap50,
        "n_dets": len(dets),
    }


def _coco_gt_by_stem(coco_gt_dict: dict) -> Dict[str, List[dict]]:
    id_to_stem = {img["id"]: Path(img["file_name"]).stem for img in coco_gt_dict["images"]}
    id_to_wh = {img["id"]: (float(img["width"]), float(img["height"])) for img in coco_gt_dict["images"]}
    gt_by_stem: Dict[str, List[dict]] = {s: [] for s in id_to_stem.values()}
    for ann in coco_gt_dict["annotations"]:
        img_id = ann["image_id"]
        w, h = id_to_wh[img_id]
        x, y, bw, bh = ann["bbox"]
        gt_by_stem[id_to_stem[img_id]].append(
            {
                "class": int(ann["category_id"]),
                "x1": x / w,
                "y1": y / h,
                "x2": (x + bw) / w,
                "y2": (y + bh) / h,
            }
        )
    return gt_by_stem


def compute_prf_and_confusion(
    coco_gt_path: str | Path,
    preds_by_stem: Dict[str, List[dict]],
    conf_thr: float = 0.25,
    iou_thr: float = 0.5,
) -> Dict[str, object]:
    """Greedy IoU>=iou_thr matching producing overall/per-class P/R/F1 & (K+1)x(K+1) confusion matrix.

    Rows = Ground Truth (0..3, 4=Background/FP), Cols = Predicted (0..3, 4=Background/FN).
    """
    with open(coco_gt_path, "r", encoding="utf-8") as f:
        gt_dict = json.load(f)
    gt_by_stem = _coco_gt_by_stem(gt_dict)

    cm = np.zeros((NUM_CLASSES + 1, NUM_CLASSES + 1), dtype=int)
    tp_class = np.zeros(NUM_CLASSES, dtype=int)
    fp_class = np.zeros(NUM_CLASSES, dtype=int)
    fn_class = np.zeros(NUM_CLASSES, dtype=int)

    for stem, gt_list in gt_by_stem.items():
        preds = [p for p in preds_by_stem.get(stem, []) if float(p["score"]) >= conf_thr]
        preds.sort(key=lambda p: float(p["score"]), reverse=True)

        gt_boxes = np.array([[g["x1"], g["y1"], g["x2"], g["y2"]] for g in gt_list], dtype=np.float32) if gt_list else np.zeros((0, 4))
        gt_cls = [int(g["class"]) for g in gt_list]
        matched_gt = set()

        for p in preds:
            pc = int(p["class"])
            pb = np.array([[p["x1"], p["y1"], p["x2"], p["y2"]]], dtype=np.float32)
            ious = compute_iou_matrix(pb, gt_boxes)[0] if len(gt_boxes) else np.zeros(0)
            best_gt = -1
            best_iou = iou_thr
            for gi in range(len(gt_boxes)):
                if gi in matched_gt:
                    continue
                if ious[gi] >= best_iou:
                    best_iou = float(ious[gi])
                    best_gt = gi
            if best_gt >= 0:
                matched_gt.add(best_gt)
                gc = gt_cls[best_gt]
                cm[gc, pc] += 1
                if gc == pc:
                    tp_class[pc] += 1
                else:
                    fp_class[pc] += 1
                    fn_class[gc] += 1
            else:
                cm[NUM_CLASSES, pc] += 1  # Background FP
                fp_class[pc] += 1

        for gi in range(len(gt_boxes)):
            if gi not in matched_gt:
                gc = gt_cls[gi]
                cm[gc, NUM_CLASSES] += 1  # Missed GT (FN)
                fn_class[gc] += 1

    tp, fp, fn = int(tp_class.sum()), int(fp_class.sum()), int(fn_class.sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)

    per_class = {}
    for c in range(NUM_CLASSES):
        cp = tp_class[c] / max(1, tp_class[c] + fp_class[c])
        cr = tp_class[c] / max(1, tp_class[c] + fn_class[c])
        cf1 = 2 * cp * cr / max(1e-9, cp + cr)
        per_class[CLASS_NAMES[c]] = {
            "precision": float(cp),
            "recall": float(cr),
            "f1": float(cf1),
            "tp": int(tp_class[c]),
            "fp": int(fp_class[c]),
            "fn": int(fn_class[c]),
        }

    return {
        "conf_thr": float(conf_thr),
        "iou_thr": float(iou_thr),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def find_optimal_conf_f1(
    coco_gt_path: str | Path,
    preds_by_stem: Dict[str, List[dict]],
    iou_thr: float = 0.5,
) -> Tuple[float, Dict[str, object]]:
    """Sweep confidence thresholds on OOF predictions to find best F1 operating point."""
    best_thr = 0.25
    best_res = compute_prf_and_confusion(coco_gt_path, preds_by_stem, conf_thr=0.25, iou_thr=iou_thr)
    for thr in np.linspace(0.05, 0.85, 33):
        res = compute_prf_and_confusion(coco_gt_path, preds_by_stem, conf_thr=float(thr), iou_thr=iou_thr)
        if res["f1"] > best_res["f1"]:
            best_thr = float(thr)
            best_res = res
    return best_thr, best_res


def paired_bootstrap_map(
    fold_scores_a: List[float],
    fold_scores_b: List[float],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Quick paired summary delta between two models evaluated on identical CV folds."""
    a = np.asarray(fold_scores_a, dtype=float)
    b = np.asarray(fold_scores_b, dtype=float)
    diff = b - a
    rng = np.random.RandomState(seed)
    means = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(diff), size=len(diff))
        means.append(float(np.mean(diff[idx])))
    means_arr = np.asarray(means)
    return {
        "mean_diff": float(np.mean(diff)),
        "std_diff": float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0,
        "ci95_low": float(np.percentile(means_arr, 2.5)),
        "ci95_high": float(np.percentile(means_arr, 97.5)),
        "p_b_gt_a": float(np.mean(means_arr > 0)),
    }
