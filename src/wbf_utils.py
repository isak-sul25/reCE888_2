"""Weighted Boxes Fusion (WBF) ensembling and nested OOF hyperparameter tuning."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .eval_coco import evaluate_coco


def fuse_predictions_wbf(
    model_preds_list: Sequence[Dict[str, List[dict]]],
    stems: Sequence[str],
    weights: Optional[Sequence[float]] = None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.01,
    conf_type: str = "avg",
    max_det: int = 100,
) -> Dict[str, List[dict]]:
    """Apply Weighted Boxes Fusion across multiple models/folds for every image stem."""
    from ensemble_boxes import weighted_boxes_fusion

    n_models = len(model_preds_list)
    if weights is None:
        weights = [1.0] * n_models
    fused_all: Dict[str, List[dict]] = {}

    for stem in stems:
        boxes_list = []
        scores_list = []
        labels_list = []
        for mp in model_preds_list:
            items = [p for p in mp.get(stem, []) if float(p["score"]) >= skip_box_thr]
            b_arr, s_arr, l_arr = [], [], []
            for p in items:
                x1 = float(np.clip(p["x1"], 0.0, 1.0))
                y1 = float(np.clip(p["y1"], 0.0, 1.0))
                x2 = float(np.clip(p["x2"], 0.0, 1.0))
                y2 = float(np.clip(p["y2"], 0.0, 1.0))
                if x2 <= x1 or y2 <= y1:
                    continue
                b_arr.append([x1, y1, x2, y2])
                s_arr.append(float(np.clip(p["score"], 0.0, 1.0)))
                l_arr.append(int(p["class"]))
            boxes_list.append(b_arr)
            scores_list.append(s_arr)
            labels_list.append(l_arr)

        if all(len(b) == 0 for b in boxes_list):
            fused_all[stem] = []
            continue

        boxes, scores, labels = weighted_boxes_fusion(
            boxes_list,
            scores_list,
            labels_list,
            weights=list(weights),
            iou_thr=iou_thr,
            skip_box_thr=skip_box_thr,
            conf_type=conf_type,
        )
        items = [
            {
                "class": int(round(float(lbl))),
                "x1": float(np.clip(box[0], 0.0, 1.0)),
                "y1": float(np.clip(box[1], 0.0, 1.0)),
                "x2": float(np.clip(box[2], 0.0, 1.0)),
                "y2": float(np.clip(box[3], 0.0, 1.0)),
                "score": float(np.clip(sc, 0.0, 1.0)),
            }
            for box, sc, lbl in zip(boxes, scores, labels)
            if box[2] > box[0] and box[3] > box[1]
        ]
        items.sort(key=lambda d: d["score"], reverse=True)
        fused_all[stem] = items[:max_det]

    return fused_all


def tune_wbf_on_oof(
    coco_gt_path: str,
    model_preds_list: Sequence[Dict[str, List[dict]]],
    stems: Sequence[str],
    iou_grid: Sequence[float] = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70),
    skip_grid: Sequence[float] = (0.001, 0.01, 0.05),
    conf_types: Sequence[str] = ("avg", "box_and_model_avg"),
    weights: Optional[Sequence[float]] = None,
) -> Tuple[dict, List[dict]]:
    """Grid-search WBF hyperparameters directly against unified pycocotools mAP@0.5:0.95."""
    trials = []
    best_cfg = None
    best_map = -1.0

    for iou_thr in iou_grid:
        for skip_thr in skip_grid:
            for ctype in conf_types:
                fused = fuse_predictions_wbf(
                    model_preds_list,
                    stems,
                    weights=weights,
                    iou_thr=iou_thr,
                    skip_box_thr=skip_thr,
                    conf_type=ctype,
                )
                metrics = evaluate_coco(coco_gt_path, fused, min_score=0.0, max_det=100)
                rec = {
                    "iou_thr": float(iou_thr),
                    "skip_box_thr": float(skip_thr),
                    "conf_type": ctype,
                    "weights": list(weights) if weights is not None else [1.0] * len(model_preds_list),
                    "mAP50_95": metrics["mAP50_95"],
                    "mAP50": metrics["mAP50"],
                    "mAP75": metrics["mAP75"],
                }
                trials.append(rec)
                if metrics["mAP50_95"] > best_map:
                    best_map = metrics["mAP50_95"]
                    best_cfg = rec
    return best_cfg, trials
