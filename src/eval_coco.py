"""Unified pycocotools evaluator, operating-point P/R/F1, PR curves, confusion matrix,
and exact image-level paired bootstrap for COCO mAP@0.5:0.95.
"""

from __future__ import annotations

import contextlib
import io
import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import CLASS_NAMES, NUM_CLASSES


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


def _run_coco_eval(coco_gt_path: str | Path, preds_by_stem: Dict[str, List[dict]], min_score: float = 0.0, max_det: int = 100):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with open(coco_gt_path, "r", encoding="utf-8") as f:
        gt_dict = json.load(f)
    dets = predictions_to_coco_dets(preds_by_stem, gt_dict, min_score=min_score, max_det=max_det)
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(coco_gt_path))
        if len(dets) == 0:
            return coco_gt, None, 0
        coco_dt = coco_gt.loadRes(dets)
        ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
        ev.params.maxDets = [1, 10, max_det]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return coco_gt, ev, len(dets)


def evaluate_coco(
    coco_gt_path: str | Path,
    preds_by_stem: Dict[str, List[dict]],
    min_score: float = 0.0,
    max_det: int = 100,
) -> Dict[str, object]:
    """Run official pycocotools evaluation and return overall + per-class AP metrics."""
    _, ev, n_dets = _run_coco_eval(coco_gt_path, preds_by_stem, min_score=min_score, max_det=max_det)
    if ev is None:
        return {
            "mAP50_95": 0.0,
            "mAP50": 0.0,
            "mAP75": 0.0,
            "mAP_small": -1.0,
            "mAP_medium": -1.0,
            "mAP_large": -1.0,
            "AR100": 0.0,
            "per_class_ap50_95": {str(c): 0.0 for c in range(NUM_CLASSES)},
            "per_class_ap50": {str(c): 0.0 for c in range(NUM_CLASSES)},
            "per_class_ap75": {str(c): 0.0 for c in range(NUM_CLASSES)},
            "n_dets": 0,
        }

    precisions = ev.eval["precision"]  # shape: [T, R, K, A, M]
    iou_thrs = list(np.round(ev.params.iouThrs, 2))
    idx_75 = iou_thrs.index(0.75) if 0.75 in iou_thrs else 5
    per_class_ap, per_class_ap50, per_class_ap75 = {}, {}, {}
    for k_idx, cat_id in enumerate(ev.params.catIds):
        p_all = precisions[:, :, k_idx, 0, -1]
        p_all = p_all[p_all > -1]
        per_class_ap[str(int(cat_id))] = float(np.mean(p_all)) if p_all.size else 0.0
        p_50 = precisions[0, :, k_idx, 0, -1]
        p_50 = p_50[p_50 > -1]
        per_class_ap50[str(int(cat_id))] = float(np.mean(p_50)) if p_50.size else 0.0
        p_75 = precisions[idx_75, :, k_idx, 0, -1]
        p_75 = p_75[p_75 > -1]
        per_class_ap75[str(int(cat_id))] = float(np.mean(p_75)) if p_75.size else 0.0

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
        "per_class_ap75": per_class_ap75,
        "n_dets": n_dets,
    }


def extract_pr_curves(
    coco_gt_path: str | Path,
    preds_by_stem: Dict[str, List[dict]],
    max_det: int = 100,
) -> Dict[str, object]:
    """Extract 101-point COCO precision-recall curves per class at IoU=0.50 and IoU=0.75."""
    _, ev, _ = _run_coco_eval(coco_gt_path, preds_by_stem, min_score=0.0, max_det=max_det)
    rec = [float(x) for x in np.linspace(0.0, 1.0, 101)]
    if ev is None:
        return {"recall": rec, "iou50": {}, "iou75": {}}
    precisions = ev.eval["precision"]
    iou_thrs = list(np.round(ev.params.iouThrs, 2))
    idx_75 = iou_thrs.index(0.75) if 0.75 in iou_thrs else 5
    iou50, iou75 = {}, {}
    for k_idx, cat_id in enumerate(ev.params.catIds):
        iou50[str(int(cat_id))] = [float(x) for x in precisions[0, :, k_idx, 0, -1]]
        iou75[str(int(cat_id))] = [float(x) for x in precisions[idx_75, :, k_idx, 0, -1]]
    return {"recall": rec, "iou50": iou50, "iou75": iou75}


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
    """Greedy IoU>=iou_thr matching producing overall/per-class P/R/F1 & (K+1)x(K+1) confusion matrix."""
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

        gt_boxes = (
            np.array([[g["x1"], g["y1"], g["x2"], g["y2"]] for g in gt_list], dtype=np.float32)
            if gt_list
            else np.zeros((0, 4), dtype=np.float32)
        )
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
                cm[NUM_CLASSES, pc] += 1
                fp_class[pc] += 1

        for gi in range(len(gt_boxes)):
            if gi not in matched_gt:
                gc = gt_cls[gi]
                cm[gc, NUM_CLASSES] += 1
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
            "class_id": c,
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


# ---------------------------------------------------------------------------
# Fast exact image-level paired bootstrap for COCO mAP@0.5:0.95
# ---------------------------------------------------------------------------

def build_sorted_cat_tables_from_eval(ev, max_det: int = 100) -> List[dict]:
    """Extract per-category pre-matched, score-sorted tables from a COCOeval instance.

    Filters strictly to areaRng='all' (areaRng[0] == [0, 1e10]) and maxDet=max_det.
    Handles images with zero detections or zero ground truth for any category.
    """
    img_ids = list(ev.params.imgIds)
    cat_ids = list(ev.params.catIds)
    n_imgs = len(img_ids)
    id_to_pos = {iid: pos for pos, iid in enumerate(img_ids)}
    n_iou = len(ev.params.iouThrs)
    n_areas = len(ev.params.areaRng)
    all_area_rng = tuple(ev.params.areaRng[0])

    # COCOeval.evalImgs layout: cat_idx * (n_areas * n_imgs) + area_idx * n_imgs + img_idx
    tables: List[dict] = []
    for k_idx, cat_id in enumerate(cat_ids):
        n_gt = np.zeros(n_imgs, dtype=np.float64)
        scores_parts: List[np.ndarray] = []
        img_pos_parts: List[np.ndarray] = []
        tp_parts: List[np.ndarray] = []
        fp_parts: List[np.ndarray] = []

        base = k_idx * n_areas * n_imgs  # area_idx == 0 is 'all'
        for i_idx in range(n_imgs):
            entry = ev.evalImgs[base + i_idx]
            if entry is None:
                continue
            if tuple(entry["aRng"]) != all_area_rng:
                continue
            pos = id_to_pos[entry["image_id"]]
            gt_ign = np.asarray(entry["gtIgnore"], dtype=bool)
            n_gt[pos] = float(np.sum(~gt_ign))

            dt_scores = np.asarray(entry["dtScores"], dtype=np.float64)
            if dt_scores.size == 0:
                continue
            # Truncate to max_det (COCOeval orders dtScores descending per image)
            if dt_scores.size > max_det:
                dt_scores = dt_scores[:max_det]
            n_d = dt_scores.size
            dt_matches = np.asarray(entry["dtMatches"], dtype=np.float64)[:, :n_d]
            dt_ignore = np.asarray(entry["dtIgnore"], dtype=bool)[:, :n_d]

            valid = ~dt_ignore
            tp = (dt_matches > 0) & valid
            fp = (dt_matches == 0) & valid

            scores_parts.append(dt_scores)
            img_pos_parts.append(np.full(n_d, pos, dtype=np.int32))
            tp_parts.append(tp.astype(np.float64))
            fp_parts.append(fp.astype(np.float64))

        if scores_parts:
            scores = np.concatenate(scores_parts)
            img_pos = np.concatenate(img_pos_parts)
            tp_mat = np.concatenate(tp_parts, axis=1)  # (T, D)
            fp_mat = np.concatenate(fp_parts, axis=1)  # (T, D)
            order = np.argsort(-scores, kind="mergesort")
            img_pos = img_pos[order]
            tp_mat = tp_mat[:, order]
            fp_mat = fp_mat[:, order]
        else:
            img_pos = np.zeros((0,), dtype=np.int32)
            tp_mat = np.zeros((n_iou, 0), dtype=np.float64)
            fp_mat = np.zeros((n_iou, 0), dtype=np.float64)

        tables.append(
            {
                "cat_id": int(cat_id),
                "n_gt": n_gt,
                "img_pos": img_pos,
                "tp": tp_mat,  # (T, D)
                "fp": fp_mat,  # (T, D)
                "n_iou": n_iou,
            }
        )
    return tables


def compute_coco_ap_from_sorted(cat_tables: Sequence[dict], img_weights: np.ndarray) -> float:
    """Compute exact 101-point COCO mAP@0.5:0.95 from pre-matched sorted tables & image weights."""
    rec_thrs = np.linspace(0.0, 1.0, 101)
    eps = np.finfo(float).eps
    per_cat_aps: List[float] = []

    for tbl in cat_tables:
        tot_gt = float(np.dot(tbl["n_gt"], img_weights))
        if tot_gt <= 0.0:
            continue
        n_iou = int(tbl["n_iou"])
        img_pos = tbl["img_pos"]
        if img_pos.size == 0:
            per_cat_aps.append(0.0)
            continue

        dw = img_weights[img_pos]  # (D,)
        tp_cum = np.cumsum(tbl["tp"] * dw[None, :], axis=1)
        fp_cum = np.cumsum(tbl["fp"] * dw[None, :], axis=1)
        rc = tp_cum / tot_gt
        pr = tp_cum / (tp_cum + fp_cum + eps)

        # Monotonic precision envelope (right-to-left cumulative max)
        pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]

        t_aps = np.zeros(n_iou, dtype=np.float64)
        for t in range(n_iou):
            inds = np.searchsorted(rc[t], rec_thrs, side="left")
            valid_inds = inds < pr.shape[1]
            q = np.zeros(101, dtype=np.float64)
            q[valid_inds] = pr[t, inds[valid_inds]]
            t_aps[t] = float(q.mean())
        per_cat_aps.append(float(t_aps.mean()))

    return float(np.mean(per_cat_aps)) if per_cat_aps else 0.0


def _fallback_pycocotools_bootstrap(
    coco_gt_dict: dict,
    preds_a: Dict[str, List[dict]],
    preds_b: Dict[str, List[dict]],
    n_boot: int,
    seed: int,
    max_det: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact fallback resampling COCO image IDs and calling pycocotools per replicate."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images = coco_gt_dict["images"]
    n_imgs = len(images)
    anns_by_img: Dict[int, List[dict]] = {im["id"]: [] for im in images}
    for a in coco_gt_dict["annotations"]:
        anns_by_img[a["image_id"]].append(a)
    stem_by_id = {im["id"]: Path(im["file_name"]).stem for im in images}

    def _eval_sample(sample_indices: np.ndarray, preds: Dict[str, List[dict]]) -> float:
        new_imgs, new_anns, new_dets = [], [], []
        ann_id = 1
        for new_id, idx in enumerate(sample_indices, start=1):
            im = images[int(idx)]
            orig_id = im["id"]
            stem = stem_by_id[orig_id]
            w, h = float(im["width"]), float(im["height"])
            new_im = dict(im)
            new_im["id"] = new_id
            new_imgs.append(new_im)
            for a in anns_by_img[orig_id]:
                na = dict(a)
                na["id"] = ann_id
                na["image_id"] = new_id
                new_anns.append(na)
                ann_id += 1
            items = sorted(preds.get(stem, []), key=lambda p: float(p["score"]), reverse=True)[:max_det]
            for p in items:
                x1 = float(np.clip(p["x1"], 0.0, 1.0)) * w
                y1 = float(np.clip(p["y1"], 0.0, 1.0)) * h
                x2 = float(np.clip(p["x2"], 0.0, 1.0)) * w
                y2 = float(np.clip(p["y2"], 0.0, 1.0)) * h
                if x2 > x1 and y2 > y1:
                    new_dets.append(
                        {"image_id": new_id, "category_id": int(p["class"]), "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(p["score"])}
                    )
        with contextlib.redirect_stdout(io.StringIO()):
            cgt = COCO()
            cgt.dataset = {"images": new_imgs, "annotations": new_anns, "categories": coco_gt_dict["categories"]}
            cgt.createIndex()
            if not new_dets:
                return 0.0
            cdt = cgt.loadRes(new_dets)
            ev = COCOeval(cgt, cdt, iouType="bbox")
            ev.params.maxDets = [1, 10, max_det]
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        return float(ev.stats[0])

    rng = np.random.RandomState(seed)
    boot_a = np.zeros(n_boot, dtype=np.float64)
    boot_b = np.zeros(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_idx = rng.randint(0, n_imgs, size=n_imgs)
        boot_a[b] = _eval_sample(s_idx, preds_a)
        boot_b[b] = _eval_sample(s_idx, preds_b)
    return boot_a, boot_b


def paired_bootstrap_map_images(
    coco_gt_path: str | Path,
    preds_a: Dict[str, List[dict]],
    preds_b: Dict[str, List[dict]],
    n_boot: int = 1000,
    seed: int = 42,
    max_det: int = 100,
    tol: float = 1e-4,
    fallback_n_boot: int = 200,
) -> Dict[str, object]:
    """Image-level paired bootstrap for ΔmAP@0.5:0.95 (B - A) over pooled OOF images.

    Self-checks the fast pre-matched evaluator against official pycocotools on the
    real data (unit weights); falls back automatically if |diff| >= tol.
    """
    t0 = time.perf_counter()
    with open(coco_gt_path, "r", encoding="utf-8") as f:
        coco_gt_dict = json.load(f)

    _, ev_a, _ = _run_coco_eval(coco_gt_path, preds_a, min_score=0.0, max_det=max_det)
    _, ev_b, _ = _run_coco_eval(coco_gt_path, preds_b, min_score=0.0, max_det=max_det)
    map_a = float(ev_a.stats[0]) if ev_a is not None else 0.0
    map_b = float(ev_b.stats[0]) if ev_b is not None else 0.0

    n_imgs = len(coco_gt_dict["images"])
    ones = np.ones(n_imgs, dtype=np.float64)

    use_fast = ev_a is not None and ev_b is not None
    diff_chk_a = 0.0
    diff_chk_b = 0.0
    tables_a = tables_b = None

    if use_fast:
        tables_a = build_sorted_cat_tables_from_eval(ev_a, max_det=max_det)
        tables_b = build_sorted_cat_tables_from_eval(ev_b, max_det=max_det)
        fast_a = compute_coco_ap_from_sorted(tables_a, ones)
        fast_b = compute_coco_ap_from_sorted(tables_b, ones)
        diff_chk_a = abs(fast_a - map_a)
        diff_chk_b = abs(fast_b - map_b)
        if diff_chk_a >= tol or diff_chk_b >= tol:
            warnings.warn(
                f"Fast bootstrap self-check failed (diff_a={diff_chk_a:.2e}, diff_b={diff_chk_b:.2e} >= {tol}); "
                f"falling back to pycocotools recomputation with n_boot={fallback_n_boot}."
            )
            use_fast = False

    if use_fast and tables_a is not None and tables_b is not None:
        rng = np.random.RandomState(seed)
        boot_a = np.zeros(n_boot, dtype=np.float64)
        boot_b = np.zeros(n_boot, dtype=np.float64)
        for b in range(n_boot):
            idx = rng.randint(0, n_imgs, size=n_imgs)
            w = np.bincount(idx, minlength=n_imgs).astype(np.float64)
            boot_a[b] = compute_coco_ap_from_sorted(tables_a, w)
            boot_b[b] = compute_coco_ap_from_sorted(tables_b, w)
        method = "fast_prematched"
        actual_boot = n_boot
    else:
        actual_boot = fallback_n_boot
        boot_a, boot_b = _fallback_pycocotools_bootstrap(
            coco_gt_dict, preds_a, preds_b, n_boot=actual_boot, seed=seed, max_det=max_det
        )
        method = "pycocotools_fallback"

    diffs = boot_b - boot_a
    elapsed = time.perf_counter() - t0
    return {
        "map_a": map_a,
        "map_b": map_b,
        "mean_diff": float(np.mean(diffs)),
        "std_diff": float(np.std(diffs, ddof=1)) if actual_boot > 1 else 0.0,
        "ci95_low": float(np.percentile(diffs, 2.5)),
        "ci95_high": float(np.percentile(diffs, 97.5)),
        "p_b_gt_a": float(np.mean(diffs > 0.0)),
        "n_boot": int(actual_boot),
        "n_images": int(n_imgs),
        "elapsed_sec": round(float(elapsed), 3),
        "self_check_diff_a": float(diff_chk_a),
        "self_check_diff_b": float(diff_chk_b),
        "method": method,
    }


def paired_bootstrap_map(
    fold_scores_a: List[float],
    fold_scores_b: List[float],
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Legacy fold-level bootstrap kept for compatibility; use paired_bootstrap_map_images instead."""
    a = np.asarray(fold_scores_a, dtype=float)
    b = np.asarray(fold_scores_b, dtype=float)
    diff = b - a
    rng = np.random.RandomState(seed)
    means = np.array([float(np.mean(diff[rng.randint(0, len(diff), size=len(diff))])) for _ in range(n_boot)])
    return {
        "mean_diff": float(np.mean(diff)),
        "std_diff": float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0,
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
        "p_b_gt_a": float(np.mean(means > 0)),
    }
