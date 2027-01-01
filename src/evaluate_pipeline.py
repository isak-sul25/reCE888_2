"""Unified pycocotools evaluation, nested WBF, image-level paired bootstrap, deep logs & figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageDraw

from . import CLASS_NAMES, NUM_CLASSES
from .data_utils import get_dataset_paths, load_train_labels, load_yaml
from .eval_coco import (
    compute_iou_matrix,
    compute_prf_and_confusion,
    evaluate_coco,
    extract_pr_curves,
    find_optimal_conf_f1,
    paired_bootstrap_map_images,
)
from .io_utils import atomic_write_json, read_json_or_gz
from .wbf_utils import fuse_predictions_wbf


def _subset_coco_gt(all_gt_dict: dict, keep_stems: set, out_path: Path) -> Path:
    keep_ids = {im["id"] for im in all_gt_dict["images"] if Path(im["file_name"]).stem in keep_stems}
    sub = {
        "images": [im for im in all_gt_dict["images"] if im["id"] in keep_ids],
        "annotations": [a for a in all_gt_dict["annotations"] if a["image_id"] in keep_ids],
        "categories": all_gt_dict["categories"],
    }
    atomic_write_json(out_path, sub, indent=None)
    return out_path


def _per_image_errors(model_id: str, folds_df: pd.DataFrame, labels_by_stem: dict, preds: dict, conf_thr: float, iou_thr: float = 0.5) -> List[dict]:
    rows = []
    for _, r in folds_df.iterrows():
        s = str(r["image_id"])
        if s not in preds:
            continue
        gts = labels_by_stem.get(s, [])
        gb = np.array(
            [
                [
                    np.clip(float(b["x_center"]) - float(b["width"]) / 2, 0, 1),
                    np.clip(float(b["y_center"]) - float(b["height"]) / 2, 0, 1),
                    np.clip(float(b["x_center"]) + float(b["width"]) / 2, 0, 1),
                    np.clip(float(b["y_center"]) + float(b["height"]) / 2, 0, 1),
                ]
                for b in gts
            ],
            dtype=np.float32,
        ) if gts else np.zeros((0, 4), dtype=np.float32)
        gcls = [int(b["class"]) for b in gts]
        max_gt_iou = 0.0
        if len(gb) >= 2:
            gm = compute_iou_matrix(gb, gb)
            np.fill_diagonal(gm, 0.0)
            max_gt_iou = float(gm.max())
        min_area = float(min((float(b["width"]) * float(b["height"]) for b in gts), default=0.0))

        pr = sorted([p for p in preds.get(s, []) if float(p["score"]) >= conf_thr], key=lambda x: float(x["score"]), reverse=True)
        matched, tp, fp_bg, fp_cls, sc_conf = set(), 0, 0, 0, 0
        tp_ious = []
        for p in pr:
            pb = np.array([[p["x1"], p["y1"], p["x2"], p["y2"]]], dtype=np.float32)
            ious = compute_iou_matrix(pb, gb)[0] if len(gb) else np.zeros(0)
            best_g, best_i = -1, iou_thr
            for gi in range(len(gb)):
                if gi not in matched and ious[gi] >= best_i:
                    best_i, best_g = float(ious[gi]), gi
            if best_g >= 0:
                matched.add(best_g)
                if int(p["class"]) == gcls[best_g]:
                    tp += 1
                    tp_ious.append(best_i)
                else:
                    fp_cls += 1
                    if {int(p["class"]), gcls[best_g]} == {2, 3}:
                        sc_conf = 1
            else:
                fp_bg += 1
        rows.append(
            {
                "model_id": model_id,
                "image_id": s,
                "fold": int(r["fold"]),
                "domain": str(r["domain"]),
                "n_boxes": int(r["n_boxes"]),
                "max_gt_iou": round(max_gt_iou, 4),
                "min_box_area": round(min_area, 5),
                "n_gt": len(gts),
                "n_tp": tp,
                "n_fp_bg": fp_bg,
                "n_fp_cls": fp_cls,
                "n_fn": len(gts) - len(matched),
                "mean_tp_iou": round(float(np.mean(tp_ious)), 4) if tp_ious else 0.0,
                "has_scissor_confusion": sc_conf,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all OOF models, run nested WBF & image-level paired bootstrap.")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--selection-rule", default="configs/selection_rule.yaml")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--n-boot", type=int, default=None)
    args = parser.parse_args()

    ds_cfg = load_yaml(args.dataset_config)
    rule_cfg = load_yaml(args.selection_rule)
    paths = get_dataset_paths(ds_cfg)
    work_dir = Path(args.work_dir)
    oof_dir = work_dir / "oof_preds"
    coco_dir = work_dir / "coco_gt"
    metrics_dir = work_dir / "metrics"
    fig_dir = work_dir / "figures"
    for d in (metrics_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    n_boot = int(args.n_boot if args.n_boot is not None else rule_cfg["bootstrap"]["n_boot"])
    boot_tol = float(rule_cfg["bootstrap"].get("self_check_tol", 1e-4))
    boot_fb = int(rule_cfg["bootstrap"].get("fallback_n_boot", 200))
    boot_seed = int(rule_cfg["bootstrap"].get("seed", 42))

    folds_df = pd.read_csv(metrics_dir / "folds.csv")
    labels_by_stem = load_train_labels(paths["train_labels"])
    train_stems = sorted(folds_df["image_id"].astype(str).tolist())
    all_gt_path = coco_dir / "instances_all_train.json"
    all_gt_dict = read_json_or_gz(all_gt_path)

    oof_files: Dict[str, Dict[int, Path]] = {}
    for p in sorted(oof_dir.glob("oof_*.json")):
        parts = p.stem[len("oof_") :].rsplit("_fold", 1)
        if len(parts) == 2 and parts[1].isdigit():
            oof_files.setdefault(parts[0], {})[int(parts[1])] = p
    if not oof_files:
        raise FileNotFoundError(f"No OOF prediction files found in {oof_dir}")

    summary_rows, fold_rows, pc_ap_rows, pc_prf_rows, err_rows = [], [], [], [], []
    cms_all, oof_pooled = {}, {}

    for m in sorted(oof_files.keys()):
        pooled: Dict[str, List[dict]] = {}
        fm = []
        for f in sorted(oof_files[m].keys()):
            d = read_json_or_gz(oof_files[m][f])
            pooled.update(d)
            r = evaluate_coco(coco_dir / f"instances_val_fold{f}.json", d)
            r["fold"] = f
            fm.append(r)
            fold_rows.append(
                {
                    "model_id": m,
                    "fold": f,
                    "mAP50_95": r["mAP50_95"],
                    "mAP50": r["mAP50"],
                    "mAP75": r["mAP75"],
                    "mAP_small": r.get("mAP_small", -1.0),
                    "mAP_medium": r.get("mAP_medium", -1.0),
                    "mAP_large": r.get("mAP_large", -1.0),
                    "AR100": r.get("AR100", 0.0),
                }
            )
        oof_pooled[m] = pooled

        if len(pooled) == len(train_stems):
            eval_gt = all_gt_path
            tmp_gt = None
        else:
            tmp_gt = coco_dir / f"_tmp_all_{m}.json"
            eval_gt = _subset_coco_gt(all_gt_dict, set(pooled.keys()), tmp_gt)

        ov = evaluate_coco(eval_gt, pooled)
        opt_thr, prf = find_optimal_conf_f1(eval_gt, pooled)
        cms_all[m] = {"opt_conf_f1": opt_thr, "confusion_matrix": prf["confusion_matrix"]}
        err_rows.extend(_per_image_errors(m, folds_df, labels_by_stem, pooled, conf_thr=opt_thr))

        m95 = [r["mAP50_95"] for r in fm]
        m50 = [r["mAP50"] for r in fm]
        summary_rows.append(
            {
                "model_id": m,
                "n_folds": len(fm),
                "n_images": len(pooled),
                "mAP50_95_mean": float(np.mean(m95)),
                "mAP50_95_std": float(np.std(m95, ddof=1)) if len(m95) > 1 else 0.0,
                "mAP50_mean": float(np.mean(m50)),
                "mAP50_std": float(np.std(m50, ddof=1)) if len(m50) > 1 else 0.0,
                "mAP50_95_oof": ov["mAP50_95"],
                "mAP50_oof": ov["mAP50"],
                "mAP75_oof": ov["mAP75"],
                "AR100_oof": ov.get("AR100", 0.0),
                "precision": prf["precision"],
                "recall": prf["recall"],
                "f1": prf["f1"],
                "opt_conf_f1": opt_thr,
            }
        )
        for c in range(NUM_CLASSES):
            pc_ap_rows.append(
                {
                    "model_id": m,
                    "class_id": c,
                    "class_name": CLASS_NAMES[c],
                    "AP50_95": ov["per_class_ap50_95"].get(str(c), 0.0),
                    "AP50": ov["per_class_ap50"].get(str(c), 0.0),
                    "AP75": ov["per_class_ap75"].get(str(c), 0.0),
                }
            )
            cp = prf["per_class"][CLASS_NAMES[c]]
            pc_prf_rows.append({"model_id": m, "class_id": c, "class_name": CLASS_NAMES[c], **cp})
        if tmp_gt is not None:
            tmp_gt.unlink(missing_ok=True)

    summary_single_df = pd.DataFrame(summary_rows).sort_values("mAP50_95_oof", ascending=False).reset_index(drop=True)
    summary_df = summary_single_df.copy()

    # Efficiency summary
    eff_rows = [read_json_or_gz(p) for p in sorted(metrics_dir.glob("efficiency_*.json"))]
    if eff_rows:
        pd.DataFrame(eff_rows).to_csv(metrics_dir / "model_efficiency.csv", index=False)

    # WBF ablation + nested 5-fold OOF WBF
    full_models = [m for m in summary_df["model_id"].tolist() if len(oof_pooled[m]) == len(train_stems)]
    best_wbf, wbf_preds_nested = None, None
    if len(full_models) >= 2:
        cands = {"top2_equal": (full_models[:2], [1.0, 1.0])}
        if len(full_models) >= 3:
            cands["top3_equal"] = (full_models[:3], [1.0, 1.0, 1.0])
        cands["all_weighted"] = (full_models, [float(len(full_models) - i) for i in range(len(full_models))])

        # Cap per-image boxes at 50 for fast grid search
        pruned = {
            m: {s: sorted(v, key=lambda d: d["score"], reverse=True)[:50] for s, v in oof_pooled[m].items()}
            for m in full_models
        }
        wbf_trials = []
        for cname, (ml, wl) in cands.items():
            for iou_thr in (0.50, 0.55, 0.60, 0.65):
                for skip_thr in (0.005, 0.01):
                    for ctype in ("avg", "box_and_model_avg"):
                        fused = fuse_predictions_wbf([pruned[m] for m in ml], train_stems, weights=wl, iou_thr=iou_thr, skip_box_thr=skip_thr, conf_type=ctype)
                        ev = evaluate_coco(all_gt_path, fused)
                        rec = {
                            "combo": cname,
                            "models": ml,
                            "weights": wl,
                            "iou_thr": iou_thr,
                            "skip_box_thr": skip_thr,
                            "conf_type": ctype,
                            "mAP50_95": ev["mAP50_95"],
                            "mAP50": ev["mAP50"],
                            "mAP75": ev["mAP75"],
                        }
                        wbf_trials.append(rec)
                        if best_wbf is None or rec["mAP50_95"] > best_wbf["mAP50_95"]:
                            best_wbf = rec
        wbf_df = pd.DataFrame(wbf_trials).sort_values("mAP50_95", ascending=False)
        wbf_df.to_csv(metrics_dir / "wbf_ablation.csv", index=False)

        # Nested 5-fold OOF evaluation for top candidate models
        nested_rows, wbf_preds_nested = [], {}
        top_cfgs = wbf_df.head(6).to_dict(orient="records")
        for f in range(int(ds_cfg["project"]["n_folds"])):
            tr_st = folds_df.loc[folds_df["fold"] != f, "image_id"].astype(str).tolist()
            va_st = folds_df.loc[folds_df["fold"] == f, "image_id"].astype(str).tolist()
            tr_gt_p = _subset_coco_gt(all_gt_dict, set(tr_st), coco_dir / f"_tmp_n_tr_{f}.json")
            va_gt_p = coco_dir / f"instances_val_fold{f}.json"
            best_c, best_tr_sc = None, -1.0
            for c in top_cfgs:
                fu = fuse_predictions_wbf([pruned[m] for m in c["models"]], tr_st, weights=c["weights"], iou_thr=c["iou_thr"], skip_box_thr=c["skip_box_thr"], conf_type=c["conf_type"])
                sc = evaluate_coco(tr_gt_p, fu)["mAP50_95"]
                if sc > best_tr_sc:
                    best_tr_sc, best_c = sc, c
            tr_gt_p.unlink(missing_ok=True)
            fu_va = fuse_predictions_wbf([oof_pooled[m] for m in best_c["models"]], va_st, weights=best_c["weights"], iou_thr=best_c["iou_thr"], skip_box_thr=best_c["skip_box_thr"], conf_type=best_c["conf_type"])
            va_ev = evaluate_coco(va_gt_p, fu_va)
            wbf_preds_nested.update(fu_va)
            nested_rows.append({"fold": f, "chosen_combo": best_c["combo"], "iou_thr": best_c["iou_thr"], "skip_box_thr": best_c["skip_box_thr"], "conf_type": best_c["conf_type"], "val_mAP50_95": va_ev["mAP50_95"], "val_mAP50": va_ev["mAP50"]})
        pd.DataFrame(nested_rows).to_csv(metrics_dir / "wbf_nested_oof.csv", index=False)

    # Pre-registered selection rule + image-level paired bootstrap
    yolo_cands = [m for m in summary_df["model_id"].tolist() if m in rule_cfg["submission_and_gradcam_rule"]["yolo_candidates"]]
    non_yolo_cands = [m for m in summary_df["model_id"].tolist() if m in rule_cfg["submission_and_gradcam_rule"]["non_yolo_candidates"]]
    best_yolo_id = yolo_cands[0] if yolo_cands else summary_df.iloc[0]["model_id"]
    best_single_id = summary_df.iloc[0]["model_id"]

    boot_rows = []
    if "m0_yolo11s_baseline" in oof_pooled and len(oof_pooled["m0_yolo11s_baseline"]) == len(train_stems):
        for m in full_models:
            if m == "m0_yolo11s_baseline":
                continue
            br = paired_bootstrap_map_images(all_gt_path, oof_pooled["m0_yolo11s_baseline"], oof_pooled[m], n_boot=n_boot, seed=boot_seed, tol=boot_tol, fallback_n_boot=boot_fb)
            boot_rows.append({"comparison": f"{m} vs m0_yolo11s_baseline", **br})

    selected_single_id = best_yolo_id
    if best_yolo_id in full_models:
        for m in non_yolo_cands:
            if m not in full_models:
                continue
            br = paired_bootstrap_map_images(all_gt_path, oof_pooled[best_yolo_id], oof_pooled[m], n_boot=n_boot, seed=boot_seed, tol=boot_tol, fallback_n_boot=boot_fb)
            boot_rows.append({"comparison": f"{m} vs {best_yolo_id} (rule_check)", **br})
            if br["ci95_low"] > 0.0 and float(summary_df.loc[summary_df["model_id"] == m, "mAP50_95_oof"].iloc[0]) > float(summary_df.loc[summary_df["model_id"] == selected_single_id, "mAP50_95_oof"].iloc[0]):
                selected_single_id = m

    adopt_wbf = False
    nested_wbf_ev = None
    if wbf_preds_nested is not None and selected_single_id in full_models:
        nested_wbf_ev = evaluate_coco(all_gt_path, wbf_preds_nested)
        thr_wbf, prf_wbf = find_optimal_conf_f1(all_gt_path, wbf_preds_nested)
        cms_all["m5_wbf_nested"] = {"opt_conf_f1": thr_wbf, "confusion_matrix": prf_wbf["confusion_matrix"]}
        m95_w = [r["val_mAP50_95"] for r in nested_rows]
        m50_w = [r["val_mAP50"] for r in nested_rows]
        summary_df = pd.concat([
            summary_df,
            pd.DataFrame([{
                "model_id": "m5_wbf_nested",
                "n_folds": len(nested_rows),
                "n_images": len(wbf_preds_nested),
                "mAP50_95_mean": float(np.mean(m95_w)),
                "mAP50_95_std": float(np.std(m95_w, ddof=1)) if len(m95_w) > 1 else 0.0,
                "mAP50_mean": float(np.mean(m50_w)),
                "mAP50_std": float(np.std(m50_w, ddof=1)) if len(m50_w) > 1 else 0.0,
                "mAP50_95_oof": nested_wbf_ev["mAP50_95"],
                "mAP50_oof": nested_wbf_ev["mAP50"],
                "mAP75_oof": nested_wbf_ev["mAP75"],
                "AR100_oof": nested_wbf_ev.get("AR100", 0.0),
                "precision": prf_wbf["precision"],
                "recall": prf_wbf["recall"],
                "f1": prf_wbf["f1"],
                "opt_conf_f1": thr_wbf,
            }])
        ], ignore_index=True)
        for c in range(NUM_CLASSES):
            pc_ap_rows.append({
                "model_id": "m5_wbf_nested", "class_id": c, "class_name": CLASS_NAMES[c],
                "AP50_95": nested_wbf_ev["per_class_ap50_95"].get(str(c), 0.0),
                "AP50": nested_wbf_ev["per_class_ap50"].get(str(c), 0.0),
                "AP75": nested_wbf_ev["per_class_ap75"].get(str(c), 0.0),
            })
            pc_prf_rows.append({"model_id": "m5_wbf_nested", "class_id": c, "class_name": CLASS_NAMES[c], **prf_wbf["per_class"][CLASS_NAMES[c]]})

        br_wbf = paired_bootstrap_map_images(all_gt_path, oof_pooled[selected_single_id], wbf_preds_nested, n_boot=n_boot, seed=boot_seed, tol=boot_tol, fallback_n_boot=boot_fb)
        boot_rows.append({"comparison": f"M5_WBF_nested vs {selected_single_id} (rule_check)", **br_wbf})
        adopt_wbf = br_wbf["ci95_low"] > 0.0

    summary_df.to_csv(metrics_dir / "summary_oof.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(metrics_dir / "per_fold_metrics.csv", index=False)
    pd.DataFrame(pc_ap_rows).to_csv(metrics_dir / "per_class_ap.csv", index=False)
    pd.DataFrame(pc_prf_rows).to_csv(metrics_dir / "per_class_prf_all_models.csv", index=False)
    pd.DataFrame(err_rows).to_csv(metrics_dir / "per_image_error_log.csv", index=False)
    atomic_write_json(metrics_dir / "confusion_matrices_all_models.json", cms_all)

    if boot_rows:
        pd.DataFrame(boot_rows).to_csv(metrics_dir / "paired_bootstrap.csv", index=False)

    winning_strategy = {
        "strategy": "wbf_cross_family" if adopt_wbf else "single_model_5fold",
        "selected_single_model": selected_single_id,
        "best_single_model": best_single_id,
        "best_yolo_model": best_yolo_id,
        "selected_single_mAP50_95_oof": float(summary_df.loc[summary_df["model_id"] == selected_single_id, "mAP50_95_oof"].iloc[0]),
        "nested_wbf_mAP50_95_oof": nested_wbf_ev["mAP50_95"] if nested_wbf_ev is not None else None,
        "best_wbf": best_wbf,
        "selection_rule_file": str(args.selection_rule),
        "folds_available": {m: sorted(v.keys()) for m, v in sorted(oof_files.items())},
    }
    atomic_write_json(metrics_dir / "winning_strategy.json", winning_strategy)

    win_preds = wbf_preds_nested if adopt_wbf and wbf_preds_nested is not None else oof_pooled[selected_single_id]
    atomic_write_json(oof_dir / "winner_oof_preds.json", win_preds, indent=None)
    atomic_write_json(oof_dir / "best_single_oof_preds.json", oof_pooled[selected_single_id], indent=None)

    # Threshold sweep & PR curves for winning predictions
    win_eval_gt = all_gt_path if len(win_preds) == len(train_stems) else _subset_coco_gt(all_gt_dict, set(win_preds.keys()), coco_dir / "_tmp_win.json")
    sweep_rows = []
    for thr in np.linspace(0.05, 0.90, 35):
        pr_r = compute_prf_and_confusion(win_eval_gt, win_preds, conf_thr=float(thr))
        sweep_rows.append({"conf_thr": round(float(thr), 3), "precision": pr_r["precision"], "recall": pr_r["recall"], "f1": pr_r["f1"]})
    pd.DataFrame(sweep_rows).to_csv(metrics_dir / "threshold_sweep.csv", index=False)
    pr_data = extract_pr_curves(win_eval_gt, win_preds)
    atomic_write_json(metrics_dir / "pr_curves_data.json", pr_data)

    # Domain & clutter breakdown
    opt_thr, prf_win = find_optimal_conf_f1(win_eval_gt, win_preds)
    avail_df = folds_df[folds_df["image_id"].isin(win_preds.keys())]
    break_rows = []
    for col in ("domain", "n_boxes"):
        for v in sorted(avail_df[col].unique()):
            sub_stems = avail_df.loc[avail_df[col] == v, "image_id"].astype(str).tolist()
            sub_gt = _subset_coco_gt(all_gt_dict, set(sub_stems), coco_dir / f"_tmp_{col}_{v}.json")
            r = evaluate_coco(sub_gt, {s: win_preds.get(s, []) for s in sub_stems})
            ps = compute_prf_and_confusion(sub_gt, {s: win_preds.get(s, []) for s in sub_stems}, conf_thr=opt_thr)
            sub_gt.unlink(missing_ok=True)
            break_rows.append({"slice": col, "value": str(v), "n_images": len(sub_stems), "mAP50_95": r["mAP50_95"], "mAP50": r["mAP50"], "P": ps["precision"], "R": ps["recall"], "F1": ps["f1"]})
    pd.DataFrame(break_rows).to_csv(metrics_dir / "domain_clutter_breakdown.csv", index=False)

    # Figures
    sns.set_theme(style="whitegrid", font_scale=1.0)
    # 1. Benchmark comparison
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    plot_df = summary_df[["model_id", "mAP50_95_oof", "mAP50_oof"]].copy()
    xp = np.arange(len(plot_df))
    ax.bar(xp - 0.18, plot_df["mAP50_95_oof"], 0.36, label="mAP@0.5:0.95", color="#2b5c8f")
    ax.bar(xp + 0.18, plot_df["mAP50_oof"], 0.36, label="mAP@0.5", color="#70a1c9")
    ax.set_xticks(xp)
    ax.set_xticklabels(plot_df["model_id"], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("COCO AP")
    ax.set_title("Cross-Family Benchmark (Unified pycocotools OOF)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(fig_dir / "benchmark_comparison.png", dpi=200)
    plt.close(fig)

    # 2. Confusion matrix
    cm = np.asarray(prf_win["confusion_matrix"], dtype=int)
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    lbls_cm = ["Bistoury", "Forceps", "Str. Sciss.", "Curv. Sciss.", "BG"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=lbls_cm, yticklabels=lbls_cm, ax=axes[0])
    axes[0].set_title(f"Counts (conf≥{opt_thr:.2f})")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("GT")
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, xticklabels=lbls_cm, yticklabels=lbls_cm, ax=axes[1])
    axes[1].set_title("Row-Normalized")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("GT")
    plt.tight_layout()
    fig.savefig(fig_dir / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    # 3. Per-class AP
    fig, ax = plt.subplots(figsize=(9, 4.3))
    sns.barplot(data=pd.DataFrame(pc_ap_rows), x="class_name", y="AP50_95", hue="model_id", ax=ax, palette="deep")
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-Class AP@0.5:0.95 Across Configurations")
    ax.set_xlabel("")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    fig.savefig(fig_dir / "per_class_ap.png", dpi=200)
    plt.close(fig)

    # 4. PR curves
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    rec = np.asarray(pr_data["recall"])
    for c in range(NUM_CLASSES):
        vals = np.asarray(pr_data["iou50"].get(str(c), []))
        if vals.size:
            ax.plot(rec, np.where(vals >= 0, vals, np.nan), label=f"{CLASS_NAMES[c]} (IoU=0.50)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Precision-Recall Curves — {selected_single_id if not adopt_wbf else 'M5 WBF'}")
    ax.legend()
    plt.tight_layout()
    fig.savefig(fig_dir / "pr_curves.png", dpi=200)
    plt.close(fig)

    # 5. Training curves overview
    curves_dir = work_dir / "curves"
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    plotted = False
    for m in sorted(oof_files.keys()):
        p0 = curves_dir / f"{m}_fold0_results.csv"
        if not p0.exists():
            continue
        cdf = pd.read_csv(p0)
        cdf.columns = [c.strip() for c in cdf.columns]
        col = "metrics/mAP50-95(B)" if "metrics/mAP50-95(B)" in cdf.columns else ("mAP50_95" if "mAP50_95" in cdf.columns else None)
        if col and "epoch" in cdf.columns:
            ax.plot(cdf["epoch"], cdf[col], label=f"{m} (f0)")
            plotted = True
    if plotted:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Val mAP@0.5:0.95")
        ax.set_title("Validation Learning Curves (Fold 0)")
        ax.legend(fontsize=8)
        plt.tight_layout()
        fig.savefig(fig_dir / "training_curves.png", dpi=200)
    plt.close(fig)

    # 6. Qualitative TP / error grid
    edf = pd.DataFrame([r for r in err_rows if r["model_id"] == selected_single_id])
    if not edf.empty:
        picks = []
        tp_p = edf[(edf["n_tp"] == edf["n_gt"]) & (edf["n_fp_bg"] == 0) & (edf["n_fp_cls"] == 0)].head(2)
        sc_p = edf[edf["has_scissor_confusion"] == 1].head(2)
        fp_p = edf[edf["n_fp_bg"] > 0].head(1)
        fn_p = edf[edf["n_fn"] > 0].head(1)
        for tag, df_sub in (("TP", tp_p), ("Scissor Conf.", sc_p), ("BG FP", fp_p), ("FN", fn_p)):
            for _, row in df_sub.iterrows():
                picks.append((tag, str(row["image_id"])))
        if picks:
            fig, axes = plt.subplots(2, 3, figsize=(12, 7.0))
            for ax in axes.flatten():
                ax.axis("off")
            for ax, (tag, stem) in zip(axes.flatten(), picks[:6]):
                im = Image.open(paths["train_images"] / f"{stem}.jpg").convert("RGB")
                dr = ImageDraw.Draw(im)
                w, h = im.size
                for b in labels_by_stem.get(stem, []):
                    xc, yc, bw, bh = float(b["x_center"]), float(b["y_center"]), float(b["width"]), float(b["height"])
                    dr.rectangle([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h], outline=(255, 255, 255), width=2)
                for p in win_preds.get(stem, []):
                    if float(p["score"]) >= opt_thr:
                        dr.rectangle([p["x1"] * w, p["y1"] * h, p["x2"] * w, p["y2"] * h], outline=(40, 220, 40), width=2)
                        dr.text((p["x1"] * w + 2, max(0, p["y1"] * h - 12)), f"{int(p['class'])}:{p['score']:.2f}", fill=(40, 220, 40))
                ax.imshow(im)
                ax.set_title(f"{tag} | {stem}", fontsize=9)
            plt.suptitle("Qualitative Examples (White=GT, Green=Pred)", fontsize=11)
            plt.tight_layout()
            fig.savefig(fig_dir / "detection_examples_tp_errors.png", dpi=180)
            plt.close(fig)

    for p in coco_dir.glob("_tmp_*.json"):
        p.unlink(missing_ok=True)
    print("[DONE] evaluate_pipeline complete! Winning strategy:", json.dumps(winning_strategy, indent=2))


if __name__ == "__main__":
    main()
