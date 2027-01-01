"""Multi-fold detection-specific Grad-CAM runner using src/gradcam_yolo.py."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from . import CLASS_NAMES
from .data_utils import get_dataset_paths, load_train_labels, load_yaml
from .gradcam_yolo import (
    YOLODetectionGradCAM,
    _iou_one_to_many,
    deletion_faithfulness_curve,
    energy_in_box,
    head_randomization_sanity_check,
    overlay_heatmap,
    pointing_game_hit,
)
from .io_utils import atomic_write_json, read_json_or_gz


def _draw_boxes(rgb: np.ndarray, gt_list: List[dict], pb: List[float], pc: int, pconf: float, color=(40, 220, 40)) -> np.ndarray:
    im = rgb.copy()
    h, w = im.shape[:2]
    for g in gt_list:
        xc, yc, bw, bh = float(g["x_center"]), float(g["y_center"]), float(g["width"]), float(g["height"])
        cv2.rectangle(im, (int((xc - bw / 2) * w), int((yc - bh / 2) * h)), (int((xc + bw / 2) * w), int((yc + bh / 2) * h)), (255, 255, 255), 2)
    x1, y1, x2, y2 = int(pb[0] * w), int(pb[1] * h), int(pb[2] * w), int(pb[3] * h)
    cv2.rectangle(im, (x1, y1), (x2, y2), color, 3)
    cv2.putText(im, f"{CLASS_NAMES[pc]} {pconf:.2f}", (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)
    return im


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-fold detection-specific Grad-CAM audit.")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--max-cases", type=int, default=16)
    parser.add_argument("--sanity-cases", type=int, default=4)
    parser.add_argument("--deletion-cases", type=int, default=4)
    parser.add_argument("--conf-thr", type=float, default=0.25)
    args = parser.parse_args()

    ds_cfg = load_yaml(args.dataset_config)
    paths = get_dataset_paths(ds_cfg)
    work_dir = Path(args.work_dir)
    weights_dir = work_dir / "weights"
    oof_dir = work_dir / "oof_preds"
    metrics_dir = work_dir / "metrics"
    fig_dir = work_dir / "figures"
    cases_dir = fig_dir / "gradcam_cases"
    for d in (metrics_dir, fig_dir, cases_dir):
        d.mkdir(parents=True, exist_ok=True)

    folds_df = pd.read_csv(metrics_dir / "folds.csv")
    labels_by_stem = load_train_labels(paths["train_labels"])

    model_id = args.model_id
    if model_id is None:
        win = read_json_or_gz(metrics_dir / "winning_strategy.json")
        cand = str(win.get("selected_single_model") or win.get("best_yolo_model"))
        if "yolo11" in cand:
            model_id = cand
        else:
            model_id = str(win.get("best_yolo_model"))

    avail_folds = sorted(int(p.stem.split("_fold")[1].split("_")[0]) for p in weights_dir.glob(f"{model_id}_fold*_best.pt"))
    if not avail_folds:
        raise FileNotFoundError(f"No YOLO11 weights found for {model_id} in {weights_dir}")

    # Load OOF predictions STRICTLY for model_id (never another model's OOF file!)
    oof_for_cam: Dict[str, List[dict]] = {}
    for f in avail_folds:
        op = oof_dir / f"oof_{model_id}_fold{f}.json"
        if op.exists():
            oof_for_cam.update(read_json_or_gz(op))
    if not oof_for_cam:
        raise FileNotFoundError(f"No OOF predictions found for {model_id} in {oof_dir}")

    imgsz = 800 if "800" in model_id else 640
    print(f"[Grad-CAM] model={model_id} | folds={avail_folds} | imgsz={imgsz} | images={len(oof_for_cam)}")

    # Curate diverse cases across all available folds
    all_tp, all_conf, all_fp, all_fn = [], [], [], []
    for _, r in folds_df[folds_df["fold"].isin(avail_folds)].iterrows():
        s = str(r["image_id"])
        if s not in oof_for_cam:
            continue
        f_k = int(r["fold"])
        gts = [
            {
                "class": int(b["class"]),
                "box": [
                    float(np.clip(float(b["x_center"]) - float(b["width"]) / 2, 0, 1)),
                    float(np.clip(float(b["y_center"]) - float(b["height"]) / 2, 0, 1)),
                    float(np.clip(float(b["x_center"]) + float(b["width"]) / 2, 0, 1)),
                    float(np.clip(float(b["y_center"]) + float(b["height"]) / 2, 0, 1)),
                ],
            }
            for b in labels_by_stem.get(s, [])
        ]
        prs = sorted([p for p in oof_for_cam.get(s, []) if float(p["score"]) >= args.conf_thr], key=lambda x: float(x["score"]), reverse=True)
        gb = np.array([g["box"] for g in gts], dtype=np.float32) if gts else np.zeros((0, 4), dtype=np.float32)
        matched = set()
        for p in prs:
            ious = _iou_one_to_many(np.array([p["x1"], p["y1"], p["x2"], p["y2"]], dtype=np.float32), gb) if len(gb) else np.zeros(0)
            gi = int(np.argmax(ious)) if len(ious) else -1
            if gi >= 0 and ious[gi] >= 0.5 and gi not in matched:
                matched.add(gi)
                (all_tp if int(p["class"]) == gts[gi]["class"] else all_conf).append((f_k, s, p, gts[gi]["class"], str(r["domain"]), int(r["n_boxes"])))
            else:
                all_fp.append((f_k, s, p, -1, str(r["domain"]), int(r["n_boxes"])))
        for gi, g in enumerate(gts):
            if gi not in matched:
                all_fn.append((f_k, s, {"x1": g["box"][0], "y1": g["box"][1], "x2": g["box"][2], "y2": g["box"][3], "class": g["class"], "score": 0.0}, g["class"], str(r["domain"]), int(r["n_boxes"])))

    cases, used = [], set()
    for cid in range(4):
        cands = sorted([x for x in all_tp if x[3] == cid and x[1] not in used], key=lambda x: float(x[2]["score"]), reverse=True)
        if cands:
            cases.append(("TP", *cands[0]))
            used.add(cands[0][1])
    all_conf.sort(key=lambda x: ({2, 3} == {int(x[2]["class"]), x[3]}, float(x[2]["score"])), reverse=True)
    for x in all_conf:
        if len([c for c in cases if c[0] == "Confusion"]) >= 3:
            break
        if x[1] not in used:
            cases.append(("Confusion", *x))
            used.add(x[1])
    for x in [x for x in all_tp + all_conf if x[5] >= 4 and x[1] not in used][:3]:
        cases.append(("Cluttered", *x))
        used.add(x[1])
    for x in sorted(all_fp, key=lambda x: float(x[2]["score"]), reverse=True):
        if len([c for c in cases if c[0] == "FP"]) >= 2:
            break
        if x[1] not in used:
            cases.append(("FP", *x))
            used.add(x[1])
    for x in all_fn:
        if len([c for c in cases if c[0] == "FN"]) >= 2:
            break
        if x[1] not in used:
            cases.append(("FN", *x))
            used.add(x[1])
    for dom in ("white_matte", "dark_matte"):
        cands = [x for x in all_tp if x[4] == dom and x[1] not in used]
        if cands:
            cases.append((f"Domain:{dom}", *cands[0]))
            used.add(cands[0][1])
    cases = cases[: args.max_cases]

    explainers: Dict[int, YOLODetectionGradCAM] = {}
    m_rows, rendered = [], []
    for cat, f_k, stem, pred, gt_cls, dom, n_obj in cases:
        if f_k not in explainers:
            explainers[f_k] = YOLODetectionGradCAM(str(weights_dir / f"{model_id}_fold{f_k}_best.pt"))
        exp = explainers[f_k]
        box = [float(pred["x1"]), float(pred["y1"]), float(pred["x2"]), float(pred["y2"])]
        ip = str(paths["train_images"] / f"{stem}.jpg")
        res = exp.explain(ip, box, int(pred["class"]), imgsz=imgsz, use_logit=True)
        res_p = exp.explain(ip, box, int(pred["class"]), imgsz=imgsz, layer_name=res["layer"], force_anchor=(res["scale_idx"], res["grid_xy"][1], res["grid_xy"][0]), use_logit=False)
        rho_sat, _ = spearmanr(res["cam"].flatten(), res_p["cam"].flatten())
        row = {
            "category": cat,
            "fold": f_k,
            "image_id": stem,
            "domain": dom,
            "n_boxes": n_obj,
            "pred_class": CLASS_NAMES[int(pred["class"])],
            "gt_class": CLASS_NAMES[gt_cls] if gt_cls >= 0 else "Background",
            "pred_conf": float(pred["score"]),
            "layer": str(res["layer"]),
            "energy_in_box": energy_in_box(res["cam"], box),
            "pointing_hit": int(pointing_game_hit(res["cam"], box)),
            "grad_l2_logit": float(res["grad_l2"]),
            "grad_l2_prob": float(res_p["grad_l2"]),
            "spearman_logit_vs_prob": float(0.0 if np.isnan(rho_sat) else rho_sat),
        }
        m_rows.append(row)
        rendered.append((row, res["img_rgb"], box, pred, labels_by_stem.get(stem, []), res["cam"], res))

        # Individual triplet PNG
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
        col = (40, 220, 40) if cat.startswith(("TP", "Domain")) else (255, 60, 60)
        axes[0].imshow(res["img_rgb"])
        axes[0].set_title(f"{cat} | {stem} (f{f_k}, {dom})", fontsize=9)
        axes[1].imshow(_draw_boxes(res["img_rgb"], labels_by_stem.get(stem, []), box, int(pred["class"]), float(pred["score"]), col))
        axes[1].set_title(f"P:{row['pred_class']} / GT:{row['gt_class']} ({row['layer']})", fontsize=9)
        axes[2].imshow(overlay_heatmap(res["img_rgb"], res["cam"]))
        axes[2].set_title(f"Grad-CAM | EiB={row['energy_in_box']:.2f} PG={'Hit' if row['pointing_hit'] else 'Miss'}", fontsize=9)
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        fig.savefig(cases_dir / f"{cat.replace(':', '_')}_{stem}.png", dpi=150)
        plt.close(fig)

    gcam_df = pd.DataFrame(m_rows)
    gcam_df.to_csv(metrics_dir / "gradcam_metrics.csv", index=False)

    def _save_panel(subset, fname, title):
        if not subset:
            return
        fig, axes = plt.subplots(len(subset), 3, figsize=(12, 3.1 * len(subset)))
        axes = np.atleast_2d(axes)
        for i, (row, rgb, box, pred, gt_l, cam, _) in enumerate(subset):
            col = (40, 220, 40) if row["category"].startswith(("TP", "Domain")) else (255, 60, 60)
            axes[i, 0].imshow(rgb)
            axes[i, 0].set_title(f"{row['category']} | {row['image_id']} (f{row['fold']}, {row['domain']})", fontsize=9)
            axes[i, 1].imshow(_draw_boxes(rgb, gt_l, box, int(pred["class"]), float(pred["score"]), col))
            axes[i, 1].set_title(f"P:{row['pred_class']} / GT:{row['gt_class']} ({row['layer']})", fontsize=9)
            axes[i, 2].imshow(overlay_heatmap(rgb, cam))
            axes[i, 2].set_title(f"Grad-CAM | EiB={row['energy_in_box']:.2f} PG={'Hit' if row['pointing_hit'] else 'Miss'}", fontsize=9)
            for j in range(3):
                axes[i, j].axis("off")
        plt.suptitle(title, fontsize=12, y=1.005)
        plt.tight_layout()
        fig.savefig(fig_dir / fname, dpi=180, bbox_inches="tight")
        plt.close(fig)

    _save_panel([r for r in rendered if r[0]["category"] == "TP"], "gradcam_panel_tp.png", "Grad-CAM — True Positives Across Classes")
    _save_panel([r for r in rendered if r[0]["category"] in ("Confusion", "FP", "FN")], "gradcam_panel_errors.png", "Grad-CAM — Confusions, False Positives & False Negatives")
    _save_panel([r for r in rendered if r[0]["category"] == "Cluttered" or r[0]["category"].startswith("Domain:")], "gradcam_panel_domains.png", "Grad-CAM — Cluttered Scenes & Cross-Domain Generalisation")

    # Sanity check (cv3 head weight randomization with force_anchor)
    sanity = []
    for row, _, box, pred, _, _, _ in rendered[: args.sanity_cases]:
        wp = str(weights_dir / f"{model_id}_fold{row['fold']}_best.pt")
        ip = str(paths["train_images"] / f"{row['image_id']}.jpg")
        s_res = head_randomization_sanity_check(wp, ip, box, int(pred["class"]), imgsz=imgsz)
        sanity.append({"image_id": row["image_id"], "fold": row["fold"], **s_res})

    # Deletion faithfulness averaged across up to deletion_cases TP images
    del_items = [r for r in rendered if r[0]["category"] == "TP"][: args.deletion_cases] or rendered[: args.deletion_cases]
    del_curves = []
    for row, _, box, pred, _, cam, _ in del_items:
        exp = explainers[row["fold"]]
        ip = str(paths["train_images"] / f"{row['image_id']}.jpg")
        dc = deletion_faithfulness_curve(exp, ip, box, int(pred["class"]), cam, imgsz=imgsz)
        del_curves.append({"image_id": row["image_id"], "pred_class": row["pred_class"], **dc})

    if del_curves:
        fracs = del_curves[0]["fractions"]
        cam_mat = np.asarray([d["cam_deletion_scores"] for d in del_curves], dtype=float)
        rnd_mat = np.asarray([d["random_deletion_scores"] for d in del_curves], dtype=float)
        cam_m, cam_s = cam_mat.mean(axis=0), cam_mat.std(axis=0)
        rnd_m, rnd_s = rnd_mat.mean(axis=0), rnd_mat.std(axis=0)
        fig, ax = plt.subplots(figsize=(6.4, 4.1))
        ax.plot(fracs, cam_m, "o-", color="#c44e52", label=f"Top-Grad-CAM (mean AUC={np.mean([d['cam_auc'] for d in del_curves]):.3f})")
        ax.fill_between(fracs, np.clip(cam_m - cam_s, 0, 1), np.clip(cam_m + cam_s, 0, 1), color="#c44e52", alpha=0.18)
        ax.plot(fracs, rnd_m, "s--", color="#4c72b0", label=f"Random Pixels (mean AUC={np.mean([d['random_auc'] for d in del_curves]):.3f})")
        ax.fill_between(fracs, np.clip(rnd_m - rnd_s, 0, 1), np.clip(rnd_m + rnd_s, 0, 1), color="#4c72b0", alpha=0.15)
        ax.set_xlabel("Fraction of Pixels Masked")
        ax.set_ylabel("Target Class Confidence")
        ax.set_title(f"Deletion Faithfulness (n={len(del_curves)} TP cases, mean ± SD)")
        ax.legend()
        plt.tight_layout()
        fig.savefig(fig_dir / "gradcam_faithfulness.png", dpi=200)
        plt.close(fig)

    tp_df = gcam_df[gcam_df["category"] == "TP"]
    diag = {
        "model_id": model_id,
        "folds_used": avail_folds,
        "n_cases": len(gcam_df),
        "layer_counts": gcam_df["layer"].value_counts().to_dict(),
        "mean_eib_tp": float(tp_df["energy_in_box"].mean()) if not tp_df.empty else 0.0,
        "pointing_game_acc_tp": float(tp_df["pointing_hit"].mean()) if not tp_df.empty else 0.0,
        "sanity_check_cv3_randomization": sanity,
        "deletion_faithfulness_cases": del_curves,
    }
    atomic_write_json(metrics_dir / "gradcam_sanity_faithfulness.json", diag)
    for exp in explainers.values():
        exp.close()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[DONE] run_gradcam complete ({len(gcam_df)} cases, sanity={len(sanity)}, deletion={len(del_curves)})")


if __name__ == "__main__":
    main()
