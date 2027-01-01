"""Prepare locked CV split, COCO GT JSONs, domain model, similarity audit & EDA figures."""

from __future__ import annotations

import argparse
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
from .data_utils import (
    build_coco_ground_truth,
    extract_domain_features,
    get_dataset_paths,
    load_train_labels,
    load_yaml,
)
from .io_utils import atomic_copy_file, atomic_write_json, verify_locked_folds

DOMAIN_FEAT_COLS = ["mean", "std", "border_mean", "border_std", "frac_dark", "frac_bright", "edge_density"]


def _iou_pair(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, aa + ab - inter)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare COCO GT JSONs, domain model & EDA plots from locked folds.csv.")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--work-dir", required=True)
    args = parser.parse_args()

    cfg = load_yaml(args.dataset_config)
    paths = get_dataset_paths(cfg)
    work_dir = Path(args.work_dir)
    metrics_dir = work_dir / "metrics"
    coco_dir = work_dir / "coco_gt"
    fig_dir = work_dir / "figures"
    for d in (metrics_dir, coco_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    folds_src = Path(cfg["paths"]["splits_csv"])
    expected_md5 = str(cfg["project"]["expected_folds_md5"])
    actual_md5 = verify_locked_folds(folds_src, expected_md5)
    atomic_copy_file(folds_src, metrics_dir / "folds.csv")
    print(f"[OK] Verified locked splits/folds.csv (MD5={actual_md5})")

    folds_df = pd.read_csv(folds_src)
    labels_by_stem = load_train_labels(paths["train_labels"])
    train_stems = sorted(p.stem for p in paths["train_images"].glob("*.jpg"))
    n_folds = int(cfg["project"]["n_folds"])

    # Hard sanity guards on locked split
    assert len(folds_df) == len(train_stems) == 902, f"Unexpected folds.csv rows: {len(folds_df)}"
    assert set(folds_df["image_id"].astype(str)) == set(train_stems), "folds.csv / train image mismatch!"
    for f in range(n_folds):
        sub = folds_df[folds_df["fold"] == f]
        assert 170 <= len(sub) <= 190, f"Imbalanced fold {f}: {len(sub)}"
        for c in range(NUM_CLASSES):
            assert int(sub[f"c{c}_count"].sum()) > 0, f"Fold {f} missing class {c}"

    # Build COCO GT JSONs
    build_coco_ground_truth(train_stems, labels_by_stem, coco_dir / "instances_all_train.json", paths["train_images"])
    for f in range(n_folds):
        val_stems = folds_df.loc[folds_df["fold"] == f, "image_id"].astype(str).tolist()
        build_coco_ground_truth(val_stems, labels_by_stem, coco_dir / f"instances_val_fold{f}.json", paths["train_images"])

    # Fold balance table
    domains = sorted(folds_df["domain"].unique())
    fold_bal = []
    for f in range(n_folds):
        sub = folds_df[folds_df["fold"] == f]
        fold_bal.append(
            {
                "fold": f,
                "images": len(sub),
                "boxes": int(sub["n_boxes"].sum()),
                "4obj_imgs": int((sub["n_boxes"] == 4).sum()),
                "c0": int(sub["c0_count"].sum()),
                "c1": int(sub["c1_count"].sum()),
                "c2": int(sub["c2_count"].sum()),
                "c3": int(sub["c3_count"].sum()),
                **{f"dom_{d}": int((sub["domain"] == d).sum()) for d in domains},
            }
        )
    pd.DataFrame(fold_bal).to_csv(metrics_dir / "fold_balance.csv", index=False)

    # Fit & save domain scaler/centroids on train so run_export can measure test domain shift
    feat_rows = []
    for stem in train_stems:
        feats = extract_domain_features(paths["train_images"] / f"{stem}.jpg")
        feats["image_id"] = stem
        feat_rows.append(feats)
    feat_df = pd.DataFrame(feat_rows).merge(folds_df[["image_id", "fold", "domain"]], on="image_id")

    X = feat_df[DOMAIN_FEAT_COLS].values.astype(np.float64)
    mu = X.mean(axis=0)
    sc = np.where(X.std(axis=0) > 1e-12, X.std(axis=0), 1.0)
    X_std = (X - mu) / sc
    label_names = ["dark_matte", "metal_tray", "white_matte"]
    centroids = [
        X_std[feat_df["domain"].values == name].mean(axis=0).tolist()
        for name in label_names
    ]
    domain_model = {
        "feature_cols": DOMAIN_FEAT_COLS,
        "scaler_mean": [float(v) for v in mu],
        "scaler_scale": [float(v) for v in sc],
        "centroids": centroids,
        "label_names": label_names,
    }
    atomic_write_json(metrics_dir / "domain_model.json", domain_model)

    # Inter-fold nearest-neighbour standardized feature-distance audit (split validity check)
    fold_arr = feat_df["fold"].values
    dists = np.sqrt(np.maximum(0.0, np.sum((X_std[:, None, :] - X_std[None, :, :]) ** 2, axis=2)))
    np.fill_diagonal(dists, np.inf)
    within_nn, cross_nn = [], []
    for i in range(len(feat_df)):
        same_mask = fold_arr == fold_arr[i]
        same_mask[i] = False
        within_nn.append(float(np.min(dists[i, same_mask])))
        cross_nn.append(float(np.min(dists[i, ~same_mask])))
    sim_audit = {
        "within_fold_nn_mean": float(np.mean(within_nn)),
        "within_fold_nn_median": float(np.median(within_nn)),
        "cross_fold_nn_mean": float(np.mean(cross_nn)),
        "cross_fold_nn_median": float(np.median(cross_nn)),
        "n_images": int(len(feat_df)),
        "feature_cols": DOMAIN_FEAT_COLS,
    }
    atomic_write_json(metrics_dir / "fold_similarity_audit.json", sim_audit)

    sns.set_theme(style="whitegrid", font_scale=1.0)
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.hist(within_nn, bins=30, alpha=0.65, label=f"Within-fold NN (med={sim_audit['within_fold_nn_median']:.2f})", color="#4c72b0")
    ax.hist(cross_nn, bins=30, alpha=0.65, label=f"Cross-fold NN (med={sim_audit['cross_fold_nn_median']:.2f})", color="#dd8452")
    ax.set_xlabel("Standardized Image-Feature L2 Distance")
    ax.set_ylabel("Image Count")
    ax.set_title("Nearest-Neighbour Feature Distance: Within-Fold vs. Cross-Fold")
    ax.legend()
    plt.tight_layout()
    fig.savefig(fig_dir / "fold_similarity_audit.png", dpi=200)
    plt.close(fig)

    # EDA summary & figures (with fixed non-overlapping tick labels)
    box_rows, pair_ious = [], []
    co_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for stem, boxes in labels_by_stem.items():
        xyxys, clss = [], []
        for b in boxes:
            c = int(b["class"])
            xc, yc, bw, bh = float(b["x_center"]), float(b["y_center"]), float(b["width"]), float(b["height"])
            box_rows.append({"class_id": c, "class_name": CLASS_NAMES[c], "area": bw * bh, "aspect": bw / max(1e-6, bh)})
            xyxys.append((xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2))
            clss.append(c)
        for i in range(len(clss)):
            for j in range(i + 1, len(clss)):
                co_mat[clss[i], clss[j]] += 1
                co_mat[clss[j], clss[i]] += 1
                pair_ious.append(_iou_pair(xyxys[i], xyxys[j]))
    bdf = pd.DataFrame(box_rows)
    atomic_write_json(
        metrics_dir / "eda_summary.json",
        {
            "n_train": len(folds_df),
            "n_boxes": len(bdf),
            "overlapping_pairs_gt_0": int(sum(x > 0 for x in pair_ious)),
            "overlapping_pairs_gt_01": int(sum(x > 0.1 for x in pair_ious)),
            "max_pairwise_iou": float(max(pair_ious)) if pair_ious else 0.0,
        },
    )

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    cc = bdf["class_id"].value_counts().sort_index()
    axes[0, 0].bar([CLASS_NAMES[c] for c in cc.index], cc.values, color=sns.color_palette("deep", 4))
    axes[0, 0].set_title("Bounding-Box Counts per Class (n=1,254)")
    axes[0, 0].tick_params(axis="x", rotation=15)
    for i, v in enumerate(cc.values):
        axes[0, 0].text(i, v + 5, str(v), ha="center", fontweight="bold")
    bc = folds_df["n_boxes"].value_counts().sort_index()
    axes[0, 1].bar([str(k) for k in bc.index], bc.values, color="#4c72b0")
    axes[0, 1].set_title("Objects per Image (n=902; 0 with 3 objects)")
    for i, v in enumerate(bc.values):
        axes[0, 1].text(i, v + 8, str(v), ha="center", fontweight="bold")
    dc = folds_df["domain"].value_counts()
    axes[1, 0].bar(dc.index, dc.values, color=sns.color_palette("muted", len(dc)))
    axes[1, 0].set_title("Inferred Background Domains (Train)")
    for i, v in enumerate(dc.values):
        axes[1, 0].text(i, v + 8, str(v), ha="center", fontweight="bold")
    axes[1, 1].hist(pair_ious, bins=25, color="#c44e52", edgecolor="white")
    axes[1, 1].set_title(f"Pairwise Overlap IoU (pairs={len(pair_ious)})")
    axes[1, 1].set_xlabel("IoU")
    plt.tight_layout()
    fig.savefig(fig_dir / "eda_overview.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    sns.boxplot(data=bdf, x="class_name", y="area", ax=axes[0], palette="deep")
    axes[0].set_title("Normalized Box Area by Class")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].set_xlabel("")
    short = ["Bistoury", "Forceps", "Str. Sciss.", "Curv. Sciss."]
    sns.heatmap(co_mat, annot=True, fmt="d", cmap="Blues", xticklabels=short, yticklabels=short, ax=axes[1])
    axes[1].set_yticklabels(short, rotation=0)
    axes[1].set_xticklabels(short, rotation=20, ha="right")
    axes[1].set_title("Class Co-occurrence Matrix")
    plt.tight_layout()
    fig.savefig(fig_dir / "eda_geometry_cooccurrence.png", dpi=200)
    plt.close(fig)

    colors = {0: (255, 60, 60), 1: (60, 200, 60), 2: (60, 140, 255), 3: (255, 190, 0)}
    sel = [
        (r["image_id"], f"{dom} ({int(r['n_boxes'])} obj)")
        for dom in domains
        for _, r in folds_df[folds_df["domain"] == dom].sort_values("n_boxes", ascending=False).head(2).iterrows()
    ]
    fig, axes = plt.subplots(3, 2, figsize=(10, 10.5))
    for ax, (stem, title) in zip(axes.flatten(), sel):
        im = Image.open(paths["train_images"] / f"{stem}.jpg").convert("RGB")
        dr = ImageDraw.Draw(im)
        w, h = im.size
        for b in labels_by_stem[stem]:
            xc, yc, bw, bh = float(b["x_center"]), float(b["y_center"]), float(b["width"]), float(b["height"])
            x1, y1, x2, y2 = (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h
            c = int(b["class"])
            dr.rectangle([x1, y1, x2, y2], outline=colors[c], width=3)
            dr.text((x1 + 3, max(0, y1 - 14)), f"{c}:{CLASS_NAMES[c]}", fill=colors[c])
        ax.imshow(im)
        ax.set_title(f"{stem} — {title}")
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(fig_dir / "eda_domain_montage.png", dpi=180)
    plt.close(fig)
    print(f"[DONE] prepare_data complete in {work_dir}")


if __name__ == "__main__":
    main()
