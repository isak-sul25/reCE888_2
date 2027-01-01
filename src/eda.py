"""Exploratory data analysis plots for the CE888 surgical instrument dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageDraw

from . import CLASS_NAMES, NUM_CLASSES
from .data_utils import get_dataset_paths, load_train_labels, load_yaml, yolo_to_xyxy_norm


def compute_iou_xyxy(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def run_eda(config_path: str, folds_csv: str, out_dir: str) -> None:
    cfg = load_yaml(config_path)
    paths = get_dataset_paths(cfg)
    labels_by_stem = load_train_labels(paths["train_labels"])
    df = pd.read_csv(folds_csv)
    fig_dir = Path(out_dir) / "figures"
    met_dir = Path(out_dir) / "metrics"
    fig_dir.mkdir(parents=True, exist_ok=True)
    met_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", font_scale=1.05)

    # Box-level dataframe + pairwise overlap IoUs
    box_rows = []
    pair_ious = []
    co_mat = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for stem, boxes in labels_by_stem.items():
        xyxys = []
        cls_list = []
        for b in boxes:
            c = int(b["class"])
            w, h = float(b["width"]), float(b["height"])
            box_rows.append(
                {
                    "image_id": stem,
                    "class_id": c,
                    "class_name": CLASS_NAMES[c],
                    "x_center": float(b["x_center"]),
                    "y_center": float(b["y_center"]),
                    "width": w,
                    "height": h,
                    "area": w * h,
                    "aspect": w / max(1e-6, h),
                    "n_boxes": len(boxes),
                }
            )
            xyxys.append(yolo_to_xyxy_norm(float(b["x_center"]), float(b["y_center"]), w, h))
            cls_list.append(c)
        for i in range(len(cls_list)):
            for j in range(i + 1, len(cls_list)):
                ci, cj = cls_list[i], cls_list[j]
                co_mat[ci, cj] += 1
                co_mat[cj, ci] += 1
                pair_ious.append(compute_iou_xyxy(xyxys[i], xyxys[j]))
    bdf = pd.DataFrame(box_rows)

    # 1. Overview panel: class counts, boxes/image, domain counts, pairwise IoU
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    c_counts = bdf["class_id"].value_counts().sort_index()
    axes[0, 0].bar([CLASS_NAMES[c] for c in c_counts.index], c_counts.values, color=sns.color_palette("deep", 4))
    axes[0, 0].set_title("Bounding-Box Counts per Class (n=1,254)")
    axes[0, 0].tick_params(axis="x", rotation=15)
    for i, v in enumerate(c_counts.values):
        axes[0, 0].text(i, v + 5, str(v), ha="center", fontweight="bold")

    b_counts = df["n_boxes"].value_counts().sort_index()
    axes[0, 1].bar([str(k) for k in b_counts.index], b_counts.values, color="#4c72b0")
    axes[0, 1].set_title("Objects per Training Image (n=902; 0 with 3 objects)")
    axes[0, 1].set_xlabel("Annotated Instruments per Image")
    axes[0, 1].set_ylabel("Images")
    for i, v in enumerate(b_counts.values):
        axes[0, 1].text(i, v + 8, str(v), ha="center", fontweight="bold")

    d_counts = df["domain"].value_counts()
    axes[1, 0].bar(d_counts.index, d_counts.values, color=sns.color_palette("muted", len(d_counts)))
    axes[1, 0].set_title("Inferred Background Domain Distribution (Train)")
    axes[1, 0].set_ylabel("Images")
    for i, v in enumerate(d_counts.values):
        axes[1, 0].text(i, v + 8, str(v), ha="center", fontweight="bold")

    axes[1, 1].hist(pair_ious, bins=25, color="#c44e52", alpha=0.85, edgecolor="white")
    axes[1, 1].set_title(f"Pairwise Box Overlap IoU in Multi-Object Scenes (n={len(pair_ious)})")
    axes[1, 1].set_xlabel("IoU between Co-occurring Instruments")
    axes[1, 1].set_ylabel("Pairs")
    plt.tight_layout()
    fig.savefig(fig_dir / "eda_overview.png", dpi=200)
    plt.close(fig)

    # 2. Box geometry & co-occurrence
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.boxplot(data=bdf, x="class_name", y="area", ax=axes[0], palette="deep")
    axes[0].set_title("Normalized Bounding-Box Area by Class")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Normalized Area (w × h)")

    labels_short = ["Bistoury", "Forceps", "Str. Sciss.", "Curv. Sciss."]
    sns.heatmap(co_mat, annot=True, fmt="d", cmap="Blues", xticklabels=labels_short, yticklabels=labels_short, ax=axes[1])
    axes[1].set_title("Class Co-occurrence Matrix (Train)")
    plt.tight_layout()
    fig.savefig(fig_dir / "eda_geometry_cooccurrence.png", dpi=200)
    plt.close(fig)

    # 3. Domain & clutter montage with GT boxes
    colors = {0: (255, 60, 60), 1: (60, 200, 60), 2: (60, 140, 255), 3: (255, 190, 0)}
    selected = []
    for dom in sorted(df["domain"].unique()):
        sub = df[df["domain"] == dom].sort_values("n_boxes", ascending=False)
        for _, r in sub.head(2).iterrows():
            selected.append((r["image_id"], f"{dom} ({int(r['n_boxes'])} obj)"))

    cols = 2
    rows = max(1, (len(selected) + 1) // 2)
    fig, axes = plt.subplots(rows, cols, figsize=(10, 3.6 * rows))
    axes = np.atleast_1d(axes).flatten()
    for ax, (stem, title) in zip(axes, selected):
        im = Image.open(paths["train_images"] / f"{stem}.jpg").convert("RGB")
        draw = ImageDraw.Draw(im)
        w, h = im.size
        for b in labels_by_stem.get(stem, []):
            x1, y1, x2, y2 = yolo_to_xyxy_norm(
                float(b["x_center"]), float(b["y_center"]), float(b["width"]), float(b["height"])
            )
            c = int(b["class"])
            draw.rectangle([x1 * w, y1 * h, x2 * w, y2 * h], outline=colors[c], width=3)
            draw.text((x1 * w + 3, max(0, y1 * h - 14)), f"{c}:{CLASS_NAMES[c]}", fill=colors[c])
        ax.imshow(im)
        ax.set_title(f"{stem} — {title}", fontsize=10)
        ax.axis("off")
    for ax in axes[len(selected) :]:
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(fig_dir / "eda_domain_montage.png", dpi=180)
    plt.close(fig)

    summary = {
        "n_train_images": int(len(df)),
        "n_total_boxes": int(len(bdf)),
        "class_counts": {CLASS_NAMES[int(k)]: int(v) for k, v in c_counts.items()},
        "boxes_per_image": {int(k): int(v) for k, v in b_counts.items()},
        "domain_counts": {str(k): int(v) for k, v in d_counts.items()},
        "overlapping_pairs_iou_gt_0": int(sum(1 for x in pair_ious if x > 0)),
        "overlapping_pairs_iou_gt_01": int(sum(1 for x in pair_ious if x > 0.1)),
        "max_pairwise_iou": float(max(pair_ious)) if pair_ious else 0.0,
        "box_area_mean": float(bdf["area"].mean()),
        "box_area_min": float(bdf["area"].min()),
        "box_area_max": float(bdf["area"].max()),
    }
    with open(met_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EDA figures & summary metrics.")
    parser.add_argument("--config", default="configs/dataset.yaml")
    parser.add_argument("--folds-csv", default="splits/folds.csv")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()
    run_eda(args.config, args.folds_csv, args.out_dir)


if __name__ == "__main__":
    main()
