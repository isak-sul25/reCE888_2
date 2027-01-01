"""Data loading, coordinate conversion, domain-feature extraction, and YOLO/COCO builders."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image

from . import CLASS_NAMES, IMG_HEIGHT, IMG_WIDTH


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_dataset_root(cfg: dict) -> Path:
    """Resolve dataset root on local Windows workspace or inside /kaggle/input."""
    local_root = Path(cfg["paths"]["local_root"])
    if local_root.exists() and (local_root / cfg["paths"]["train_labels_rel"]).exists():
        return local_root.resolve()

    kaggle_root = Path(cfg["paths"].get("kaggle_input_root", "/kaggle/input"))
    if kaggle_root.exists():
        for match in kaggle_root.rglob("labels_train.json"):
            # Expected: <root>/Labels/labels_train.json
            candidate = match.parent.parent
            if (candidate / cfg["paths"]["train_images_rel"]).exists():
                return candidate.resolve()

    raise FileNotFoundError(
        "Could not locate dataset root containing Labels/labels_train.json and Images/Train/images. "
        f"Checked local path '{local_root}' and Kaggle root '{kaggle_root}'."
    )


def get_dataset_paths(cfg: dict) -> Dict[str, Path]:
    root = resolve_dataset_root(cfg)
    return {
        "root": root,
        "train_images": root / cfg["paths"]["train_images_rel"],
        "test_images": root / cfg["paths"]["test_images_rel"],
        "train_labels": root / cfg["paths"]["train_labels_rel"],
        "sample_submission": root / cfg["paths"]["sample_submission_rel"],
    }


def load_train_labels(labels_json: str | Path) -> Dict[str, List[dict]]:
    """Load labels_train.json and return mapping stem -> list of box dicts."""
    with open(labels_json, "r", encoding="utf-8") as f:
        raw = json.load(f)
    parsed: Dict[str, List[dict]] = {}
    for key, payload in raw.items():
        stem = Path(key).stem
        parsed[stem] = payload.get("labels", [])
    return parsed


def yolo_to_xyxy_norm(
    xc: float, yc: float, w: float, h: float, clamp: bool = True
) -> Tuple[float, float, float, float]:
    x1 = xc - w / 2.0
    y1 = yc - h / 2.0
    x2 = xc + w / 2.0
    y2 = yc + h / 2.0
    if clamp:
        x1 = float(np.clip(x1, 0.0, 1.0))
        y1 = float(np.clip(y1, 0.0, 1.0))
        x2 = float(np.clip(x2, 0.0, 1.0))
        y2 = float(np.clip(y2, 0.0, 1.0))
    return x1, y1, x2, y2


def xyxy_norm_to_yolo(
    x1: float, y1: float, x2: float, y2: float, clamp: bool = True
) -> Tuple[float, float, float, float]:
    if clamp:
        x1 = float(np.clip(x1, 0.0, 1.0))
        y1 = float(np.clip(y1, 0.0, 1.0))
        x2 = float(np.clip(x2, 0.0, 1.0))
        y2 = float(np.clip(y2, 0.0, 1.0))
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    xc = x1 + w / 2.0
    yc = y1 + h / 2.0
    return xc, yc, w, h


def yolo_to_coco_bbox(
    xc: float, yc: float, w: float, h: float, img_w: int = IMG_WIDTH, img_h: int = IMG_HEIGHT
) -> List[float]:
    x1, y1, x2, y2 = yolo_to_xyxy_norm(xc, yc, w, h, clamp=True)
    return [x1 * img_w, y1 * img_h, (x2 - x1) * img_w, (y2 - y1) * img_h]


def extract_domain_features(img_path: str | Path) -> Dict[str, float]:
    """Compute lightweight grayscale statistics capturing background domain (tray/white/dark)."""
    with Image.open(img_path) as im:
        gray = np.asarray(im.convert("L"), dtype=np.float32)

    h, w = gray.shape
    # Sample border strip (outer 10%) where instruments rarely dominate
    by, bx = max(1, int(0.1 * h)), max(1, int(0.1 * w))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:by, :] = True
    border_mask[-by:, :] = True
    border_mask[:, :bx] = True
    border_mask[:, -bx:] = True
    border = gray[border_mask]

    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    edge_density = float(0.5 * (np.mean(gx > 20.0) + np.mean(gy > 20.0)))
    grad_mean = float(0.5 * (np.mean(gx) + np.mean(gy)))

    return {
        "width": float(w),
        "height": float(h),
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "p10": float(np.percentile(gray, 10)),
        "p50": float(np.percentile(gray, 50)),
        "p90": float(np.percentile(gray, 90)),
        "border_mean": float(border.mean()),
        "border_std": float(border.std()),
        "frac_dark": float(np.mean(gray < 45.0)),
        "frac_bright": float(np.mean(gray > 235.0)),
        "edge_density": edge_density,
        "grad_mean": grad_mean,
        "file_bytes": float(os.path.getsize(img_path)),
    }


def cluster_visual_domains(df, n_clusters: int = 3, seed: int = 42):
    """Cluster images into dark_matte, metal_tray, white_matte using standardized image stats."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    feat_cols = ["mean", "std", "border_mean", "border_std", "frac_dark", "frac_bright", "edge_density"]
    x = StandardScaler().fit_transform(df[feat_cols].values)
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=20)
    raw_labels = km.fit_predict(x)

    # Order clusters deterministically by mean intensity:
    # darkest -> dark_matte, middle -> metal_tray, brightest -> white_matte
    cluster_means = {c: float(df.loc[raw_labels == c, "mean"].mean()) for c in range(n_clusters)}
    ordered = sorted(cluster_means, key=lambda c: cluster_means[c])
    name_order = ["dark_matte", "metal_tray", "white_matte"] if n_clusters == 3 else [f"domain_{i}" for i in range(n_clusters)]
    label_map = {c: name_order[i] for i, c in enumerate(ordered)}
    return [label_map[c] for c in raw_labels]


def build_coco_ground_truth(
    stems: List[str],
    labels_by_stem: Dict[str, List[dict]],
    out_path: str | Path,
    images_dir: Optional[Path] = None,
    img_w: int = IMG_WIDTH,
    img_h: int = IMG_HEIGHT,
) -> dict:
    """Write COCO-format ground-truth JSON with deterministic integer image_id = index + 1."""
    categories = [
        {"id": cid, "name": cname, "supercategory": "surgical_instrument"}
        for cid, cname in sorted(CLASS_NAMES.items())
    ]
    images = []
    annotations = []
    ann_id = 1
    for idx, stem in enumerate(sorted(stems)):
        image_id = idx + 1
        w, h = img_w, img_h
        if images_dir is not None:
            img_path = images_dir / f"{stem}.jpg"
            if img_path.exists():
                with Image.open(img_path) as im:
                    w, h = im.size
        images.append(
            {
                "id": image_id,
                "file_name": f"{stem}.jpg",
                "stem": stem,
                "width": int(w),
                "height": int(h),
            }
        )
        for box in labels_by_stem.get(stem, []):
            bbox = yolo_to_coco_bbox(
                float(box["x_center"]),
                float(box["y_center"]),
                float(box["width"]),
                float(box["height"]),
                img_w=w,
                img_h=h,
            )
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": int(box["class"]),
                    "bbox": [round(v, 4) for v in bbox],
                    "area": round(float(bbox[2] * bbox[3]), 4),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco = {"images": images, "annotations": annotations, "categories": categories}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(coco, f, indent=2)
    return coco


def _safe_link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(src, dst)
    except FileExistsError:
        return
    except OSError:
        try:
            shutil.copy2(src, dst)
        except (FileExistsError, shutil.SameFileError):
            return


def build_yolo_fold_dataset(
    fold: int,
    folds_df,
    train_images_dir: Path,
    labels_by_stem: Dict[str, List[dict]],
    out_root: str | Path,
) -> Path:
    """Create Ultralytics directory layout & data.yaml for a single CV fold."""
    fold_dir = Path(out_root) / f"fold_{fold}"
    for split in ("train", "val"):
        (fold_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (fold_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    for _, row in folds_df.iterrows():
        stem = str(row["image_id"])
        split = "val" if int(row["fold"]) == fold else "train"
        src_img = train_images_dir / f"{stem}.jpg"
        dst_img = fold_dir / "images" / split / f"{stem}.jpg"
        _safe_link_or_copy(src_img, dst_img)

        dst_lbl = fold_dir / "labels" / split / f"{stem}.txt"
        if not dst_lbl.exists():
            lines = []
            for b in labels_by_stem.get(stem, []):
                lines.append(
                    f"{int(b['class'])} {float(b['x_center']):.6f} {float(b['y_center']):.6f} "
                    f"{float(b['width']):.6f} {float(b['height']):.6f}"
                )
            tmp_lbl = dst_lbl.with_name(f"{dst_lbl.name}.tmp.{os.getpid()}")
            tmp_lbl.write_text("\n".join(lines), encoding="utf-8")
            os.replace(tmp_lbl, dst_lbl)

    yaml_path = fold_dir / "data.yaml"
    data_cfg = {
        "path": str(fold_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(CLASS_NAMES),
        "names": dict(sorted(CLASS_NAMES.items())),
    }
    tmp_yaml = yaml_path.with_name(f"{yaml_path.name}.tmp.{os.getpid()}")
    with open(tmp_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_cfg, f, sort_keys=False)
    os.replace(tmp_yaml, yaml_path)
    return yaml_path
