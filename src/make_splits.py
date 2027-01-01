"""Deterministic 5-fold stratified split with visual domain clustering & near-dup audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from . import NUM_CLASSES
from .data_utils import (
    build_coco_ground_truth,
    cluster_visual_domains,
    extract_domain_features,
    get_dataset_paths,
    load_train_labels,
    load_yaml,
)


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_phash_dict(img_dir: Path, stems: List[str]) -> Dict[str, "object"]:
    import imagehash

    phashes = {}
    for stem in tqdm(stems, desc=f"phash {img_dir.parent.parent.name}", leave=False):
        with Image.open(img_dir / f"{stem}.jpg") as im:
            phashes[stem] = imagehash.phash(im.convert("L"))
    return phashes


def find_near_duplicate_groups(
    stems: List[str], phashes: Dict[str, object], max_dist: int = 4
) -> Tuple[List[int], List[Tuple[str, str, int]]]:
    """Union-find connected components for perceptual hash distance <= max_dist."""
    parent = list(range(len(stems)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    arr = np.array([phashes[s].hash.flatten().astype(np.uint8) for s in stems])
    pairs: List[Tuple[str, str, int]] = []
    # Vectorized pairwise Hamming distance (902 x 902 is tiny and fast)
    for i in range(len(stems)):
        if i + 1 >= len(stems):
            break
        dists = np.sum(arr[i + 1 :] != arr[i], axis=1)
        hits = np.where(dists <= max_dist)[0]
        for h in hits:
            j = i + 1 + int(h)
            union(i, j)
            pairs.append((stems[i], stems[j], int(dists[h])))

    groups = [find(i) for i in range(len(stems))]
    return groups, pairs


def assign_stratified_folds(
    df: pd.DataFrame, n_folds: int = 5, seed: int = 42, group_by_phash: bool = False
) -> np.ndarray:
    """Assign 5 stratified folds balancing classes (0..3), object count {1,2,4}, and domain.

    NOTE: On fixed-background surgical trays, phash<=4 conflates distinct instrument
    layouts on the same embossed steel tray, chaining images into giant components.
    By default we group only when explicitly requested (group_by_phash=True); exact MD5
    uniqueness is verified separately.
    """
    domains = sorted(df["domain"].unique().tolist())
    # Multi-label indicator matrix: classes + n_boxes bucket + domain
    y_cols = []
    for c in range(NUM_CLASSES):
        y_cols.append((df[f"c{c}_count"] > 0).astype(int).values)
    for b in (1, 2, 4):
        y_cols.append((df["n_boxes"] == b).astype(int).values)
    for d in domains:
        y_cols.append((df["domain"] == d).astype(int).values)
    Y = np.column_stack(y_cols)

    has_groups = group_by_phash and (df["dup_group"].nunique() < len(df))
    folds = np.full(len(df), -1, dtype=int)

    if not has_groups:
        try:
            from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

            mskf = MultilabelStratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            for fold, (_, val_idx) in enumerate(mskf.split(np.zeros(len(df)), Y)):
                folds[val_idx] = fold
            return folds
        except ImportError:
            pass

    # Group-aware greedy multi-label stratification (works with or without iterative-stratification)
    rng = np.random.RandomState(seed)
    group_to_indices: Dict[int, List[int]] = defaultdict(list)
    for idx, g in enumerate(df["dup_group"].values):
        group_to_indices[int(g)].append(idx)

    total_targets = Y.sum(axis=0) / float(n_folds)
    fold_counts = np.zeros((n_folds, Y.shape[1]), dtype=float)
    fold_sizes = np.zeros(n_folds, dtype=int)

    # Order groups: largest first, then rarest label presence, deterministic random tie-break
    ordered_groups = list(group_to_indices.items())
    rng.shuffle(ordered_groups)
    ordered_groups.sort(
        key=lambda item: (
            -len(item[1]),
            -int(Y[item[1]][:, 4 + 2].sum()),  # prioritize 4-box scenes
            -int(Y[item[1]].sum()),
        )
    )

    for _, idxs in ordered_groups:
        g_vec = Y[idxs].sum(axis=0)
        best_fold = 0
        best_cost = float("inf")
        for f in range(n_folds):
            # Penalize normalized deviation from per-fold label target + fold size imbalance
            proj = fold_counts[f] + g_vec
            denom = np.maximum(total_targets, 1.0)
            label_cost = float(np.sum(((proj - total_targets) / denom) ** 2))
            size_cost = 0.05 * ((fold_sizes[f] + len(idxs) - len(df) / n_folds) / max(1.0, len(df) / n_folds)) ** 2
            cost = label_cost + size_cost
            if cost < best_cost:
                best_cost = cost
                best_fold = f
        folds[idxs] = best_fold
        fold_counts[best_fold] += g_vec
        fold_sizes[best_fold] += len(idxs)

    return folds


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deterministic 5-fold stratified split & COCO JSONs.")
    parser.add_argument("--config", default="configs/dataset.yaml")
    parser.add_argument("--out-csv", default=None)
    parser.add_argument("--coco-dir", default="outputs/metrics/coco_gt")
    parser.add_argument("--phash-dist", type=int, default=4)
    parser.add_argument("--skip-phash", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    paths = get_dataset_paths(cfg)
    labels_by_stem = load_train_labels(paths["train_labels"])
    train_stems = sorted(p.stem for p in paths["train_images"].glob("*.jpg"))
    test_stems = sorted(p.stem for p in paths["test_images"].glob("*.jpg"))

    rows = []
    for stem in tqdm(train_stems, desc="Extracting train domain features"):
        img_path = paths["train_images"] / f"{stem}.jpg"
        feats = extract_domain_features(img_path)
        boxes = labels_by_stem.get(stem, [])
        c_counts = [sum(1 for b in boxes if int(b["class"]) == c) for c in range(NUM_CLASSES)]
        row = {
            "image_id": stem,
            "md5": _md5(img_path),
            "n_boxes": len(boxes),
            "c0_count": c_counts[0],
            "c1_count": c_counts[1],
            "c2_count": c_counts[2],
            "c3_count": c_counts[3],
            "classes_present": ",".join(str(c) for c in range(NUM_CLASSES) if c_counts[c] > 0),
        }
        row.update(feats)
        rows.append(row)

    df = pd.DataFrame(rows)
    df["domain"] = cluster_visual_domains(
        df,
        n_clusters=cfg["domain_clustering"]["n_clusters"],
        seed=cfg["project"]["seed"],
    )

    near_dup_pairs: List[Tuple[str, str, int]] = []
    train_test_near_dups = 0
    if not args.skip_phash:
        try:
            train_ph = _compute_phash_dict(paths["train_images"], train_stems)
            groups, near_dup_pairs = find_near_duplicate_groups(train_stems, train_ph, max_dist=args.phash_dist)
            df["dup_group"] = groups

            # Audit train vs test near-duplicates (do NOT modify test set — report in paper!)
            test_ph = _compute_phash_dict(paths["test_images"], test_stems)
            tr_arr = np.array([train_ph[s].hash.flatten().astype(np.uint8) for s in train_stems])
            te_arr = np.array([test_ph[s].hash.flatten().astype(np.uint8) for s in test_stems])
            for i in range(len(te_arr)):
                if np.min(np.sum(tr_arr != te_arr[i], axis=1)) <= args.phash_dist:
                    train_test_near_dups += 1
        except ImportError:
            print("WARNING: imagehash not installed; skipping perceptual hash near-duplicate audit.")
            df["dup_group"] = np.arange(len(df))
    else:
        df["dup_group"] = np.arange(len(df))

    # Audit exact MD5 duplicates within test
    test_md5_map: Dict[str, List[str]] = defaultdict(list)
    for stem in tqdm(test_stems, desc="MD5 audit test", leave=False):
        test_md5_map[_md5(paths["test_images"] / f"{stem}.jpg")].append(stem)
    test_exact_dups = [v for v in test_md5_map.values() if len(v) > 1]

    n_folds = int(cfg["project"]["n_folds"])
    df["fold"] = assign_stratified_folds(df, n_folds=n_folds, seed=int(cfg["project"]["seed"]))

    out_csv = Path(args.out_csv or cfg["paths"]["splits_csv"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    save_cols = [
        "image_id", "fold", "domain", "n_boxes",
        "c0_count", "c1_count", "c2_count", "c3_count",
        "classes_present", "dup_group", "md5",
        "mean", "std", "border_mean", "edge_density", "frac_dark", "frac_bright", "file_bytes",
    ]
    df[save_cols].to_csv(out_csv, index=False)

    # Build COCO ground truth JSONs (overall + per fold)
    coco_dir = Path(args.coco_dir)
    coco_dir.mkdir(parents=True, exist_ok=True)
    build_coco_ground_truth(train_stems, labels_by_stem, coco_dir / "instances_all_train.json", paths["train_images"])
    for f in range(n_folds):
        val_stems = df.loc[df["fold"] == f, "image_id"].tolist()
        build_coco_ground_truth(val_stems, labels_by_stem, coco_dir / f"instances_val_fold{f}.json", paths["train_images"])

    audit = {
        "n_train": len(df),
        "n_test": len(test_stems),
        "n_folds": n_folds,
        "phash_max_dist": args.phash_dist,
        "train_near_dup_pairs": len(near_dup_pairs),
        "train_near_dup_examples": near_dup_pairs[:10],
        "train_test_near_dups_phash": int(train_test_near_dups),
        "test_exact_dup_groups": test_exact_dups,
        "domain_counts": df["domain"].value_counts().to_dict(),
        "fold_summary": {
            str(f): {
                "images": int((df["fold"] == f).sum()),
                "boxes": int(df.loc[df["fold"] == f, "n_boxes"].sum()),
                "boxes_4obj": int(((df["fold"] == f) & (df["n_boxes"] == 4)).sum()),
                "c0": int(df.loc[df["fold"] == f, "c0_count"].sum()),
                "c1": int(df.loc[df["fold"] == f, "c1_count"].sum()),
                "c2": int(df.loc[df["fold"] == f, "c2_count"].sum()),
                "c3": int(df.loc[df["fold"] == f, "c3_count"].sum()),
                "domains": df.loc[df["fold"] == f, "domain"].value_counts().to_dict(),
            }
            for f in range(n_folds)
        },
    }
    audit_path = Path("outputs/metrics/split_audit.json")
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print(f"Saved split CSV to {out_csv} and audit summary to {audit_path}")
    print(json.dumps(audit["fold_summary"], indent=2))


if __name__ == "__main__":
    main()
