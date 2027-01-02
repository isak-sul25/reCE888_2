"""Fuse pre-computed per-fold test predictions, validate schema, check domain shift & bundle outputs."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data_utils import extract_domain_features, get_dataset_paths, load_train_labels, load_yaml
from .export_submission import format_submission_dict
from .io_utils import atomic_write_json, read_json_or_gz
from .validate_submission import validate_submission
from .wbf_utils import fuse_predictions_wbf


def _load_or_fuse_model_test_preds(
    model_id: str,
    work_dir: Path,
    test_img_dir: Path,
    test_stems: List[str],
    min_conf: float = 0.001,
    max_det: int = 100,
    max_pre_wbf: int = 50,
) -> Dict[str, List[dict]]:
    test_dir = work_dir / "test_preds"
    by_stem: Dict[str, Path] = {}
    for p in sorted(test_dir.glob(f"test_{model_id}_fold*.json")):
        by_stem[p.stem] = p
    for p in sorted(test_dir.glob(f"test_{model_id}_fold*.json.gz")):
        by_stem[p.name[:-8]] = p  # prefer .json.gz if both exist
    paths = [by_stem[k] for k in sorted(by_stem.keys())]

    fp_list = []
    if paths:
        for p in paths:
            raw = read_json_or_gz(p)
            fp_list.append({s: sorted(v, key=lambda d: float(d["score"]), reverse=True)[:max_pre_wbf] for s, v in raw.items()})
    else:
        # Fallback: live GPU inference from saved weights if test_preds were not hydrated
        import gc
        import torch
        weights_dir = work_dir / "weights"
        cfg_path = Path("configs") / f"{model_id}.yaml"
        m_cfg = load_yaml(cfg_path) if cfg_path.exists() else {}
        if "fasterrcnn" in model_id:
            from .train_frcnn import build_frcnn, _infer_stems
            wpaths = sorted(weights_dir.glob(f"{model_id}_fold*_best.pth"))
            if not wpaths:
                raise FileNotFoundError(f"No test_preds or weights found for {model_id}")
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            for wp in wpaths:
                m = build_frcnn(m_cfg.get("training", {}), m_cfg.get("inference", {}), num_classes=int(m_cfg.get("num_classes", 5))).to(device)
                m.load_state_dict(torch.load(wp, map_location=device))
                raw = _infer_stems(m, test_img_dir, test_stems, device=device, batch=8)
                fp_list.append({s: sorted(v, key=lambda d: float(d["score"]), reverse=True)[:max_pre_wbf] for s, v in raw.items()})
                del m; gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        else:
            from ultralytics import RTDETR, YOLO
            from .train_ultralytics import predict_ultralytics_stems
            arch = str(m_cfg.get("arch", "rtdetr" if "rtdetr" in model_id else "yolo"))
            imgsz = int(m_cfg.get("training", {}).get("imgsz", 800 if "800" in model_id else 640))
            wpaths = sorted(weights_dir.glob(f"{model_id}_fold*_best.pt"))
            if not wpaths:
                raise FileNotFoundError(f"No test_preds or weights found for {model_id}")
            for wp in wpaths:
                m = RTDETR(str(wp)) if arch == "rtdetr" else YOLO(str(wp))
                raw = predict_ultralytics_stems(m, test_img_dir, test_stems, imgsz=imgsz, conf=min_conf, max_det=max_det)
                fp_list.append({s: sorted(v, key=lambda d: float(d["score"]), reverse=True)[:max_pre_wbf] for s, v in raw.items()})
                del m; gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    if len(fp_list) == 1:
        return fp_list[0]
    return fuse_predictions_wbf(fp_list, test_stems, iou_thr=0.55, skip_box_thr=min_conf, conf_type="avg", max_det=max_det)


def _score_test_domains(domain_model_path: Path, test_img_dir: Path, test_stems: List[str]) -> Dict[str, int]:
    dm = read_json_or_gz(domain_model_path)
    cols = dm["feature_cols"]
    mu = np.asarray(dm["scaler_mean"], dtype=np.float64)
    sc = np.asarray(dm["scaler_scale"], dtype=np.float64)
    cents = np.asarray(dm["centroids"], dtype=np.float64)
    names = dm["label_names"]
    counts = Counter()
    for s in test_stems:
        feats = extract_domain_features(test_img_dir / f"{s}.jpg")
        x = (np.asarray([feats[c] for c in cols], dtype=np.float64) - mu) / np.maximum(sc, 1e-12)
        cid = int(np.argmin(np.sum((cents - x[None, :]) ** 2, axis=1)))
        counts[names[cid]] += 1
    return dict(sorted(counts.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export, validate, and bundle CE888 test predictions.")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--output-name", default=None)
    parser.add_argument("--min-conf", type=float, default=0.001)
    parser.add_argument("--max-det", type=int, default=100)
    parser.add_argument("--disp-conf", type=float, default=0.25)
    parser.add_argument("--bundle-zip", default=None)
    args = parser.parse_args()

    ds_cfg = load_yaml(args.dataset_config)
    paths = get_dataset_paths(ds_cfg)
    work_dir = Path(args.work_dir)
    metrics_dir = work_dir / "metrics"
    fig_dir = work_dir / "figures"
    sub_dir = work_dir / "submission"
    test_dir = work_dir / "test_preds"
    for d in (metrics_dir, fig_dir, sub_dir):
        d.mkdir(parents=True, exist_ok=True)

    output_name = args.output_name or str(ds_cfg["submission"]["default_filename"])
    test_stems = sorted(p.stem for p in paths["test_images"].glob("*.jpg"))
    win = read_json_or_gz(metrics_dir / "winning_strategy.json")

    if win["strategy"] == "wbf_cross_family" and win.get("best_wbf"):
        bw = win["best_wbf"]
        m_preds = [_load_or_fuse_model_test_preds(m, work_dir, paths["test_images"], test_stems, args.min_conf, args.max_det) for m in bw["models"]]
        final_preds = fuse_predictions_wbf(
            m_preds, test_stems, weights=bw["weights"], iou_thr=bw["iou_thr"],
            skip_box_thr=bw["skip_box_thr"], conf_type=bw["conf_type"], max_det=args.max_det,
        )
    else:
        final_preds = _load_or_fuse_model_test_preds(str(win["selected_single_model"]), work_dir, paths["test_images"], test_stems, args.min_conf, args.max_det)

    submission = format_submission_dict(
        final_preds, test_stems, min_conf=args.min_conf, max_det=args.max_det,
        round_coords=int(ds_cfg["submission"].get("round_coords", 6)),
        round_conf=int(ds_cfg["submission"].get("round_conf", 6)),
    )
    sub_path = sub_dir / output_name
    atomic_write_json(sub_path, submission, indent=2)

    ok, val_report = validate_submission(sub_path, test_images_dir=paths["test_images"], expected_count=len(test_stems), disp_conf=args.disp_conf)
    atomic_write_json(sub_dir / "validation_report.json", val_report)
    if not ok:
        raise RuntimeError(f"Submission validation failed: {json.dumps(val_report['errors'][:10])}")

    # Test domain distribution shift check
    dm_path = metrics_dir / "domain_model.json"
    if dm_path.exists():
        test_dom = _score_test_domains(dm_path, paths["test_images"], test_stems)
        atomic_write_json(metrics_dir / "test_domain_distribution.json", test_dom)

    # Train GT vs test predicted class balance plot
    labels_by_stem = load_train_labels(paths["train_labels"])
    tr_cls = Counter(int(b["class"]) for v in labels_by_stem.values() for b in v)
    te_cls = {int(k): int(v) for k, v in val_report["class_counts_at_disp_conf"].items()}
    tr_tot, te_tot = max(1, sum(tr_cls.values())), max(1, sum(te_cls.values()))
    fig, ax = plt.subplots(figsize=(7, 4))
    xc = np.arange(4)
    ax.bar(xc - 0.18, [tr_cls[c] / tr_tot for c in range(4)], 0.36, label="Train GT", color="#4c72b0")
    ax.bar(xc + 0.18, [te_cls.get(c, 0) / te_tot for c in range(4)], 0.36, label=f"Test Pred (conf≥{args.disp_conf})", color="#dd8452")
    ax.set_xticks(xc)
    ax.set_xticklabels(["Bistoury", "Forceps", "Str. Sciss.", "Curv. Sciss."])
    ax.set_ylabel("Proportion")
    ax.set_title("Train GT vs Test Predicted Class Balance")
    ax.legend()
    plt.tight_layout()
    fig.savefig(fig_dir / "test_vs_train_distribution.png", dpi=200)
    plt.close(fig)

    # Package lightweight outputs bundle (NO weights, NO .json.gz)
    bundle_dir = work_dir / "_sync_bundle"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("metrics", "figures", "submission", "configs_resolved"):
        src = work_dir / sub
        if src.exists():
            shutil.copytree(src, bundle_dir / sub)
    folds_src = metrics_dir / "folds.csv"
    if folds_src.exists():
        (bundle_dir / "splits").mkdir(exist_ok=True)
        shutil.copy2(folds_src, bundle_dir / "splits" / "folds.csv")

    zip_base = Path(args.bundle_zip) if args.bundle_zip else (work_dir.parent / "ce888_outputs_bundle")
    zip_out = shutil.make_archive(str(zip_base), "zip", str(bundle_dir))
    shutil.rmtree(bundle_dir, ignore_errors=True)
    print(f"[DONE] Validation PASSED ({len(submission)} keys) | Bundle: {zip_out}")


if __name__ == "__main__":
    main()
