"""Single-fold Ultralytics trainer (YOLO11 & RT-DETR) driven solely by YAML configs."""

from __future__ import annotations

import argparse
import gc
import shutil
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

from .data_utils import build_yolo_fold_dataset, get_dataset_paths, load_train_labels, load_yaml
from .io_utils import (
    append_progress_log,
    atomic_copy_file,
    atomic_write_gzip_json,
    atomic_write_json,
    atomic_write_text,
    is_fold_complete,
    verify_locked_folds,
)


def _build_albumentations_list(spec: dict) -> list:
    import albumentations as A

    return [
        A.CLAHE(clip_limit=float(spec.get("clahe_clip_limit", 2.0)), p=float(spec.get("clahe_p", 0.25))),
        A.RandomBrightnessContrast(
            brightness_limit=float(spec.get("brightness_limit", 0.25)),
            contrast_limit=float(spec.get("contrast_limit", 0.25)),
            p=float(spec.get("brightness_contrast_p", 0.4)),
        ),
        A.RandomGamma(gamma_limit=(75, 130), p=float(spec.get("gamma_p", 0.3))),
        A.GaussNoise(p=float(spec.get("gauss_noise_p", 0.2))),
        A.MedianBlur(blur_limit=3, p=float(spec.get("median_blur_p", 0.1))),
    ]


def _dump_transforms_recursive(obj, depth: int = 0) -> List[str]:
    pad = "  " * depth
    lines: List[str] = []
    if obj is None:
        return lines
    if isinstance(obj, (list, tuple)):
        for item in obj:
            lines.extend(_dump_transforms_recursive(item, depth))
        return lines
    lines.append(f"{pad}- {type(obj).__name__}: {repr(obj)[:200]}")
    for attr in ("transforms", "transform"):
        child = getattr(obj, attr, None)
        if child is not None and child is not obj:
            lines.extend(_dump_transforms_recursive(child, depth + 1))
    return lines


def _attach_albu_fallback(trainer, spec: dict) -> bool:
    """Fallback recursive hook for Ultralytics versions without official augmentations= arg."""
    import albumentations as A

    attached = False
    try:
        from ultralytics.data.augment import Albumentations as UltraAlbu

        def _walk(node):
            nonlocal attached
            if node is None:
                return
            if isinstance(node, UltraAlbu) and getattr(node, "transform", None) is not None:
                node.transform = A.Compose(
                    _build_albumentations_list(spec),
                    bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]),
                )
                attached = True
                return
            if isinstance(node, (list, tuple)):
                for item in node:
                    _walk(item)
                return
            child = getattr(node, "transforms", None)
            if child is not None and child is not node:
                _walk(child)

        ds = getattr(getattr(trainer, "train_loader", None), "dataset", None)
        _walk(getattr(ds, "transforms", None))
    except Exception as exc:
        print(f"[Albu] Fallback hook error: {exc}")
    return attached


def predict_ultralytics_stems(
    model_obj, img_dir: Path, stems: List[str], imgsz: int, conf: float = 0.001, iou: float = 0.65, max_det: int = 100, batch: int = 16
) -> Dict[str, List[dict]]:
    img_paths = [str(img_dir / f"{s}.jpg") for s in stems]
    out: Dict[str, List[dict]] = {}
    device = 0 if torch.cuda.is_available() else "cpu"
    for i in range(0, len(img_paths), batch):
        results = model_obj.predict(
            source=img_paths[i : i + batch],
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            verbose=False,
            device=device,
        )
        for s, res in zip(stems[i : i + batch], results):
            items: List[dict] = []
            if res.boxes is not None and len(res.boxes) > 0:
                for b, sc, cid in zip(
                    res.boxes.xyxyn.cpu().numpy(),
                    res.boxes.conf.cpu().numpy(),
                    res.boxes.cls.cpu().numpy(),
                ):
                    items.append(
                        {
                            "class": int(cid),
                            "x1": float(np.clip(b[0], 0.0, 1.0)),
                            "y1": float(np.clip(b[1], 0.0, 1.0)),
                            "x2": float(np.clip(b[2], 0.0, 1.0)),
                            "y2": float(np.clip(b[3], 0.0, 1.0)),
                            "score": float(np.clip(sc, 0.0, 1.0)),
                        }
                    )
            out[s] = items
    return out


def _measure_efficiency(model_obj, img_dir: Path, stems: List[str], imgsz: int) -> dict:
    params = sum(p.numel() for p in model_obj.model.parameters())
    gflops = None
    try:
        info = model_obj.info(verbose=False)
        if isinstance(info, (list, tuple)) and len(info) >= 4:
            gflops = float(info[3])
    except Exception:
        pass
    sample_paths = [str(img_dir / f"{s}.jpg") for s in stems[:50]]
    device = 0 if torch.cuda.is_available() else "cpu"
    # Warmup
    if sample_paths:
        model_obj.predict(source=sample_paths[:2], imgsz=imgsz, verbose=False, device=device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for p in sample_paths:
        model_obj.predict(source=p, imgsz=imgsz, verbose=False, device=device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt_sec = max(1e-6, time.perf_counter() - t0)
    ms_per_img = 1000.0 * dt_sec / max(1, len(sample_paths))
    return {
        "params_m": round(params / 1e6, 3),
        "gflops": round(gflops, 3) if gflops is not None else None,
        "latency_ms_per_img": round(ms_per_img, 2),
        "fps": round(1000.0 / max(1e-6, ms_per_img), 2),
        "n_bench_imgs": len(sample_paths),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a single Ultralytics fold from YAML config.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--epochs-override", type=int, default=None)
    parser.add_argument("--deterministic-override", choices=["true", "false"], default=None)
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    from ultralytics import RTDETR, YOLO

    ds_cfg = load_yaml(args.dataset_config)
    m_cfg = load_yaml(args.config)
    model_id = str(m_cfg["id"])
    arch = str(m_cfg.get("arch", "yolo"))
    weights = str(m_cfg["model"])
    seed = int(m_cfg.get("seed", ds_cfg["project"]["seed"]))
    fold = int(args.fold)

    work_dir = Path(args.work_dir)
    for sub in ("weights", "oof_preds", "test_preds", "curves", "configs_resolved", "metrics", "runs_tmp", "yolo_folds"):
        (work_dir / sub).mkdir(parents=True, exist_ok=True)

    paths = get_dataset_paths(ds_cfg)
    folds_csv = Path(ds_cfg["paths"]["splits_csv"])
    verify_locked_folds(folds_csv, str(ds_cfg["project"]["expected_folds_md5"]))
    folds_df = pd.read_csv(folds_csv)
    labels_by_stem = load_train_labels(paths["train_labels"])
    test_stems = sorted(p.stem for p in paths["test_images"].glob("*.jpg"))
    val_stems = sorted(folds_df.loc[folds_df["fold"] == fold, "image_id"].astype(str).tolist())

    if not args.force and is_fold_complete(
        work_dir,
        model_id,
        fold,
        family="ultralytics",
        expected_test_count=len(test_stems),
        require_test_preds=False,
        allow_epochs_override=bool(args.epochs_override is not None),
    ):
        print(f"[SKIP-TRAIN] {model_id} fold {fold} already trained; weights + OOF intact.")
        return

    tr_cfg = dict(m_cfg["training"])
    inf_cfg = dict(m_cfg["inference"])
    use_albu = bool(tr_cfg.pop("albumentations", False))
    albu_spec = tr_cfg.pop("albumentations_spec", None) or {}

    if args.epochs_override is not None:
        tr_cfg["epochs"] = int(args.epochs_override)
    if args.deterministic_override is not None:
        tr_cfg["deterministic"] = args.deterministic_override == "true"

    data_yaml = build_yolo_fold_dataset(fold, folds_df, paths["train_images"], labels_by_stem, work_dir / "yolo_folds")
    model = RTDETR(weights) if arch == "rtdetr" else YOLO(weights)

    albu_mode = "disabled"
    if use_albu:
        tr_cfg["augmentations"] = _build_albumentations_list(albu_spec)
        albu_mode = "official_augmentations_arg"

    resolved_txt_path = work_dir / "configs_resolved" / f"{model_id}_fold{fold}_transforms.txt"
    hook_state = {"logged": False, "optimizer": "unknown"}

    def _on_train_epoch_start(trainer) -> None:
        if getattr(trainer, "epoch", -1) != 0 or hook_state["logged"]:
            return
        fallback_ok = False
        if albu_mode == "fallback_compose_hook":
            fallback_ok = _attach_albu_fallback(trainer, albu_spec)
        opt = getattr(trainer, "optimizer", None)
        if opt is not None:
            hook_state["optimizer"] = type(opt).__name__
            opt_groups = [
                {"lr": pg.get("lr"), "weight_decay": pg.get("weight_decay"), "momentum": pg.get("momentum")}
                for pg in opt.param_groups[:3]
            ]
        else:
            opt_groups = []
        ds = getattr(getattr(trainer, "train_loader", None), "dataset", None)
        t_lines = _dump_transforms_recursive(getattr(ds, "transforms", None))
        report_lines = [
            f"model_id: {model_id}",
            f"fold: {fold}",
            f"albu_requested: {use_albu}",
            f"albu_mode: {albu_mode}",
            f"albu_fallback_attached: {fallback_ok}",
            f"resolved_optimizer: {hook_state['optimizer']}",
            f"optimizer_param_groups_head: {opt_groups}",
            "transforms:",
            *(t_lines if t_lines else ["  (none inspected)"]),
        ]
        report_text = "\n".join(report_lines) + "\n"
        atomic_write_text(resolved_txt_path, report_text)
        hook_state["logged"] = True
        print(f"[Resolved] {model_id} f{fold} | opt={hook_state['optimizer']} | albu={albu_mode} | n_tf_lines={len(t_lines)}")
        if use_albu and ("GaussNoise" not in report_text or "ToGray" in report_text):
            raise RuntimeError(
                f"Custom Albumentations did not replace defaults for {model_id} fold {fold} "
                f"(expected GaussNoise present and ToGray absent)! Check {resolved_txt_path}"
            )

    model.add_callback("on_train_epoch_start", _on_train_epoch_start)

    run_name = f"{model_id}_fold{fold}"
    run_dir = work_dir / "runs_tmp" / run_name
    t0 = time.time()
    print(f"========== TRAIN | {model_id} | FOLD {fold} | epochs={tr_cfg.get('epochs')} | imgsz={tr_cfg.get('imgsz')} ==========")

    train_kwargs = dict(
        data=str(data_yaml),
        project=str(work_dir / "runs_tmp"),
        name=run_name,
        exist_ok=True,
        seed=seed + fold,
        verbose=False,
        plots=False,
        **tr_cfg,
    )
    try:
        model.train(**train_kwargs)
    except (SyntaxError, TypeError, ValueError) as exc:
        if use_albu and "augmentations" in str(exc):
            print(f"[Albu] Official augmentations= rejected ({exc}); retrying with fallback_compose_hook.")
            train_kwargs.pop("augmentations", None)
            albu_mode = "fallback_compose_hook"
            hook_state["logged"] = False
            hook_state["optimizer"] = "unknown"
            model = RTDETR(weights) if arch == "rtdetr" else YOLO(weights)
            model.add_callback("on_train_epoch_start", _on_train_epoch_start)
            model.train(**train_kwargs)
        else:
            raise

    if not hook_state["logged"] or hook_state["optimizer"] == "unknown":
        raise RuntimeError(
            f"on_train_epoch_start callback did not fire properly for {model_id} fold {fold} "
            f"(logged={hook_state['logged']}, optimizer={hook_state['optimizer']})."
        )

    best_src = run_dir / "weights" / "best.pt"
    best_dst = work_dir / "weights" / f"{model_id}_fold{fold}_best.pt"
    atomic_copy_file(best_src, best_dst)

    args_yaml_src = run_dir / "args.yaml"
    if args_yaml_src.exists():
        atomic_copy_file(args_yaml_src, work_dir / "configs_resolved" / f"{model_id}_fold{fold}_args.yaml")

    best_map_val, best_map50_val, best_ep = None, None, None
    rcsv = run_dir / "results.csv"
    if rcsv.exists():
        atomic_copy_file(rcsv, work_dir / "curves" / f"{model_id}_fold{fold}_results.csv")
        try:
            rdf = pd.read_csv(rcsv)
            rdf.columns = [c.strip() for c in rdf.columns]
            if "metrics/mAP50-95(B)" in rdf.columns:
                best_idx = int(rdf["metrics/mAP50-95(B)"].idxmax())
                best_map_val = float(rdf.loc[best_idx, "metrics/mAP50-95(B)"])
                best_map50_val = float(rdf.loc[best_idx, "metrics/mAP50(B)"])
                best_ep = int(rdf.loc[best_idx, "epoch"]) if "epoch" in rdf.columns else best_idx + 1
        except Exception:
            pass

    shutil.rmtree(run_dir, ignore_errors=True)

    # Save resolved YAML snapshot
    snap = dict(m_cfg)
    snap["resolved_fold"] = fold
    snap["resolved_optimizer"] = hook_state["optimizer"]
    snap["albu_mode"] = albu_mode
    snap["is_epochs_override"] = bool(args.epochs_override is not None)
    atomic_write_text(
        work_dir / "configs_resolved" / f"{model_id}_fold{fold}_config.yaml",
        yaml.safe_dump(snap, sort_keys=False),
    )

    # OOF & immediate test predictions
    best_model = RTDETR(str(best_dst)) if arch == "rtdetr" else YOLO(str(best_dst))
    imgsz = int(tr_cfg["imgsz"])
    oof_preds = predict_ultralytics_stems(
        best_model, paths["train_images"], val_stems, imgsz=imgsz,
        conf=float(inf_cfg["conf"]), iou=float(inf_cfg["iou"]), max_det=int(inf_cfg["max_det"]),
    )
    atomic_write_json(work_dir / "oof_preds" / f"oof_{model_id}_fold{fold}.json", oof_preds, indent=None)

    if not args.skip_test:
        test_preds = predict_ultralytics_stems(
            best_model, paths["test_images"], test_stems, imgsz=imgsz,
            conf=float(inf_cfg["conf"]), iou=float(inf_cfg["iou"]), max_det=int(inf_cfg["max_det"]),
        )
        atomic_write_gzip_json(work_dir / "test_preds" / f"test_{model_id}_fold{fold}.json.gz", test_preds)

    if fold == 0:
        try:
            eff = _measure_efficiency(best_model, paths["train_images"], val_stems, imgsz=imgsz)
            eff["model_id"] = model_id
            atomic_write_json(work_dir / "metrics" / f"efficiency_{model_id}.json", eff)
        except Exception as exc:
            print(f"[WARN] efficiency benchmark skipped: {exc}")

    elapsed_min = round((time.time() - t0) / 60.0, 3)
    rec = {
        "model_id": model_id,
        "fold": fold,
        "family": "ultralytics",
        "arch": arch,
        "epochs": int(tr_cfg.get("epochs", 0)),
        "best_epoch": best_ep,
        "best_mAP50_95_ultra": best_map_val,
        "best_mAP50_ultra": best_map50_val,
        "elapsed_min": elapsed_min,
        "resolved_optimizer": hook_state["optimizer"],
        "albu_mode": albu_mode,
        "status": "done",
    }
    append_progress_log(work_dir, rec)
    print(f"[DONE] {model_id} fold {fold} in {elapsed_min:.2f} min | best_ep={best_ep} | mAP50:95={best_map_val}")

    del model, best_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
