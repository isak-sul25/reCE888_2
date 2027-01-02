"""Single-fold Faster R-CNN ResNet50-FPN v2 trainer driven solely by YAML config."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Dict, List, Optional

import albumentations as A
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from .data_utils import get_dataset_paths, load_train_labels, load_yaml
from .eval_coco import evaluate_coco
from .io_utils import (
    append_progress_log,
    atomic_write_gzip_json,
    atomic_write_json,
    atomic_write_text,
    is_fold_complete,
    verify_locked_folds,
)


def _collate(batch):
    return tuple(zip(*batch))


def _build_albu(aug_cfg: dict) -> A.Compose:
    return A.Compose(
        [
            A.HorizontalFlip(p=float(aug_cfg.get("hflip_p", 0.5))),
            A.VerticalFlip(p=float(aug_cfg.get("vflip_p", 0.5))),
            A.CLAHE(clip_limit=2.0, p=float(aug_cfg.get("clahe_p", 0.25))),
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=float(aug_cfg.get("brightness_contrast_p", 0.4))),
            A.RandomGamma(gamma_limit=(75, 130), p=float(aug_cfg.get("gamma_p", 0.3))),
            A.GaussNoise(p=float(aug_cfg.get("gauss_noise_p", 0.2))),
        ],
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"], min_visibility=0.25),
    )


class SurgicalTrayDS(Dataset):
    def __init__(self, stems: List[str], img_dir: Path, lbls: Dict[str, List[dict]], tf=None, ram_cache: Optional[Dict[str, np.ndarray]] = None):
        self.stems = list(stems)
        self.img_dir = Path(img_dir)
        self.lbls = lbls
        self.tf = tf
        self.ram_cache = ram_cache

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int):
        stem = self.stems[idx]
        if self.ram_cache is not None and stem in self.ram_cache:
            gray = self.ram_cache[stem]
            img = np.repeat(gray[:, :, None], 3, axis=2)
        else:
            img = np.asarray(Image.open(self.img_dir / f"{stem}.jpg").convert("RGB"))
        h, w = img.shape[:2]
        boxes, labels = [], []
        for b in self.lbls.get(stem, []):
            xc, yc, bw, bh = float(b["x_center"]), float(b["y_center"]), float(b["width"]), float(b["height"])
            x1 = float(np.clip((xc - bw / 2.0) * w, 0.0, w - 1.0))
            y1 = float(np.clip((yc - bh / 2.0) * h, 0.0, h - 1.0))
            x2 = float(np.clip((xc + bw / 2.0) * w, x1 + 1.0, w))
            y2 = float(np.clip((yc + bh / 2.0) * h, y1 + 1.0, h))
            boxes.append([x1, y1, x2, y2])
            labels.append(int(b["class"]) + 1)
        if self.tf is not None and boxes:
            aug = self.tf(image=img, bboxes=boxes, labels=labels)
            if aug["bboxes"]:
                img, boxes, labels = aug["image"], aug["bboxes"], aug["labels"]
        return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255.0), {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "stem": stem,
        }


def build_frcnn(tr_cfg: dict, inf_cfg: dict, num_classes: int = 5):
    m = fasterrcnn_resnet50_fpn_v2(
        weights="DEFAULT" if tr_cfg.get("pretrained", True) else None,
        trainable_backbone_layers=int(tr_cfg.get("trainable_backbone_layers", 5)),
        min_size=int(tr_cfg.get("min_size", 640)),
        max_size=int(tr_cfg.get("max_size", 800)),
        box_score_thresh=float(inf_cfg.get("box_score_thresh", 0.001)),
        box_nms_thresh=float(inf_cfg.get("box_nms_thresh", 0.55)),
        box_detections_per_img=int(inf_cfg.get("box_detections_per_img", 100)),
    )
    in_f = m.roi_heads.box_predictor.cls_score.in_features
    m.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes)
    return m


def _infer_stems(model, img_dir: Path, stems: List[str], device, batch: int = 8) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    model.eval()
    with torch.no_grad():
        for i in range(0, len(stems), batch):
            cs = stems[i : i + batch]
            imgs = [
                torch.from_numpy(np.asarray(Image.open(img_dir / f"{s}.jpg").convert("RGB"))).permute(2, 0, 1).float().div(255.0).to(device)
                for s in cs
            ]
            for s, im_t, pred in zip(cs, imgs, model(imgs)):
                h, w = im_t.shape[-2:]
                out[s] = [
                    {
                        "class": int(lb) - 1,
                        "x1": float(np.clip(b[0] / w, 0.0, 1.0)),
                        "y1": float(np.clip(b[1] / h, 0.0, 1.0)),
                        "x2": float(np.clip(b[2] / w, 0.0, 1.0)),
                        "y2": float(np.clip(b[3] / h, 0.0, 1.0)),
                        "score": float(np.clip(sc, 0.0, 1.0)),
                    }
                    for b, sc, lb in zip(pred["boxes"].cpu().numpy(), pred["scores"].cpu().numpy(), pred["labels"].cpu().numpy())
                    if int(lb) - 1 in (0, 1, 2, 3)
                ]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a single Faster R-CNN R50-FPN v2 fold from YAML config.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--epochs-override", type=int, default=None)
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ds_cfg = load_yaml(args.dataset_config)
    m_cfg = load_yaml(args.config)
    model_id = str(m_cfg["id"])
    fold = int(args.fold)
    seed = int(m_cfg.get("seed", ds_cfg["project"]["seed"]))
    tr_cfg = dict(m_cfg["training"])
    inf_cfg = dict(m_cfg["inference"])
    epochs = int(args.epochs_override if args.epochs_override is not None else tr_cfg["epochs"])
    patience = int(tr_cfg.get("patience", 6))
    batch_size = int(tr_cfg.get("batch", 8))
    warmup_ep = int(tr_cfg.get("warmup_epochs", 2))
    eval_start = min(int(tr_cfg.get("eval_start_epoch", 3)), epochs)

    work_dir = Path(args.work_dir)
    for sub in ("weights", "oof_preds", "test_preds", "curves", "configs_resolved", "metrics"):
        (work_dir / sub).mkdir(parents=True, exist_ok=True)

    paths = get_dataset_paths(ds_cfg)
    folds_csv = Path(ds_cfg["paths"]["splits_csv"])
    verify_locked_folds(folds_csv, str(ds_cfg["project"]["expected_folds_md5"]))
    folds_df = pd.read_csv(folds_csv)
    labels_by_stem = load_train_labels(paths["train_labels"])
    test_stems = sorted(p.stem for p in paths["test_images"].glob("*.jpg"))

    if not args.force and is_fold_complete(
        work_dir,
        model_id,
        fold,
        family="torchvision",
        expected_test_count=len(test_stems),
        require_test_preds=False,
        allow_epochs_override=bool(args.epochs_override is not None),
    ):
        print(f"[SKIP-TRAIN] {model_id} fold {fold} already trained; weights + OOF intact.")
        return

    torch.manual_seed(seed + fold)
    np.random.seed(seed + fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    tr_stems = sorted(folds_df.loc[folds_df["fold"] != fold, "image_id"].astype(str).tolist())
    va_stems = sorted(folds_df.loc[folds_df["fold"] == fold, "image_id"].astype(str).tolist())

    ram_cache = None
    if tr_cfg.get("cache_ram", True):
        ram_cache = {s: np.asarray(Image.open(paths["train_images"] / f"{s}.jpg").convert("L")) for s in tr_stems + va_stems}

    tf = _build_albu(tr_cfg.get("aug", {}))
    workers = int(tr_cfg.get("workers", 2))
    dl_kw = {"num_workers": workers, "collate_fn": _collate, "pin_memory": torch.cuda.is_available()}
    if workers > 0:
        dl_kw["persistent_workers"] = True
    tr_loader = DataLoader(SurgicalTrayDS(tr_stems, paths["train_images"], labels_by_stem, tf, ram_cache), batch_size=batch_size, shuffle=True, **dl_kw)
    va_loader = DataLoader(SurgicalTrayDS(va_stems, paths["train_images"], labels_by_stem, None, ram_cache), batch_size=batch_size, shuffle=False, **dl_kw)

    gt_path = work_dir / "coco_gt" / f"instances_val_fold{fold}.json"
    if not gt_path.exists():
        raise FileNotFoundError(f"Missing COCO GT {gt_path}; run src.prepare_data first.")

    model = build_frcnn(tr_cfg, inf_cfg, num_classes=int(m_cfg.get("num_classes", 5))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tr_cfg["lr"]), weight_decay=float(tr_cfg["weight_decay"]))
    if epochs > warmup_ep > 0:
        s1 = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, end_factor=1.0, total_iters=warmup_ep)
        s2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - warmup_ep), eta_min=1e-6)
        sched = torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[s1, s2], milestones=[warmup_ep])
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=1e-6)

    use_amp = bool(tr_cfg.get("amp", True)) and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    grad_clip = float(tr_cfg.get("grad_clip_norm", 10.0))

    # Save resolved config snapshot
    snap = dict(m_cfg)
    snap["resolved_fold"] = fold
    snap["resolved_epochs"] = epochs
    snap["is_epochs_override"] = bool(args.epochs_override is not None)
    snap["resolved_transforms"] = [repr(t) for t in tf.transforms]
    atomic_write_text(work_dir / "configs_resolved" / f"{model_id}_fold{fold}_config.yaml", yaml.safe_dump(snap, sort_keys=False))

    best_pth = work_dir / "weights" / f"{model_id}_fold{fold}_best.pth"
    best_map, best_map50, best_ep, best_oof, wait = -1.0, 0.0, 0, None, 0
    hist = []
    t0 = time.time()
    print(f"========== TRAIN | {model_id} | FOLD {fold} | epochs={epochs} | eval_start={eval_start} ==========")

    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for imgs, tgts in tr_loader:
            imgs_d = [im.to(device, non_blocking=True) for im in imgs]
            tt = [{"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)} for t in tgts]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = sum(model(imgs_d, tt).values())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach().cpu().item()))
        sched.step()
        mean_loss = float(np.mean(losses))

        if ep < eval_start and ep < epochs:
            hist.append({"epoch": ep, "loss": mean_loss, "mAP50_95": np.nan, "mAP50": np.nan})
            print(f"Ep {ep:02d}/{epochs} | loss={mean_loss:.4f} | (eval skipped until ep {eval_start})")
            continue

        model.eval()
        ep_oof: Dict[str, List[dict]] = {}
        with torch.no_grad():
            for imgs, tgts in va_loader:
                imgs_d = [im.to(device, non_blocking=True) for im in imgs]
                for tgt, im_t, out in zip(tgts, imgs_d, model(imgs_d)):
                    h, w = im_t.shape[-2:]
                    ep_oof[tgt["stem"]] = [
                        {
                            "class": int(lb) - 1,
                            "x1": float(np.clip(b[0] / w, 0.0, 1.0)),
                            "y1": float(np.clip(b[1] / h, 0.0, 1.0)),
                            "x2": float(np.clip(b[2] / w, 0.0, 1.0)),
                            "y2": float(np.clip(b[3] / h, 0.0, 1.0)),
                            "score": float(np.clip(sc, 0.0, 1.0)),
                        }
                        for b, sc, lb in zip(out["boxes"].cpu().numpy(), out["scores"].cpu().numpy(), out["labels"].cpu().numpy())
                        if int(lb) - 1 in (0, 1, 2, 3)
                    ]
        ev = evaluate_coco(gt_path, ep_oof)
        hist.append({"epoch": ep, "loss": mean_loss, "mAP50_95": ev["mAP50_95"], "mAP50": ev["mAP50"]})
        print(f"Ep {ep:02d}/{epochs} | loss={mean_loss:.4f} | mAP50:95={ev['mAP50_95']:.4f} | mAP50={ev['mAP50']:.4f}")
        if ev["mAP50_95"] > best_map:
            best_map, best_map50, best_ep, best_oof, wait = float(ev["mAP50_95"]), float(ev["mAP50"]), ep, ep_oof, 0
            tmp_pth = best_pth.with_name(f"{best_pth.name}.tmp")
            torch.save(model.state_dict(), tmp_pth)
            tmp_pth.replace(best_pth)
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stop at epoch {ep}.")
                break

    pd.DataFrame(hist).to_csv(work_dir / "curves" / f"{model_id}_fold{fold}_results.csv", index=False)
    atomic_write_json(work_dir / "oof_preds" / f"oof_{model_id}_fold{fold}.json", best_oof or {}, indent=None)

    if not args.skip_test:
        model.load_state_dict(torch.load(best_pth, map_location=device))
        test_preds = _infer_stems(model, paths["test_images"], test_stems, device=device, batch=batch_size)
        atomic_write_gzip_json(work_dir / "test_preds" / f"test_{model_id}_fold{fold}.json.gz", test_preds)

    if fold == 0:
        try:
            params = sum(p.numel() for p in model.parameters())
            model.eval()
            sample = [
                torch.from_numpy(np.asarray(Image.open(paths["train_images"] / f"{s}.jpg").convert("RGB"))).permute(2, 0, 1).float().div(255.0).to(device)
                for s in va_stems[:30]
            ]
            with torch.no_grad():
                if sample:
                    model([sample[0]])
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                ts = time.perf_counter()
                for im_t in sample:
                    model([im_t])
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                ms = 1000.0 * (time.perf_counter() - ts) / max(1, len(sample))
            atomic_write_json(
                work_dir / "metrics" / f"efficiency_{model_id}.json",
                {"model_id": model_id, "params_m": round(params / 1e6, 3), "gflops": None, "latency_ms_per_img": round(ms, 2), "fps": round(1000.0 / max(1e-6, ms), 2), "n_bench_imgs": len(sample)},
            )
        except Exception as exc:
            print(f"[WARN] efficiency benchmark skipped: {exc}")

    elapsed_min = round((time.time() - t0) / 60.0, 3)
    append_progress_log(
        work_dir,
        {
            "model_id": model_id,
            "fold": fold,
            "family": "torchvision",
            "epochs": epochs,
            "best_epoch": best_ep,
            "best_mAP50_95_coco": best_map,
            "best_mAP50_coco": best_map50,
            "elapsed_min": elapsed_min,
            "status": "done",
        },
    )
    print(f"[DONE] {model_id} fold {fold} best mAP50:95={best_map:.4f} in {elapsed_min:.2f} min")

    del model, opt, sched
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
