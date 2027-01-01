# CE888 Reassessment — Explainable Multi-Object Detection of Surgical Instruments

Single-source-of-truth object detection, cross-family benchmarking, detection-specific **Grad-CAM** explainability, and IEEE journal reporting for the CE888 (2026–27) reassessment task at the University of Essex.

## Key Dataset Findings (Verified)
- **Images:** 902 training images (1,254 bounding boxes) and 2,107 test images — all 3,009 are `640×480` single-channel grayscale JPEGs.
- **Classes (`0..3`):** `0` Bistoury (300), `1` Dissection Forceps (306), `2` Straight Scissors (291), `3` Curved Scissor (357).
- **Clutter & overlap:** 596 single-object (66.1%), 283 two-object (31.4%), 0 three-object, 23 four-object scenes (2.5%); 269/421 box pairs overlap with IoU > 0.10 (max IoU = `0.867`).
- **Domains:** 3 inferred backgrounds via luminance/border/edge clustering (`metal_tray`: 630, `dark_matte`: 228, `white_matte`: 44).
- **Duplicates:** 0 exact MD5 duplicates in train, 0 train–test overlap, **2 exact duplicate pairs in test** (`2houhbh0g8`/`hkl16hfqbn` and `de5zk5no0j`/`z5nuumqkuf`).

> **Submission Schema Note:** The brief (`Resit_CE888_Jan2027.pdf`, §7.3 & §9.2) specifies `sample_submission_test.json`, while the dataset zip ships `Labels/labels_test_sample.json`. Our exporter defaults to `sample_submission_test.json` (`--output-name` configurable) with classes strictly in `0..3`. Confirm the exact filename with Dr Haider Raza (`h.raza@essex.ac.uk`) before uploading **two separate uncompressed files** (PDF + JSON) to FASER.

## Repository Structure
```text
├── configs/
│   ├── dataset.yaml                 # Shared paths & pinned folds.csv MD5
│   ├── selection_rule.yaml          # Pre-registered image-level bootstrap & Grad-CAM rule
│   ├── m0_yolo11s_baseline.yaml     # Tier 1: YOLO11s @ 640 (default augs, 120 ep)
│   ├── m1_yolo11s_tight_aug.yaml    # Tier 1: YOLO11s @ 640 (domain-aware recipe, 120 ep)
│   ├── m3_rtdetr_l_640.yaml         # Tier 1: RT-DETR-L @ 640 (60 ep, AdamW)
│   ├── m4_fasterrcnn_r50fpnv2.yaml  # Tier 1: Faster R-CNN R50-FPN v2 (22 ep, RAM-cached)
│   ├── m2_yolo11m_640.yaml          # Tier 2: capacity ablation vs M1
│   ├── m2b_yolo11s_800.yaml         # Tier 2: resolution ablation vs M1
│   └── m1_rot_ablation.yaml         # Tier 2: single-variable degrees=25 ablation
├── src/                             # Single source of truth (all training/eval/XAI CLIs)
│   ├── io_utils.py                  # Atomic writes, MD5 lock check, read-only Kaggle hydrator
│   ├── prepare_data.py              # Locked COCO GT builder, domain model & similarity audit
│   ├── train_ultralytics.py         # Single-fold YOLO11 / RT-DETR trainer (+ gz test preds)
│   ├── train_frcnn.py               # Single-fold Faster R-CNN trainer (+ gz test preds)
│   ├── eval_coco.py                 # Unified pycocotools + fast image-level paired bootstrap
│   ├── evaluate_pipeline.py         # Full OOF eval, nested WBF, bootstrap, deep error logs
│   ├── gradcam_yolo.py              # Multi-scale pre-sigmoid Grad-CAM (+ force_anchor fix)
│   ├── run_gradcam.py               # Multi-fold 16-case Grad-CAM, sanity & deletion audit
│   ├── run_export.py                # Pre-computed test fusion, validation & zip bundler
│   └── validate_submission.py       # Pure-stdlib strict schema & duplicate-pair validator
├── notebooks/
│   └── kaggle_driver.ipynb          # Thin Kaggle T4×2 subprocess driver (5 presets)
├── splits/folds.csv                 # Locked 5-fold split (MD5: dff95541bbfdf1d44d33fd1ab7271c46)
├── outputs/legacy_run1/             # Exploratory Run-1 curves/metrics (NOT mixed in main table)
└── report/                          # IEEEtran journal report (ported to bare_jrnl.tex conventions)
```

## Kaggle Execution Workflow (`notebooks/kaggle_driver.ipynb`)
Run using **Save & Run All** with Accelerator = **GPU T4 × 2** and Internet = **ON**:
1. **`smoke_a`** *(Gate 1A, ~10 min)* — `prepare_data`, 2-epoch `M1` & `M4` fold 0, logs resolved Albumentations transforms & `args.yaml`, checks gzipped test predictions, resume skip, mini eval/Grad-CAM/export.
2. **`benchmark`** *(Gate 1B, ~10 min)* — 3-epoch `M0` throughput benchmark (1 GPU vs. 2 concurrent GPUs).
3. **`tier1_train`** *(~3.5–5 h)* — Early checkpoints (`M0` f0 + `M3` f0 + real-weight Grad-CAM), then remaining 18 Tier 1 folds (`M0, M1, M3, M4`) under a 9.5 h graceful watchdog.
4. **`tier2_train`** *(~2.5–3.5 h, quota permitting)* — `M2` (`yolo11m@640`), `M2b` (`yolo11s@800`), optional `M1_rot`.
5. **`eval_gradcam_export`** *(~20–30 min)* — Unified evaluation, nested 5-fold WBF, image-level paired bootstrap, 16-case Grad-CAM, 2,107-image validation & `ce888_outputs_bundle.zip`.

## Local Validation (Pure Stdlib)
```bash
python -m src.validate_submission --submission outputs/submission/sample_submission_test.json
```
