# CE888 Reassessment — Explainable Multi-Object Detection of Surgical Instruments

Reproducible object detection, cross-family benchmarking, true gradient-based **Grad-CAM** explainability, and IEEE journal reporting for the CE888 (2026–27) reassessment task at the University of Essex.

## Key Dataset Findings (Verified)
- **Images:** 902 training images (1,254 bounding boxes) and 2,107 test images — **all 3,009 images are 640×480 single-channel grayscale JPEGs** (`(640, 480, 1)`).
- **Classes (0–3):** `0` Bistoury (300), `1` Dissection Forceps (306), `2` Straight Scissors (291), `3` Curved Scissor (357).
- **Clutter distribution:** 596 single-object (66.1%), 283 two-object (31.4%), **0 three-object**, 23 four-object scenes (2.5%).
- **Visual domains:** ≥ 3 distinct backgrounds present in both splits — reflective embossed metal surgical trays, white matte grid surfaces, and dark matte surfaces.
- **Duplicates:** 0 exact duplicates in train, 0 train–test filename overlap, **2 exact duplicate image pairs within test**.

> **Important Schema Discrepancy (`sample_submission_test.json` vs `labels_test_sample.json`):**  
> The assignment brief (`Resit_CE888_Jan2027.pdf`, Sec. 7.3 & 9.2) instructs students to match the filename `sample_submission_test.json`, whereas the dataset archive contains `Labels/labels_test_sample.json` (which uses `<stem>.txt` keys, normalized YOLO coordinates, a `"confidence"` float, and a dummy `"class": 4` placeholder). Our exporter defaults to `sample_submission_test.json` with a configurable `--output-name` flag and outputs classes strictly in `0..3`. Confirm the exact expected filename with Dr Haider Raza (`h.raza@essex.ac.uk`) before uploading to FASER. **Upload the PDF report and JSON file separately — never ZIP them together.**

## Repository Structure
```text
├── configs/                # Shared dataset config & M0–M4 model hyperparameters
├── notebooks/              # Standalone Kaggle notebooks (single all-in-one + per-stage)
│   ├── CE888_full_pipeline_kaggle.ipynb   # ★ Recommended: complete end-to-end pipeline
│   ├── 01_eda_and_splits.ipynb
│   ├── 02_train_yolo_and_rtdetr.ipynb
│   ├── 03_train_faster_rcnn.ipynb
│   ├── 04_evaluate_and_wbf.ipynb
│   ├── 05_gradcam_analysis.ipynb
│   └── 06_export_submission.ipynb
├── src/                    # Canonical reusable Python package & CLI scripts
│   ├── data_utils.py       # Label loading, YOLO/COCO conversion, domain feature extraction
│   ├── make_splits.py      # Deterministic 5-fold stratified CV + perceptual near-dup grouping
│   ├── eda.py              # Dataset statistics, visual montages & diagnostic plots
│   ├── eval_coco.py        # Unified pycocotools evaluator, P/R/F1, class AP, confusion matrix
│   ├── wbf_utils.py        # Nested OOF Weighted Boxes Fusion (WBF) tuning & ensembling
│   ├── gradcam_yolo.py     # True gradient-based multi-scale Grad-CAM (P3/P4/P5 raw logits)
│   ├── export_submission.py# Test inference & JSON formatting
│   └── validate_submission.py  # Pure-stdlib strict schema, bounds & duplicate-consistency validator
├── splits/folds.csv        # Committed deterministic 5-fold split (generated in stage 01)
├── outputs/                # Lightweight reproducible artifacts synced from Kaggle
│   ├── metrics/            # Summary tables, per-class AP, WBF ablations, Grad-CAM metrics
│   ├── figures/            # EDA, PR curves, confusion matrices, error grids, Grad-CAM panels
│   └── submission/         # Final JSON + validation_report.json
└── report/                 # Overleaf-ready 5–6 page IEEEtran journal LaTeX bundle
```

## Experimental Matrix (Shared 5-Fold Stratified CV)
All models are evaluated with a **single unified `pycocotools` COCO evaluator** on identical out-of-fold ground truth:
| ID | Architecture | ImgSz | Key Change |
|---|---|---:|---|
| `M0` | `yolo11s.pt` | 640 | Baseline with default Ultralytics augmentations |
| `M1` | `yolo11s.pt` | 640 | Grayscale/metal-tray domain-tuned augs + copy-paste + Albumentations |
| `M2` | `yolo11m.pt` | 960 | Higher capacity & resolution for fine scissor curvature cues |
| `M3` | `rtdetr-l.pt` | 640 | Transformer set-based detector (Hungarian matching, NMS-free) |
| `M4` | `Faster R-CNN ResNet50-FPN v2` | 640–800 | Two-stage anchor-based RPN + RoIAlign reference family |
| `M5` | **WBF Ensemble** | — | Nested-OOF-tuned Weighted Boxes Fusion across folds / families |

## Reproducing the Pipeline

### A. On Kaggle GPU (Recommended — Single All-in-One Notebook)
1. Upload the extracted dataset (`Images/Train/images`, `Images/Test/images`, `Labels/labels_train.json`, `Labels/labels_test_sample.json`) as a **private Kaggle Dataset**.
2. Upload and open **`notebooks/CE888_full_pipeline_kaggle.ipynb`** with Accelerator = **GPU T4 × 2** (or **P100**) and Internet = **ON**, attach your private dataset, and click **Run All**.
   - Use the top **Master Control Panel** cell to toggle individual stages, models (`MODELS_TO_RUN`), or folds (`FOLDS_TO_RUN`, `FRCNN_FOLDS_TO_RUN`) with `RESUME_IF_DONE=True` if you want to split across sessions.
   - *(Alternatively, the 6 individual stage notebooks `01`–`06` remain available if you prefer running stages separately.)*
3. Download **`ce888_outputs_bundle.zip`** from `/kaggle/working/` and extract it into `outputs/` locally (never commit raw weights or raw images).

### B. Locally (CLI Reproduction & Validation)
```bash
pip install -r requirements.txt

# 1. Generate deterministic 5-fold stratified split & COCO JSONs
python -m src.make_splits --config configs/dataset.yaml

# 2. Run EDA plots
python -m src.eda --config configs/dataset.yaml

# 3. Validate any submission JSON (pure stdlib — no ML dependencies required)
python -m src.validate_submission \
  --submission outputs/submission/sample_submission_test.json \
  --test-images CE888-data-resit/CE888-data-resit/Images/Test/images
```

## Grad-CAM Explainability Details
`src/gradcam_yolo.py` implements true gradient-based **Grad-CAM** [Selvaraju et al., 2017] directly on the PyTorch YOLO11 detection model:
- Hooks the **P3 (stride 8), P4 (stride 16), and P5 (stride 32)** neck feature maps feeding the `Detect` head (resolved dynamically).
- Runs a differentiable forward pass bypassing Ultralytics' `no_grad`/NMS wrapper.
- Selects the responsible raw pre-NMS anchor/grid cell $i^*$ matching the target detection and backpropagates its **pre-sigmoid class logit** $y_{i^*}^c$ (with optional post-sigmoid ablation to demonstrate gradient saturation).
- Computes quantitative reliability checks: **Energy-in-Box ratio**, **Pointing Game accuracy**, **weight-randomization sanity check**, and **deletion faithfulness curve**.

## Compiling the IEEE Report
1. Upload the entire `report/` folder to [Overleaf](https://www.overleaf.com/).
2. Fill in your author name/email/affiliation inside `report/main.tex` (or swap in the Essex-provided IEEE template class file if different from standard `IEEEtran`).
3. Compile with `pdfLaTeX` + `BibTeX` and verify **5–6 pages including references** and abstract **≤ 250 words**.
