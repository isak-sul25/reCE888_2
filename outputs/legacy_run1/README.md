# Legacy Run 1 Archive (`outputs/legacy_run1/`)

These lightweight files are archived from an early exploratory Kaggle execution (`partial/`, ignored by Git) strictly for provenance and exploratory rotation analysis.

**Important:** Do **not** mix these metrics into the main Tier 1 / Tier 2 benchmark tables.

- `m0_yolo11s_baseline`: ran for 75 epochs (still improving at epoch 75/75; 4/5 folds peaked on the final epoch).
- `m1_yolo11s_domain_aug` (`degrees=25`, `shear=2`, `mixup=0.1`, `AdamW`, 90 epochs) and `m2_yolo11m_960` (80 epochs): confounded multi-factor augmentation/optimizer changes, and the custom Albumentations hook was not verified as active.
- `m3_rtdetr_l_640`: completed 4/5 folds before Kaggle timed out during fold 4.
- **Only `splits/folds.csv` (MD5 `dff95541bbfdf1d44d33fd1ab7271c46`) is reused** in the canonical Tier 1 / Tier 2 pipeline.
