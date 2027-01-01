"""Strict pure-stdlib validator for CE888 test submission JSON files.

Requires zero external ML dependencies so anyone can verify the final JSON before FASER upload.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

EXPECTED_KEYS = {"class", "x_center", "y_center", "width", "height", "confidence"}
VALID_CLASSES = {0, 1, 2, 3}


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_submission(
    submission_path: str | Path,
    test_images_dir: Optional[str | Path] = None,
    expected_count: int = 2107,
    disp_conf: float = 0.25,
) -> Tuple[bool, Dict[str, object]]:
    errors: List[str] = []
    warnings: List[str] = []

    sub_path = Path(submission_path)
    if not sub_path.exists():
        return False, {"errors": [f"File not found: {sub_path}"], "warnings": []}

    try:
        with open(sub_path, "r", encoding="utf-8") as f:
            data = json.load(
                f,
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant: {c}")),
            )
    except Exception as exc:
        return False, {"errors": [f"Failed to parse JSON strictly: {exc}"], "warnings": []}

    if not isinstance(data, dict):
        return False, {"errors": ["Top-level JSON value must be an object/dict."], "warnings": []}

    sub_keys = set(data.keys())
    if test_images_dir is not None and Path(test_images_dir).exists():
        test_dir = Path(test_images_dir)
        expected_keys = {f"{p.stem}.txt" for p in test_dir.glob("*.jpg")}
        missing = sorted(expected_keys - sub_keys)
        extra = sorted(sub_keys - expected_keys)
        if missing:
            errors.append(f"Missing {len(missing)} test image keys (e.g. {missing[:5]}).")
        if extra:
            errors.append(f"Found {len(extra)} unexpected extra keys (e.g. {extra[:5]}).")
    elif len(data) != expected_count:
        errors.append(f"Expected {expected_count} keys, found {len(data)}.")

    bad_suffix = [k for k in data.keys() if not k.endswith(".txt")]
    if bad_suffix:
        errors.append(f"{len(bad_suffix)} keys do not end with '.txt' (e.g. {bad_suffix[:5]}).")

    class_counts: Counter = Counter()
    disp_class_counts: Counter = Counter()
    disp_boxes_per_img: Counter = Counter()
    total_boxes = 0
    empty_images = 0
    disp_empty_images = 0

    for key, val in data.items():
        if not isinstance(val, dict) or set(val.keys()) != {"labels"}:
            errors.append(f"{key}: value must be dict with exact key 'labels'.")
            if len(errors) > 50:
                break
            continue
        labels = val["labels"]
        if not isinstance(labels, list):
            errors.append(f"{key}: 'labels' must be a list.")
            continue
        if len(labels) == 0:
            empty_images += 1
        disp_n = 0
        for idx, det in enumerate(labels):
            total_boxes += 1
            if not isinstance(det, dict) or set(det.keys()) != EXPECTED_KEYS:
                errors.append(f"{key}[{idx}]: detection must have exact keys {sorted(EXPECTED_KEYS)}.")
                continue
            cls_id = det["class"]
            if not isinstance(cls_id, int) or isinstance(cls_id, bool) or cls_id not in VALID_CLASSES:
                errors.append(f"{key}[{idx}]: invalid class '{cls_id}' (expected int in 0..3).")
            else:
                class_counts[cls_id] += 1

            for field in ("x_center", "y_center", "width", "height", "confidence"):
                v = det[field]
                if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
                    errors.append(f"{key}[{idx}]: '{field}' is not a finite number ({v}).")
                    continue
                fv = float(v)
                if field in ("width", "height"):
                    if not (0.0 < fv <= 1.0):
                        errors.append(f"{key}[{idx}]: '{field}' out of (0, 1] ({fv}).")
                else:
                    if not (0.0 <= fv <= 1.0):
                        errors.append(f"{key}[{idx}]: '{field}' out of [0, 1] ({fv}).")

            if isinstance(det["confidence"], (int, float)) and float(det["confidence"]) >= disp_conf:
                disp_n += 1
                if isinstance(cls_id, int) and cls_id in VALID_CLASSES:
                    disp_class_counts[cls_id] += 1

            if len(errors) > 50:
                errors.append("Stopping detailed error collection after 50 errors.")
                break
        if len(errors) > 50:
            break
        disp_boxes_per_img[disp_n] += 1
        if disp_n == 0:
            disp_empty_images += 1

    # Duplicate-image consistency check
    dup_checks = []
    if test_images_dir is not None and Path(test_images_dir).exists():
        md5_map: Dict[str, List[str]] = defaultdict(list)
        for p in sorted(Path(test_images_dir).glob("*.jpg")):
            md5_map[_md5_file(p)].append(f"{p.stem}.txt")
        for group in md5_map.values():
            if len(group) > 1 and all(g in data for g in group):
                n_dets = [len(data[g]["labels"]) for g in group]
                identical = all(data[g] == data[group[0]] for g in group[1:])
                dup_checks.append({"keys": group, "det_counts": n_dets, "exact_match": identical})
                if not identical:
                    warnings.append(f"Exact duplicate test images {group} have slightly differing predictions.")

    if empty_images > 0.05 * max(1, len(data)):
        warnings.append(f"High empty-image count ({empty_images}/{len(data)}) at raw export threshold.")
    if disp_empty_images > 0.05 * max(1, len(data)):
        warnings.append(f"{disp_empty_images}/{len(data)} images have 0 detections at conf>={disp_conf}.")

    report = {
        "valid": len(errors) == 0,
        "submission_path": str(sub_path),
        "n_keys": len(data),
        "total_boxes_raw": total_boxes,
        "empty_images_raw": empty_images,
        "class_counts_raw": {str(k): int(v) for k, v in sorted(class_counts.items())},
        "display_conf_thr": disp_conf,
        "class_counts_at_disp_conf": {str(k): int(v) for k, v in sorted(disp_class_counts.items())},
        "boxes_per_img_at_disp_conf": {str(k): int(v) for k, v in sorted(disp_boxes_per_img.items())},
        "duplicate_pair_checks": dup_checks,
        "errors": errors,
        "warnings": warnings,
    }
    return len(errors) == 0, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate CE888 test submission JSON strictly.")
    parser.add_argument("--submission", required=True)
    parser.add_argument("--test-images", default=None)
    parser.add_argument("--expected-count", type=int, default=2107)
    parser.add_argument("--disp-conf", type=float, default=0.25)
    parser.add_argument("--report-out", default=None)
    args = parser.parse_args()

    ok, report = validate_submission(
        args.submission,
        test_images_dir=args.test_images,
        expected_count=args.expected_count,
        disp_conf=args.disp_conf,
    )
    if args.report_out:
        out_p = Path(args.report_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
