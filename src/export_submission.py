"""Export final test-set predictions strictly matching labels_test_sample.json schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from .data_utils import xyxy_norm_to_yolo


def format_submission_dict(
    preds_by_stem: Dict[str, List[dict]],
    all_test_stems: List[str],
    min_conf: float = 0.001,
    max_det: int = 100,
    round_coords: int = 6,
    round_conf: int = 6,
) -> dict:
    """Convert internal normalized xyxy predictions into exact CE888 submission JSON schema.

    Schema:
      { "<stem>.txt": { "labels": [ { "class": int(0..3), "x_center": float,
                                      "y_center": float, "width": float,
                                      "height": float, "confidence": float } ] } }
    """
    submission = {}
    for stem in sorted(all_test_stems):
        items = [p for p in preds_by_stem.get(stem, []) if float(p["score"]) >= min_conf]
        items.sort(key=lambda p: float(p["score"]), reverse=True)
        items = items[:max_det]

        labels = []
        for p in items:
            cls_id = int(p["class"])
            if cls_id not in (0, 1, 2, 3):
                continue
            xc, yc, w, h = xyxy_norm_to_yolo(
                float(p["x1"]), float(p["y1"]), float(p["x2"]), float(p["y2"]), clamp=True
            )
            if w <= 0.0 or h <= 0.0:
                continue
            labels.append(
                {
                    "class": cls_id,
                    "x_center": round(float(xc), round_coords),
                    "y_center": round(float(yc), round_coords),
                    "width": round(float(w), round_coords),
                    "height": round(float(h), round_coords),
                    "confidence": round(float(np.clip(p["score"], 0.0, 1.0)), round_conf),
                }
            )
        submission[f"{stem}.txt"] = {"labels": labels}
    return submission


def write_submission_json(submission: dict, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(submission, f, indent=2, allow_nan=False)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Format raw normalized xyxy test predictions into CE888 JSON.")
    parser.add_argument("--raw-preds", required=True, help="JSON mapping stem -> list of {class,x1,y1,x2,y2,score}.")
    parser.add_argument("--test-images", required=True, help="Directory containing the 2,107 test .jpg files.")
    parser.add_argument("--out-dir", default="outputs/submission")
    parser.add_argument(
        "--output-name",
        default="sample_submission_test.json",
        help="Output filename (brief cites sample_submission_test.json; zip ships labels_test_sample.json).",
    )
    parser.add_argument("--min-conf", type=float, default=0.001)
    parser.add_argument("--max-det", type=int, default=100)
    args = parser.parse_args()

    with open(args.raw_preds, "r", encoding="utf-8") as f:
        raw_preds = json.load(f)
    test_stems = sorted(p.stem for p in Path(args.test_images).glob("*.jpg"))
    submission = format_submission_dict(
        raw_preds, test_stems, min_conf=args.min_conf, max_det=args.max_det
    )
    out_path = write_submission_json(submission, Path(args.out_dir) / args.output_name)
    print(f"Wrote {len(submission)} test entries to {out_path}")


if __name__ == "__main__":
    main()
