"""Atomic I/O, locked-split verification, read-only Kaggle input hydration, and run manifests."""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence


def md5_file(path: str | Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_locked_folds(folds_csv: str | Path, expected_md5: str) -> str:
    """Assert that the locked folds.csv exists and matches its pinned MD5."""
    p = Path(folds_csv)
    if not p.exists():
        raise FileNotFoundError(f"Locked folds CSV not found: {p}")
    actual = md5_file(p)
    if actual.lower() != expected_md5.lower():
        raise ValueError(
            f"Locked folds.csv MD5 mismatch for {p}: expected {expected_md5}, got {actual}."
        )
    return actual


def _tmp_path_for(path: Path) -> Path:
    return path.with_name(f"{path.name}.tmp.{os.getpid()}")


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path_for(dst)
    try:
        tmp.write_text(text, encoding=encoding)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dst


def atomic_write_json(path: str | Path, payload: object, indent: Optional[int] = 2) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path_for(dst)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=indent, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dst


def atomic_write_gzip_json(path: str | Path, payload: object) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path_for(dst)
    try:
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"), allow_nan=False)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dst


def atomic_copy_file(src: str | Path, dst: str | Path) -> Path:
    src_p = Path(src)
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path_for(dst_p)
    try:
        shutil.copy2(src_p, tmp)
        os.replace(tmp, dst_p)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dst_p


def read_json_or_gz(path: str | Path) -> object:
    p = Path(path)
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return json.load(f)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def weight_filename(model_id: str, fold: int, family: str) -> str:
    ext = ".pth" if family == "torchvision" else ".pt"
    return f"{model_id}_fold{fold}_best{ext}"


def is_fold_complete(
    work_dir: str | Path,
    model_id: str,
    fold: int,
    family: str = "ultralytics",
    expected_test_count: int = 2107,
    require_test_preds: bool = False,
    min_weight_bytes: int = 1_000_000,
    allow_epochs_override: bool = False,
) -> bool:
    """Validate that a fold's weight, OOF JSON, and optional gzipped test preds are intact."""
    root = Path(work_dir)
    wpath = root / "weights" / weight_filename(model_id, fold, family)
    oof_path = root / "oof_preds" / f"oof_{model_id}_fold{fold}.json"
    test_path_gz = root / "test_preds" / f"test_{model_id}_fold{fold}.json.gz"
    test_path_json = root / "test_preds" / f"test_{model_id}_fold{fold}.json"
    test_path = test_path_gz if test_path_gz.exists() else test_path_json
    cfg_path = root / "configs_resolved" / f"{model_id}_fold{fold}_config.yaml"

    if not allow_epochs_override and cfg_path.exists():
        try:
            import yaml

            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            if bool(cfg.get("is_epochs_override", False)):
                return False
        except Exception:
            return False

    if not wpath.exists() or wpath.stat().st_size < min_weight_bytes:
        return False
    if not oof_path.exists():
        return False
    try:
        oof = read_json_or_gz(oof_path)
        if not isinstance(oof, dict) or len(oof) == 0:
            return False
    except Exception:
        return False

    if require_test_preds:
        if not test_path.exists():
            return False
        try:
            tp = read_json_or_gz(test_path)
            if not isinstance(tp, dict) or len(tp) != expected_test_count:
                return False
        except Exception:
            return False
    return True


def _safe_symlink_readonly(src: Path, dst: Path) -> bool:
    """Symlink an immutable read-only source file; fall back to atomic copy if symlinks fail."""
    if dst.exists() or dst.is_symlink():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src.resolve(), dst)
        return True
    except OSError:
        atomic_copy_file(src, dst)
        return True


def hydrate_from_kaggle_input(
    work_dir: str | Path,
    input_roots: Sequence[str | Path] = ("/kaggle/input",),
) -> Dict[str, int]:
    """Discover prior pipeline artifacts under read-only /kaggle/input roots.

    Immutable large files (weights, test_*.json.gz) are symlinked (never modified in place).
    Lightweight metadata/metrics/OOF/curves are copied atomically into work_dir.
    """
    dst_root = Path(work_dir)
    for sub in ("weights", "test_preds", "oof_preds", "curves", "configs_resolved", "metrics", "coco_gt", "figures"):
        (dst_root / sub).mkdir(parents=True, exist_ok=True)

    counts = {
        "weights_linked": 0,
        "test_preds_linked": 0,
        "oof_copied": 0,
        "curves_copied": 0,
        "configs_copied": 0,
        "metrics_copied": 0,
        "coco_copied": 0,
        "figures_copied": 0,
    }

    symlink_rules: List[tuple[str, str, str]] = [
        ("*_best.pt", "weights", "weights_linked"),
        ("*_best.pth", "weights", "weights_linked"),
        ("test_*.json.gz", "test_preds", "test_preds_linked"),
        ("test_*.json", "test_preds", "test_preds_linked"),
    ]
    copy_rules: List[tuple[str, str, str]] = [
        ("oof_*.json", "oof_preds", "oof_copied"),
        ("*_results.csv", "curves", "curves_copied"),
        ("efficiency_*.json", "metrics", "metrics_copied"),
        ("folds.csv", "metrics", "metrics_copied"),
        ("instances_*.json", "coco_gt", "coco_copied"),
        ("eda_*.png", "figures", "figures_copied"),
        ("*_args.yaml", "configs_resolved", "configs_copied"),
        ("*_transforms.txt", "configs_resolved", "configs_copied"),
        ("*_config.yaml", "configs_resolved", "configs_copied"),
    ]

    for root_str in input_roots:
        root = Path(root_str)
        if not root.exists():
            continue
        for pat, subdir, key in symlink_rules:
            for src in sorted(root.rglob(pat)):
                if not src.is_file():
                    continue
                if any(ex in src.parts for ex in ("legacy_run1", "partial", "ce888_smoke_tmp", "_bench_tmp")):
                    continue
                dst = dst_root / subdir / src.name
                if _safe_symlink_readonly(src, dst):
                    counts[key] += 1
        for pat, subdir, key in copy_rules:
            for src in sorted(root.rglob(pat)):
                if not src.is_file():
                    continue
                if any(ex in src.parts for ex in ("legacy_run1", "partial", "ce888_smoke_tmp", "_bench_tmp")):
                    continue
                dst = dst_root / subdir / src.name
                if not dst.exists():
                    atomic_copy_file(src, dst)
                    counts[key] += 1

    if counts["test_preds_linked"] == 0:
        for root_str in input_roots:
            root = Path(root_str)
            if not root.exists():
                continue
            for tp_dir in root.rglob("test_preds"):
                if tp_dir.is_dir():
                    sample = [p.name for p in sorted(tp_dir.iterdir())[:3]]
                    if sample:
                        print(f"[Hydrate] Found test_preds dir {tp_dir} sample={sample}")
                    break

    return counts


def append_progress_log(work_dir: str | Path, record: dict) -> Path:
    """Append a flushed JSONL record to work_dir/metrics/progress_log.jsonl."""
    log_path = Path(work_dir) / "metrics" / "progress_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(), **record}
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, allow_nan=False) + "\n")
        f.flush()
    return log_path


def _safe_cmd_output(cmd: List[str], cwd: Optional[Path] = None) -> str:
    try:
        out = subprocess.check_output(cmd, cwd=str(cwd) if cwd else None, stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return "unavailable"


def _pkg_version(name: str) -> str:
    try:
        import importlib.metadata as md

        return md.version(name)
    except Exception:
        return "not_installed"


def write_run_manifest(
    work_dir: str | Path,
    repo_dir: Optional[str | Path] = None,
    extra: Optional[dict] = None,
    filename: str = "run_manifest.json",
) -> Path:
    """Record reproducible environment snapshot (git HEAD, pip freeze, GPU info, versions)."""
    repo_p = Path(repo_dir) if repo_dir else Path.cwd()
    gpu_info: Dict[str, object] = {"cuda_available": False, "device_count": 0, "devices": []}
    try:
        import torch

        gpu_info["torch_version"] = torch.__version__
        gpu_info["cuda_version"] = torch.version.cuda
        gpu_info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            gpu_info["device_count"] = int(torch.cuda.device_count())
            gpu_info["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass

    pip_freeze = _safe_cmd_output([sys.executable, "-m", "pip", "freeze"])
    manifest = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "git_head": _safe_cmd_output(["git", "rev-parse", "HEAD"], cwd=repo_p),
        "git_status_short": _safe_cmd_output(["git", "status", "--short"], cwd=repo_p),
        "gpu": gpu_info,
        "packages": {
            p: _pkg_version(p)
            for p in ("torch", "torchvision", "ultralytics", "albumentations", "pycocotools", "ensemble-boxes", "numpy", "pandas", "scikit-learn")
        },
        "pip_freeze": pip_freeze.splitlines() if pip_freeze != "unavailable" else [],
        "extra": extra or {},
    }
    return atomic_write_json(Path(work_dir) / "metrics" / filename, manifest)


def iter_files_matching(root: str | Path, pattern: str) -> Iterable[Path]:
    p = Path(root)
    if p.exists():
        yield from sorted(p.rglob(pattern))
