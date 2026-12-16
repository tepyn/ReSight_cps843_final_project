"""Shared helpers: config handling, seeding, dataset resolution, evaluation.

Heavy imports (torch, ultralytics) are done lazily so that config and parsing
helpers can be imported and tested without a GPU stack installed.
"""
from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

RUN_NAME_RE = re.compile(r"^(?P<model>yolo|rtdetr)_(?P<exp>.+)_s(?P<seed>\d+)$")


# --------------------------------------------------------------------------- #
# Config helpers
# --------------------------------------------------------------------------- #
def load_yaml(path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with open(path) as f:
        return yaml.safe_load(f) or {}


def merge_configs(protocol: dict, override: dict | None) -> dict:
    """Model/experiment config overrides the shared protocol (flat dicts)."""
    merged = dict(protocol)
    merged.update(override or {})
    return merged


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


# --------------------------------------------------------------------------- #
# Run naming: <model>_<experiment>_s<seed>
# --------------------------------------------------------------------------- #
def make_run_name(model: str, experiment: str, seed: int) -> str:
    return f"{model}_{experiment}_s{seed}"


def parse_run_name(name: str) -> dict | None:
    m = RUN_NAME_RE.match(name)
    if not m:
        return None
    return {"model": m["model"], "experiment": m["exp"], "seed": int(m["seed"])}


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------- #
# Dataset helpers
# --------------------------------------------------------------------------- #
def resolve_dataset_yaml(data_yaml) -> tuple[Path, dict]:
    """Write a copy of the dataset YAML with an absolute `path`.

    Ultralytics resolves relative dataset paths in version-dependent ways, so we
    always hand it an absolute root. Relative paths in the original YAML are
    interpreted relative to the repository root.
    """
    cfg = load_yaml(data_yaml)
    root = Path(cfg.get("path", "."))
    if not root.is_absolute():
        root = (REPO_ROOT / root).resolve()
    cfg["path"] = str(root)
    out = REPO_ROOT / "data" / ".resolved_dataset.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out, cfg


def split_dir(data_cfg: dict, split: str) -> Path:
    """Absolute path of the image directory for a split ('train'/'val'/'test')."""
    rel = data_cfg[split]
    if not isinstance(rel, str):
        raise ValueError(f"Split '{split}' must be a single directory string, got {rel!r}")
    p = Path(rel)
    return p if p.is_absolute() else Path(data_cfg["path"]) / p


def label_path_for(img_path) -> Path:
    """YOLO convention: replace the last 'images' path component with 'labels'."""
    parts = list(Path(img_path).parts)
    if "images" not in parts:
        raise ValueError(f"No 'images' directory component in {img_path}")
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def iou_xyxy(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# --------------------------------------------------------------------------- #
# Model + evaluation (lazy Ultralytics import)
# --------------------------------------------------------------------------- #
def build_model(kind: str, weights: str):
    if kind == "yolo":
        from ultralytics import YOLO

        return YOLO(weights)
    if kind == "rtdetr":
        from ultralytics import RTDETR

        return RTDETR(weights)
    raise ValueError(f"Unknown model kind: {kind!r} (expected 'yolo' or 'rtdetr')")


def evaluate_model(model, data_yaml, split: str, imgsz: int, batch: int, out_dir=None, **kwargs) -> dict:
    """Run Ultralytics validation and return a JSON-serialisable metrics dict.

    Ultralytics plots/curves are written to <out_dir>/eval_<split>/ (otherwise it
    would create a stray runs/detect/val folder).
    """
    if out_dir is not None:
        kwargs.update(project=str(out_dir), name=f"eval_{split}", exist_ok=True)
    metrics = model.val(
        data=str(data_yaml), split=split, imgsz=imgsz, batch=batch, plots=True, **kwargs
    )
    box = metrics.box
    names = model.names
    per_class = {
        str(names[int(i)]): float(box.maps[int(i)]) for i in box.ap_class_index
    }
    return {
        "split": split,
        "map50_95": float(box.map),
        "map50": float(box.map50),
        "map75": float(box.map75),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "per_class_map50_95": per_class,
        "speed_ms": {k: float(v) for k, v in dict(metrics.speed).items()},
    }