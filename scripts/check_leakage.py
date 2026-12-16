"""Find near-duplicate images that appear in more than one dataset split.

Uses a 64-bit difference hash (dHash) via OpenCV and compares hashes across
splits. Pre-augmented datasets (e.g. exported with offline flips/crops) often
leak copies of the same photo into train and test, which inflates test mAP.

Limitation: dHash catches resized/recompressed/lightly edited copies, but not
heavily rotated, flipped, or cropped variants. Treat a clean report as
"no obvious leakage", not proof.

Usage:
    python scripts/check_leakage.py [--data data/dataset.yaml] [--threshold 4] [--fail]
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from utils import REPO_ROOT, resolve_dataset_yaml, split_dir  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def dhash(path: Path) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    small = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    return np.packbits((small[:, 1:] > small[:, :-1]).flatten())  # 8 bytes


def hash_split(data_cfg: dict, split: str):
    files, hashes = [], []
    for p in sorted(split_dir(data_cfg, split).rglob("*")):
        if p.suffix.lower() in IMG_EXTS:
            h = dhash(p)
            if h is not None:
                files.append(p.name)
                hashes.append(h)
    return files, (np.stack(hashes) if hashes else np.empty((0, 8), dtype=np.uint8))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", default="data/dataset.yaml")
    p.add_argument("--threshold", type=int, default=4, help="max Hamming distance (of 64) to flag")
    p.add_argument("--fail", action="store_true", help="exit with status 1 if leakage is found")
    args = p.parse_args(argv)

    _, data_cfg = resolve_dataset_yaml(args.data)
    splits = [s for s in ("train", "val", "test") if s in data_cfg]
    hashed = {s: hash_split(data_cfg, s) for s in splits}
    for s in splits:
        print(f"{s}: {len(hashed[s][0])} images")

    rows = []
    for a, b in combinations(splits, 2):
        (fa, ha), (fb, hb) = hashed[a], hashed[b]
        if len(fa) == 0 or len(fb) == 0:
            continue
        for start in range(0, len(fa), 256):  # chunk to bound memory
            chunk = ha[start : start + 256]
            dist = POPCOUNT[chunk[:, None, :] ^ hb[None, :, :]].sum(axis=-1)
            for i, j in zip(*np.where(dist <= args.threshold)):
                rows.append({"split_a": a, "image_a": fa[start + i], "split_b": b,
                             "image_b": fb[j], "distance": int(dist[i, j])})

    out = REPO_ROOT / "results" / "tables" / "leakage_report.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["split_a", "image_a", "split_b", "image_b", "distance"]).to_csv(out, index=False)

    if rows:
        print(f"[WARNING] {len(rows)} near-duplicate pair(s) across splits -> {out}")
        return 1 if args.fail else 0
    print(f"No near-duplicates found across splits (threshold={args.threshold}). Report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())