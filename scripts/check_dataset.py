"""Sanity-check a YOLO-format dataset against data/dataset.yaml.

Reports, per split: image count, instances per class, and problems:
    ERROR   class ID outside the range of `names`, malformed label lines,
            label values outside [0, 1], split folder missing or empty
    WARNING images without a label file, label files without an image,
            empty label files (valid: background images), classes that never
            appear in a split (cannot be evaluated there)

Exits with status 1 if any ERROR is found.

Usage:
    python scripts/check_dataset.py [--data data/dataset.yaml]
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from utils import label_path_for, resolve_dataset_yaml, split_dir  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def normalise_names(names) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {i: str(v) for i, v in enumerate(names)}


def check_split(images: list[Path], nc: int):
    counts, bad_ids = Counter(), Counter()
    missing = empty = malformed = 0
    for img in images:
        lp = label_path_for(img)
        if not lp.exists():
            missing += 1
            continue
        rows = [ln.split() for ln in lp.read_text().splitlines() if ln.strip()]
        empty += int(not rows)
        for parts in rows:
            try:
                # Detection labels: exactly "class cx cy w h". More values usually
                # means segmentation polygons or two lines merged into one.
                if len(parts) != 5:
                    raise ValueError
                cid = int(parts[0])
                vals = [float(v) for v in parts[1:5]]
                if not all(0.0 <= v <= 1.0 for v in vals):
                    raise ValueError
            except ValueError:
                malformed += 1
                continue
            if 0 <= cid < nc:
                counts[cid] += 1
            else:
                bad_ids[cid] += 1
    return counts, bad_ids, missing, empty, malformed


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--data", default="data/dataset.yaml")
    args = p.parse_args(argv)

    _, cfg = resolve_dataset_yaml(args.data)
    names = normalise_names(cfg["names"])
    nc = len(names)
    errors, warnings = [], []
    per_split: dict[str, Counter] = {}
    n_images: dict[str, int] = {}

    for split in ("train", "val", "test"):
        if split not in cfg:
            warnings.append(f"{split}: not defined in dataset.yaml")
            continue
        sdir = split_dir(cfg, split)
        images = sorted(f for f in sdir.rglob("*") if f.suffix.lower() in IMG_EXTS) if sdir.exists() else []
        if not images:
            errors.append(f"{split}: no images found in {sdir}")
            continue

        counts, bad_ids, missing, empty, malformed = check_split(images, nc)
        per_split[split], n_images[split] = counts, len(images)

        if bad_ids:
            errors.append(f"{split}: class IDs outside 0..{nc - 1}: {dict(sorted(bad_ids.items()))}")
        if malformed:
            errors.append(f"{split}: {malformed} malformed label line(s)")
        if missing:
            warnings.append(f"{split}: {missing} image(s) have no label file")
        if empty:
            warnings.append(f"{split}: {empty} empty label file(s) (treated as background images)")

        label_dir = label_path_for(sdir / "x.jpg").parent
        stems = {f.stem for f in images}
        orphans = [f for f in label_dir.rglob("*.txt") if f.stem not in stems] if label_dir.exists() else []
        if orphans:
            warnings.append(f"{split}: {len(orphans)} label file(s) without a matching image")

        for cid, cname in names.items():
            if counts[cid] == 0:
                warnings.append(f"{split}: class {cid} ({cname}) never appears")

    splits = list(per_split)
    if splits:
        width = max(len(n) for n in names.values()) + 6
        print(f"{'class':<{width}}" + "".join(f"{s:>10}" for s in splits))
        for cid, cname in names.items():
            print(f"{f'{cid} {cname}':<{width}}" + "".join(f"{per_split[s][cid]:>10}" for s in splits))
        print(f"{'images':<{width}}" + "".join(f"{n_images[s]:>10}" for s in splits))
        print(f"{'instances':<{width}}" + "".join(f"{sum(per_split[s].values()):>10}" for s in splits))

    for w in warnings:
        print(f"WARNING  {w}")
    for e in errors:
        print(f"ERROR    {e}")
    if not errors:
        print("\nDataset check passed" + (" (with warnings)." if warnings else "."))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())