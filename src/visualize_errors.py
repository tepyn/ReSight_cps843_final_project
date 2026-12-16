"""Failure-case analysis for one trained detector.

For every image in a split, match predictions to ground truth (IoU >= --iou,
class-agnostic, greedy by confidence) and count:
    FN  missed objects                 FP  spurious detections
    CONF  matched box, wrong class
Writes, under results/figures/errors_<run>/:
    errors.csv                per-image error counts
    confusion_matrix.pdf      class confusion incl. a 'background' row/column
    worst_XX_<image>.jpg      the images with most errors (GT green, prediction red)

Usage:
    python src/visualize_errors.py --model yolo --weights runs/yolo_baseline_s42/weights/best.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

from utils import (  # noqa: E402
    REPO_ROOT,
    build_model,
    iou_xyxy,
    label_path_for,
    resolve_dataset_yaml,
    split_dir,
)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_gt(label_path: Path, w: int, h: int):
    """YOLO txt -> list of (cls, x1, y1, x2, y2) in pixels."""
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:5])
        boxes.append((c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return boxes


def match(gts, preds, iou_thr):
    """Greedy class-agnostic matching. Returns (pairs, fn, fp, conf).

    pairs: list of (true_class, pred_class); `None` stands for background.
    preds: list of (cls, conf, x1, y1, x2, y2)
    """
    pairs, used = [], set()
    fp = conf_err = 0
    for pc, _score, *pbox in sorted(preds, key=lambda x: -x[1]):
        best, best_iou = None, iou_thr
        for gi, (gc, *gbox) in enumerate(gts):
            if gi in used:
                continue
            v = iou_xyxy(pbox, gbox)
            if v >= best_iou:
                best, best_iou = gi, v
        if best is None:
            fp += 1
            pairs.append((None, pc))
        else:
            used.add(best)
            gc = gts[best][0]
            pairs.append((gc, pc))
            conf_err += int(gc != pc)
    fn = 0
    for gi, (gc, *_b) in enumerate(gts):
        if gi not in used:
            fn += 1
            pairs.append((gc, None))
    return pairs, fn, fp, conf_err


def draw(img, gts, preds, names):
    out = img.copy()
    for gc, x1, y1, x2, y2 in gts:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2)
        cv2.putText(out, f"GT {names[gc]}", (int(x1), max(12, int(y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA)
    for pc, score, x1, y1, x2, y2 in preds:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 220), 2)
        cv2.putText(out, f"{names[pc]} {score:.2f}", (int(x1), int(y2) + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 220), 1, cv2.LINE_AA)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", choices=["yolo", "rtdetr"], required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--data", default="data/dataset.yaml")
    p.add_argument("--split", default="test")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--top", type=int, default=12, help="number of worst images to save")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    _, data_cfg = resolve_dataset_yaml(args.data)
    split = args.split if args.split in data_cfg else "val"
    names = {int(k): v for k, v in data_cfg["names"].items()} if isinstance(data_cfg["names"], dict) \
        else dict(enumerate(data_cfg["names"]))
    nc = len(names)

    weights = Path(args.weights)
    run_name = (weights.parent.parent.name if weights.parent.name == "weights" else weights.stem)
    out_dir = Path(args.out) if args.out else REPO_ROOT / "results" / "figures" / f"errors_{run_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(args.model, args.weights)
    images = sorted(p_ for p_ in split_dir(data_cfg, split).rglob("*") if p_.suffix.lower() in IMG_EXTS)
    if not images:
        raise SystemExit(f"No images found for split '{split}'")

    rows, y_true, y_pred, cache = [], [], [], {}
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = load_gt(label_path_for(img_path), w, h)
        res = model.predict(str(img_path), conf=args.conf, verbose=False)[0]
        preds = [
            (int(c), float(s), *map(float, xy))
            for xy, s, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                                res.boxes.cls.cpu().numpy())
        ]
        pairs, fn, fp, conf_err = match(gts, preds, args.iou)
        for t, pr in pairs:
            y_true.append(nc if t is None else t)
            y_pred.append(nc if pr is None else pr)
        rows.append({"image": img_path.name, "n_gt": len(gts), "n_pred": len(preds),
                     "fn": fn, "fp": fp, "confusions": conf_err, "errors": fn + fp + conf_err})
        if fn + fp + conf_err:
            cache[img_path.name] = (img_path, gts, preds)

    df = pd.DataFrame(rows).sort_values("errors", ascending=False)
    df.to_csv(out_dir / "errors.csv", index=False)

    labels = list(range(nc + 1))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    tick = [names[i] for i in range(nc)] + ["background"]
    fig, ax = plt.subplots(figsize=(0.9 * (nc + 1) + 2, 0.8 * (nc + 1) + 1.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(labels, tick, rotation=45, ha="right")
    ax.set_yticks(labels, tick)
    ax.set_xlabel("predicted")
    ax.set_ylabel("ground truth")
    for i in labels:
        for j in labels:
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.pdf")
    plt.close(fig)

    for rank, name in enumerate(df[df["errors"] > 0]["image"].head(args.top), start=1):
        img_path, gts, preds = cache[name]
        cv2.imwrite(str(out_dir / f"worst_{rank:02d}_{name}"),
                    draw(cv2.imread(str(img_path)), gts, preds, names))

    print(f"{len(rows)} images, {int(df['errors'].sum())} errors "
          f"(FN={int(df['fn'].sum())}, FP={int(df['fp'].sum())}, "
          f"class confusions={int(df['confusions'].sum())}) -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())