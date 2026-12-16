"""Evaluate a trained checkpoint on a dataset split and save metrics as JSON.

Usage:
    python src/evaluate.py --model yolo --weights runs/yolo_baseline_s42/weights/best.pt --split test
"""
from __future__ import annotations

import argparse
from pathlib import Path

from utils import REPO_ROOT, build_model, evaluate_model, load_yaml, resolve_dataset_yaml, write_json


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", choices=["yolo", "rtdetr"], required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--data", default="data/dataset.yaml")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--imgsz", type=int, default=None, help="defaults to protocol value")
    p.add_argument("--batch", type=int, default=None, help="defaults to protocol value")
    p.add_argument("--protocol", default="configs/protocol.yaml")
    p.add_argument("--out", default=None, help="output JSON (default: next to the weights)")
    args = p.parse_args(argv)

    protocol = load_yaml(args.protocol)
    imgsz = args.imgsz or protocol["imgsz"]
    batch = args.batch or protocol["batch"]

    data_yaml, data_cfg = resolve_dataset_yaml(args.data)
    split = args.split if args.split in data_cfg else "val"
    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = REPO_ROOT / weights
    run_dir = weights.parent.parent  # runs/<run>/weights/best.pt -> runs/<run>

    model = build_model(args.model, str(weights))
    result = evaluate_model(model, data_yaml, split, imgsz=imgsz, batch=batch, out_dir=run_dir)

    out = Path(args.out) if args.out else run_dir / f"metrics_{split}.json"
    write_json(out, result)
    print(f"{split}: mAP50-95={result['map50_95']:.4f} mAP50={result['map50']:.4f} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())