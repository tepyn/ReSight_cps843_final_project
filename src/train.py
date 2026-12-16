"""Train one detector (YOLO or RT-DETR) under the shared protocol.

Usage:
    python src/train.py --model yolo   --config configs/yolo/baseline.yaml
    python src/train.py --model rtdetr --config configs/rtdetr/baseline.yaml --seed 7
    python src/train.py --model yolo   --config configs/yolo/baseline.yaml --smoke
    python src/train.py --model yolo   --config configs/yolo/baseline.yaml --dry-run

Config precedence (later wins): protocol.yaml < model/experiment config < CLI flags.
Special keys in the experiment config:
    weights:  pretrained checkpoint name or path (required)
    exp_name: experiment label used in the run name (defaults to the file stem)
Every other key is passed straight to Ultralytics `model.train()`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils import (
    REPO_ROOT,
    build_model,
    evaluate_model,
    load_yaml,
    make_run_name,
    merge_configs,
    resolve_dataset_yaml,
    set_seed,
    write_json,
)

# Tiny run to verify the pipeline end to end (trains on ~2% of the training set).
SMOKE_OVERRIDES = {
    "epochs": 1,
    "batch": 4,
    "imgsz": 320,
    "fraction": 0.02,
    "workers": 0,
    "patience": 1,
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", choices=["yolo", "rtdetr"], required=True)
    p.add_argument("--config", required=True, help="experiment YAML (overrides only)")
    p.add_argument("--protocol", default="configs/protocol.yaml")
    p.add_argument("--seed", type=int, default=None, help="override protocol seed")
    p.add_argument("--smoke", action="store_true", help="1-epoch pipeline check on a tiny subset")
    p.add_argument("--dry-run", action="store_true", help="print the merged config and exit")
    return p.parse_args(argv)


def build_config(args) -> dict:
    cfg = merge_configs(load_yaml(args.protocol), load_yaml(args.config))
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.smoke:
        cfg.update(SMOKE_OVERRIDES)
    return cfg


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = build_config(args)

    if "weights" not in cfg:
        raise SystemExit(f"{args.config}: missing required key 'weights'")
    weights = cfg.pop("weights")
    exp = cfg.pop("exp_name", Path(args.config).stem)
    if args.smoke:
        exp += "_smoke"
    project_name = "runs_smoke" if args.smoke else cfg.pop("project", "runs")
    cfg.pop("project", None)
    project = REPO_ROOT / project_name
    run_name = make_run_name(args.model, exp, cfg["seed"])

    if args.dry_run:
        print(json.dumps({"run": run_name, "project": str(project), "weights": weights, **cfg}, indent=2))
        return 0

    set_seed(cfg["seed"])
    data_yaml, data_cfg = resolve_dataset_yaml(cfg["data"])
    cfg["data"] = str(data_yaml)

    model = build_model(args.model, weights)
    # exist_ok=True keeps run folder names deterministic (re-running overwrites).
    model.train(name=run_name, project=str(project), exist_ok=True, **cfg)

    save_dir = Path(model.trainer.save_dir)
    best = build_model(args.model, str(save_dir / "weights" / "best.pt"))
    split = "test" if "test" in data_cfg else "val"
    result = evaluate_model(
        best, data_yaml, split, imgsz=cfg["imgsz"], batch=cfg["batch"], out_dir=save_dir
    )
    result.update(
        run=run_name, model=args.model, experiment=exp, seed=cfg["seed"], pretrained=weights
    )
    write_json(save_dir / "metrics.json", result)
    write_json(save_dir / "config_used.json", {**cfg, "weights": weights})
    print(f"[done] {run_name}: {split} mAP50-95 = {result['map50_95']:.4f}  ->  {save_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())