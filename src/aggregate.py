"""Collect every run's metrics.json into comparison tables and figures.

Reads  runs/<model>_<experiment>_s<seed>/metrics.json (+ results.csv for curves)
Writes results/tables/{all_runs,summary,per_class}.csv
       results/figures/{map_by_experiment,training_curves}.pdf

Usage:
    python src/aggregate.py
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from utils import REPO_ROOT, parse_run_name  # noqa: E402


def collect(runs_dir):
    rows, per_class_rows, curves = [], [], {}
    for metrics_path in sorted(runs_dir.glob("*/metrics.json")):
        run_dir = metrics_path.parent
        info = parse_run_name(run_dir.name)
        if info is None:
            print(f"[skip] unrecognised run folder name: {run_dir.name}")
            continue
        with open(metrics_path) as f:
            m = json.load(f)
        rows.append(
            {
                "run": run_dir.name,
                **info,
                "split": m.get("split"),
                "map50_95": m["map50_95"],
                "map50": m["map50"],
                "map75": m["map75"],
                "precision": m["precision"],
                "recall": m["recall"],
                "inference_ms": m.get("speed_ms", {}).get("inference"),
            }
        )
        for cls, val in m.get("per_class_map50_95", {}).items():
            per_class_rows.append({**info, "run": run_dir.name, "class": cls, "map50_95": val})
        results_csv = run_dir / "results.csv"
        if results_csv.exists():
            df = pd.read_csv(results_csv)
            df.columns = [c.strip() for c in df.columns]
            curves[run_dir.name] = df
    return pd.DataFrame(rows), pd.DataFrame(per_class_rows), curves


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--runs-dir", default="runs")
    args = p.parse_args(argv)

    runs_dir = REPO_ROOT / args.runs_dir
    tables = REPO_ROOT / "results" / "tables"
    figures = REPO_ROOT / "results" / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    runs, per_class, curves = collect(runs_dir)
    if runs.empty:
        raise SystemExit(f"No metrics.json files found under {runs_dir}. Train something first.")

    runs.to_csv(tables / "all_runs.csv", index=False)
    summary = (
        runs.groupby(["model", "experiment"])
        .agg(
            map50_95_mean=("map50_95", "mean"),
            map50_95_std=("map50_95", "std"),
            map50_mean=("map50", "mean"),
            precision_mean=("precision", "mean"),
            recall_mean=("recall", "mean"),
            inference_ms_mean=("inference_ms", "mean"),
            n_seeds=("seed", "nunique"),
        )
        .reset_index()
        .fillna({"map50_95_std": 0.0})
    )
    summary.to_csv(tables / "summary.csv", index=False)
    if not per_class.empty:
        (
            per_class.groupby(["model", "experiment", "class"])["map50_95"]
            .mean()
            .reset_index()
            .to_csv(tables / "per_class.csv", index=False)
        )

    # Figure 1: mAP50-95 per experiment, grouped by model.
    pivot = summary.pivot(index="experiment", columns="model", values="map50_95_mean")
    err = summary.pivot(index="experiment", columns="model", values="map50_95_std")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    pivot.plot.bar(ax=ax, yerr=err, capsize=3, rot=30)
    ax.set_ylabel("mAP@[.5:.95]")
    ax.set_xlabel("")
    ax.set_title("Detection accuracy by experiment")
    fig.tight_layout()
    fig.savefig(figures / "map_by_experiment.pdf")
    plt.close(fig)

    # Figure 2: validation mAP over epochs for every run.
    col = "metrics/mAP50-95(B)"
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for name, df in curves.items():
        if col in df.columns:
            ax.plot(df["epoch"], df[col], label=name, linewidth=1)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val mAP@[.5:.95]")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(figures / "training_curves.pdf")
    plt.close(fig)

    print(summary.to_string(index=False))
    print(f"\nWrote tables to {tables} and figures to {figures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())