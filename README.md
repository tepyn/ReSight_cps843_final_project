# ReSight
Detecting HDPE, PET plastic bottle and paper waste in varied physical state.
<!--todo: summary of result/finding -->
**Report**: `report/` (IEEE format) &nbsp;|&nbsp; **Team:** R.Narin, I.Zheng
## Key results
<!--todo: add results/table/summary.csv after final run -->
Full tables: `results/tables/` &nbsp;|&nbsp; Figures: `results/figures/`

## Repository structure
```
ReSight_cps843_final_project/
|──  configs/   
#protocol.yaml (shared settings) + per-model experiment overrides
|── data/
    |── images/{train, val, test}/     
    |── labels/{train, val, test}/
|── scripts/    #download_data.py, download_weights.py, check_dataset.py, check_leakage.py, run_ablations.sh
|── tests/      #unit tests (no GPU needed)
|── runs/       #training output
|── results     #tables/ and figures/used in the report
|── report      #IEEE LaTeX source
| .gitignore    # Git Ignore
| Makefile
| README.md
| requirements.txt
```
## Setup
Requirements: Python 3.10+, and a CUDA GPU for full training (CPU works for smoke test).
```bash
python -m venv .venv && source .venv/bin/activate

# GPU users: install the PyTorch build matching your CUDA driver FIRST,
# using the command from https://pytorch.org/get-started/locally/

make setup  # pip install -r requirements.txt
make test   # unit tests no GPU or dataset needed
```

## Data
See [`data/README.md`](data/README.md) for source, license, classes, and known issues.
```bash
make data   # download (per data/dataset.yaml) + near-duplicate leakage check
```

## Reproducing the results
**Quick check**: confirms pipeline runs on machine (needs internet the first time, to fetch the pretrained checkpoint). Outputs go to `runs/smoke/`, which is gitignored and ignored by `make aggregate`. 
```bash
make smoke  # YOLO, 1 epoch on ~2% of training data
make smoke-rtdetr   # RT-DETR, same
```

The smoke test was verified on a small synthetic dataset on CPU for both models. Its mAP values are meaningless by design; it only proves the pipeline works.

**Full reproduction:**
```bash
make ablations-yolo  # every config in configs/yolo
make ablations-rtdetr   # every config in configs/rtdetr
make aggregate  # tables + figures into results/
make errors-yolo    errors-rtdetr
```

Each experiment is one config file; the shared settings (seed, image size, epochs, batch size, early stopping) lives in `configs/protocol.yaml`.

| Experiment ID | Config | Command | Output |
|---|---|---|---|
| `baseline` | `configs/<model>/baseline.yaml` | `make train-yolo` / `make train-rtdetr` | `runs/<model>_baseline_s42/` |
| `size_m` / `size_x` | `configs/yolo/size_m.yaml`, `configs/rtdetr/size_x.yaml` | `make ablations-<model>` | `runs/<model>_size_*_s42/` |
| `no_mosaic` | `configs/<model>/no_mosaic.yaml` | `make ablations-<model>` | `runs/<model>_no_mosaic_s42/` |
| `no_color_aug` | `configs/<model>/no_color_aug.yaml` | `make ablations-<model>` | `runs/<model>_no_color_aug_s42/` |

Run dolers are named `<model>_<experiment>_s<seed>`; `aggregate.py` relies on that convention. Multiple seeds: `SEEDs="42 43 44" make ablations-yolo`.

**Determinism:** seeds are fixed and `deterministic: true` is set, but GPU kernels can stil cause small run-to-run differences. Expect results to match the report closely, not bit for bit.

## Experiment tracking

Ultralytics logs every run to `runs/<run>/results.csv` and plots by default; those files are the source for the report. TensorBoard and Weights & Biases are optional:

```bash
yolo settings tensorboard=True wandb=True   # enable
tensorboard --logdir runs   # view TensorBoard
export WANDB_MODE=disabled  # run without W&B
```

Never commit API keys. Keep `WANDB_API_KEY` in your environment or a local `.env` file.

## Pretrained and trained weights
Training starts from COCO-pretrained checkpoints that Ultralytics downloads automatically (see `weights:` in each config). Our trained checkpoints are published on the GitHub Released page (<!--todo: add link-->):
```bash
make weights    # downloads and checksum-verfies files listed in configs/weights_manifest.yaml
```

## Compute used
<!--todo-->
## Team contributions

| Person | Track | Responsibilities |
|---|---|---|
| R.Narin | YOLO + Data & Repo | YOLO training and ablations, dataset audit/splits/leakage check, repo and environment |
| I.Zheng | RT-DETR + Evaluation & Tracking | RT-DETR training and ablations, aggregation and error analysis, experiment tracking, IEEE formatting |

## License and acknowledgements 
<!--TODO-->
- Code:
- Dataset:
- Ultralytics is licensed under AGPL-3.0