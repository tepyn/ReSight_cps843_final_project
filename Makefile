PY	?= python
SEED ?= 42

.PHONY: help setup data weights smoke smoke-rtdetr test train-yolo train-rtdetr \
		ablations-yolo ablations-rtdetr	aggregate errors-yolo errors-rtdetr freeze

help:
	@echo "Targets:"
	@echo " setup		install Python dependencies (install PyTorch first for GPU, see README)"
	@echo " data		download dataset and run the leakage check"
	@echo " smoke		1-epoch	 pipeline check (YOLO, tiny subset)"
	@echo " smoke-rtdetr		1-epoch	 pipeline check (RT-DETR, tiny subset)"
	@echo "  test             unit tests (no GPU needed)"
	@echo "  train-yolo       baseline YOLO run         (SEED=$(SEED))"
	@echo "  train-rtdetr     baseline RT-DETR run      (SEED=$(SEED))"
	@echo "  ablations-yolo   every config in configs/yolo/   (SEEDS=\"42 43 44\" for multiple seeds)"
	@echo "  ablations-rtdetr every config in configs/rtdetr/"
	@echo "  aggregate        build results/tables and results/figures from runs/"
	@echo "  errors-yolo      failure-case analysis for the baseline YOLO run"
	@echo "  errors-rtdetr    failure-case analysis for the baseline RT-DETR run"
	@echo "  freeze           write requirements.lock.txt from the current environment"

setup:
	pip install -r requirements.txt
data: 
	$(PY) scripts/download_data.py
	$(PY) scripts/check_dataset.py
	$(PY) scripts/check_leakage.py
weights:
	$(PY) scripts/download_weights.py
smoke:
	$(PY) src/train.py	--model yolo --config configs/yolo/baseline.yaml
smoke-rtdetr:
	$(PY) src/train.py	--model rtdetr	--config configs/rtdetr/baseline.yaml
test:
	$(PY) -m pytest -q
train-yolo:
	$(PY) src/train.py	--model yolo --config configs/yolo/baseline.yaml --seed $(SEED)
train-rtdetr:
	$(PY) src/train.py	--model rtdetr --config configs/rtdetr/baseline.yaml --seed $(SEED)
ablations-yolo:
	bash scripts/run_ablations.sh yolo

ablations-rtdetr:
	bash scripts/run_ablations.sh rtdetr

aggregate:
	$(PY) src/aggregate.py

errors-yolo:
	$(PY) src/visualize_errors.py --model yolo --weights runs/yolo_baseline_s$(SEED)/weights/best.pt

errors-rtdetr:
	$(PY) src/visualize_errors.py --model rtdetr --weights runs/rtdetr_baseline_s$(SEED)/weights/best.pt

freeze:
	pip freeze > requirements.lock.txt

