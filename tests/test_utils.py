from pathlib import Path

import pytest

from utils import (
    iou_xyxy,
    label_path_for,
    make_run_name,
    merge_configs,
    parse_run_name,
)

def test_merge_override_wins():
    protocol = {"epochs": 100, "seed": 42, "batch": 16}
    merged = merge_configs(protocol, {"epochs": 50, "mosaic": 0.0})
    assert merged == {"epochs": 50, "seed": 42, "batch": 16, "mosaic": 0.0}
    assert protocol["epochs"] == 100  # input not mutated

def test_run_name_roundtrip():
    name = make_run_name("rtdetr", "no_mosaic", 7)
    assert name == "rtdetr_no_mosaic_s7"
    assert parse_run_name(name) == {"model": "rtdetr", "experiment": "no_mosaic", "seed": 7}

def test_parse_run_name_rejects_other_folders():
    assert parse_run_name("train") is None
    assert parse_run_name("yolo_baseline") is None

def test_label_path_for_replaces_last_images_component():
    p = label_path_for("data/dataset/train/images/a.jpg")
    assert p == Path("data/dataset/train/labels/a.txt")
    p2 = label_path_for("/x/images/y/images/b.png")
    assert p2 == Path("/x/images/y/labels/b.txt")
    with pytest.raises(ValueError):
        label_path_for("no_such_dir/a.jpg")

def test_iou():
    assert iou_xyxy((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou_xyxy((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou_xyxy((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)