"""
Lightweight unit tests for Computer Vision Lab 09 core utilities.
"""

import csv
import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from coco_utils import (
    COCO_ID_TO_NAME,
    calculate_fps,
    compute_iou,
    darknet_index_to_coco_id,
    filter_detections_by_confidence,
    xywh_to_xyxy_clamped,
)
from task5_pose_estimation import calculate_angle_deg, normalized_to_pixel


def test_xywh_to_xyxy_clamped():
    x1, y1, x2, y2 = xywh_to_xyxy_clamped(-10, 20, 100, 500, img_width=640, img_height=480)
    assert (x1, y1, x2, y2) == (0.0, 20.0, 90.0, 480.0)


def test_compute_iou_identical_and_disjoint():
    assert compute_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert compute_iou([0, 0, 10, 10], [20, 20, 30, 30]) == pytest.approx(0.0)
    # 50% overlap on 10x10 and 10x10 shifted by 5 -> inter=50, union=150 -> 1/3
    assert compute_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1.0 / 3.0)


def test_darknet_category_id_mapping():
    # Darknet 0 -> COCO 1 (person), Darknet 11 -> COCO 13 (stop sign), Darknet 79 -> COCO 90 (toothbrush)
    assert darknet_index_to_coco_id(0) == 1
    assert COCO_ID_TO_NAME[1] == "person"
    assert darknet_index_to_coco_id(11) == 13
    assert COCO_ID_TO_NAME[13] == "stop sign"
    assert darknet_index_to_coco_id(79) == 90
    assert COCO_ID_TO_NAME[90] == "toothbrush"
    with pytest.raises(ValueError):
        darknet_index_to_coco_id(80)


def test_confidence_filtering():
    dets = [
        {"category_id": 1, "confidence": 0.90, "bbox_xyxy": [0, 0, 10, 10]},
        {"category_id": 2, "confidence": 0.24, "bbox_xyxy": [0, 0, 10, 10]},
        {"category_id": 3, "confidence": 0.25, "bbox_xyxy": [0, 0, 10, 10]},
    ]
    kept = filter_detections_by_confidence(dets, 0.25)
    assert len(kept) == 2
    assert [d["category_id"] for d in kept] == [1, 3]


def test_calculate_fps():
    assert calculate_fps(30, 2.0) == pytest.approx(15.0)
    assert calculate_fps(0, 2.0) == 0.0
    assert calculate_fps(30, 0.0) == 0.0


def test_joint_angle_90_and_180_and_zero_vector():
    # 90 degrees at origin: (1, 0) - (0, 0) - (0, 1)
    ang_90 = calculate_angle_deg((1, 0), (0, 0), (0, 1))
    assert ang_90 == pytest.approx(90.0, abs=1e-6)

    # 180 degrees straight line: (-1, 0) - (0, 0) - (1, 0)
    ang_180 = calculate_angle_deg((-1, 0), (0, 0), (1, 0))
    assert ang_180 == pytest.approx(180.0, abs=1e-6)

    # Zero-length vector returns None safely
    assert calculate_angle_deg((5, 5), (5, 5), (10, 5)) is None


def test_normalized_to_pixel_and_clamping():
    px, py = normalized_to_pixel(0.5, 0.5, 640, 480)
    assert px == 320 and py == 240
    # Out-of-bounds landmark coordinates are clamped safely
    assert normalized_to_pixel(-0.2, 1.5, 640, 480) == (0, 479)


def test_csv_and_directory_creation():
    import tempfile

    with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as td:
        out_dir = Path(td) / "nested_output"
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "sample.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Model", "FPS"])
            writer.writerow(["YOLOv3", 5.25])

        assert csv_path.exists()
        with open(csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        assert rows == [["Model", "FPS"], ["YOLOv3", "5.25"]]
