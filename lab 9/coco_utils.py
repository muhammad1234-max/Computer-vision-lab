"""
Shared COCO category mappings, bounding-box helpers, and drawing utilities
for Tasks 2 and 3.
"""

from typing import Dict, List, Sequence, Tuple
import cv2
import numpy as np

# Official COCO category IDs (1..90) corresponding to the 80 classes in coco.names.
COCO_80_CATEGORY_IDS: List[int] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
    35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
    67, 70, 72, 73, 74, 75, 76, 77, 78, 79,
    80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
]

COCO_80_NAMES: List[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

COCO_ID_TO_NAME: Dict[int, str] = dict(zip(COCO_80_CATEGORY_IDS, COCO_80_NAMES))


def darknet_index_to_coco_id(class_index: int) -> int:
    """Convert a 0-based Darknet/YOLO class index (0..79) to a COCO category ID (1..90)."""
    if 0 <= class_index < len(COCO_80_CATEGORY_IDS):
        return COCO_80_CATEGORY_IDS[class_index]
    raise ValueError(f"Invalid Darknet class index: {class_index}")


def xywh_to_xyxy_clamped(
    x: float, y: float, w: float, h: float, img_width: int, img_height: int
) -> Tuple[float, float, float, float]:
    """Convert top-left (x, y, w, h) box to clamped (x1, y1, x2, y2) pixel coordinates."""
    x1 = max(0.0, min(float(img_width), float(x)))
    y1 = max(0.0, min(float(img_height), float(y)))
    x2 = max(0.0, min(float(img_width), float(x + w)))
    y2 = max(0.0, min(float(img_height), float(y + h)))
    return x1, y1, x2, y2


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection over Union (IoU) between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def calculate_fps(num_frames: int, total_seconds: float) -> float:
    """Compute frames per second safely."""
    if num_frames <= 0 or total_seconds <= 0.0:
        return 0.0
    return num_frames / total_seconds


def filter_detections_by_confidence(
    detections: List[dict], conf_threshold: float
) -> List[dict]:
    """Filter detection dicts by minimum confidence score."""
    return [d for d in detections if d["confidence"] >= conf_threshold]


def draw_detections(
    image_bgr: np.ndarray,
    detections: List[dict],
    model_name: str,
    conf_threshold: float = 0.25,
) -> np.ndarray:
    """Draw bounding boxes, labels, confidence scores, and model header onto an image copy."""
    canvas = image_bgr.copy()
    filtered = filter_detections_by_confidence(detections, conf_threshold)

    for det in filtered:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        cat_id = det["category_id"]
        label = det.get("class_name") or COCO_ID_TO_NAME.get(cat_id, f"id_{cat_id}")
        conf = det["confidence"]

        # Deterministic color per category ID
        color = (
            int((cat_id * 53) % 200 + 55),
            int((cat_id * 97) % 200 + 55),
            int((cat_id * 151) % 200 + 55),
        )
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        text = f"{label}: {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(y1, th + 6)
        cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 4, ty), color, -1)
        cv2.putText(
            canvas, text, (x1 + 2, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA
        )

    # Model name banner at top-left
    header = f"{model_name} (n={len(filtered)})"
    (hw, hh), _ = cv2.getTextSize(header, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.rectangle(canvas, (0, 0), (hw + 16, hh + 16), (20, 20, 20), -1)
    cv2.putText(canvas, header, (8, hh + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas
