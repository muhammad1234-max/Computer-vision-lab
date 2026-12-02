"""
Task 2: Object Detection using YOLOv3 (OpenCV DNN), SSD300-VGG16 (Torchvision),
and RetinaNet-ResNet50-FPN-V2 (Torchvision) on a common COCO val2017 subset.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import (
    RetinaNet_ResNet50_FPN_V2_Weights,
    SSD300_VGG16_Weights,
    retinanet_resnet50_fpn_v2,
    ssd300_vgg16,
)

from coco_utils import (
    COCO_ID_TO_NAME,
    darknet_index_to_coco_id,
    draw_detections,
    xywh_to_xyxy_clamped,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs" / "task2_detection"

os.environ["TORCH_HOME"] = str(MODELS_DIR / "torch_cache")


class YOLOv3Detector:
    """OpenCV DNN wrapper for Darknet YOLOv3 (416x416)."""

    name = "YOLOv3"
    variant = "Darknet YOLOv3 (416x416, OpenCV DNN)"
    input_resolution = "416x416"

    def __init__(self, cfg_path: Path, weights_path: Path, nms_threshold: float = 0.45):
        self.net = cv2.dnn.readNetFromDarknet(str(cfg_path), str(weights_path))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        layer_names = self.net.getLayerNames()
        out_indices = self.net.getUnconnectedOutLayers().flatten()
        self.output_layers = [layer_names[i - 1] for i in out_indices]
        self.nms_threshold = nms_threshold

    def preprocess(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, int, int]:
        h, w = image_bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(
            image_bgr, scalefactor=1.0 / 255.0, size=(416, 416), swapRB=True, crop=False
        )
        return blob, w, h

    def forward_only(self, blob: np.ndarray):
        self.net.setInput(blob)
        return self.net.forward(self.output_layers)

    def postprocess(
        self, outputs, img_w: int, img_h: int, conf_threshold: float = 0.01
    ) -> List[dict]:
        boxes_xywh: List[List[int]] = []
        confidences: List[float] = []
        class_indices: List[int] = []

        for output in outputs:
            scores_matrix = output[:, 5:]
            cls_ids = np.argmax(scores_matrix, axis=1)
            cls_confs = scores_matrix[np.arange(len(output)), cls_ids]
            obj_confs = output[:, 4]
            final_confs = obj_confs * cls_confs

            keep = np.where(final_confs >= conf_threshold)[0]
            for idx in keep:
                det = output[idx]
                cx = det[0] * img_w
                cy = det[1] * img_h
                bw = det[2] * img_w
                bh = det[3] * img_h
                x = int(round(cx - bw / 2.0))
                y = int(round(cy - bh / 2.0))
                boxes_xywh.append([x, y, int(round(bw)), int(round(bh))])
                confidences.append(float(final_confs[idx]))
                class_indices.append(int(cls_ids[idx]))

        if not boxes_xywh:
            return []

        nms_indices = cv2.dnn.NMSBoxes(
            boxes_xywh, confidences, conf_threshold, self.nms_threshold
        )
        detections: List[dict] = []
        if len(nms_indices) > 0:
            for i in np.array(nms_indices).flatten():
                x, y, bw, bh = boxes_xywh[i]
                x1, y1, x2, y2 = xywh_to_xyxy_clamped(x, y, bw, bh, img_w, img_h)
                cat_id = darknet_index_to_coco_id(class_indices[i])
                detections.append({
                    "category_id": cat_id,
                    "class_name": COCO_ID_TO_NAME.get(cat_id, f"id_{cat_id}"),
                    "confidence": confidences[i],
                    "bbox_xyxy": [x1, y1, x2, y2],
                })
        return detections

    def predict(self, image_bgr: np.ndarray, conf_threshold: float = 0.25) -> List[dict]:
        blob, w, h = self.preprocess(image_bgr)
        outputs = self.forward_only(blob)
        return self.postprocess(outputs, w, h, conf_threshold=conf_threshold)


class TorchvisionDetector:
    """Wrapper for Torchvision SSD300-VGG16 and RetinaNet-ResNet50-FPN-V2."""

    def __init__(self, model_key: str, device: str = "cpu"):
        self.device = torch.device(device)
        if model_key == "ssd":
            weights = SSD300_VGG16_Weights.COCO_V1
            self.model = ssd300_vgg16(weights=weights)
            self.name = "SSD"
            self.variant = "SSD300-VGG16 (Torchvision COCO_V1)"
            self.input_resolution = "300x300"
        elif model_key == "retinanet":
            weights = RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1
            self.model = retinanet_resnet50_fpn_v2(weights=weights)
            self.name = "RetinaNet"
            self.variant = "RetinaNet-ResNet50-FPN-V2 (Torchvision COCO_V1)"
            self.input_resolution = "800x1333 (dynamic)"
        else:
            raise ValueError(f"Unknown Torchvision model key: {model_key}")

        self.transforms = weights.transforms()
        self.model.to(self.device)
        self.model.eval()

    def preprocess(self, image_bgr: np.ndarray) -> torch.Tensor:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(image_rgb)
        tensor = self.transforms(pil_img).to(self.device)
        return tensor

    def forward_only(self, tensor: torch.Tensor):
        with torch.inference_mode():
            return self.model([tensor])[0]

    def postprocess(
        self, output: dict, img_w: int, img_h: int, conf_threshold: float = 0.01
    ) -> List[dict]:
        boxes = output["boxes"].detach().cpu().numpy()
        scores = output["scores"].detach().cpu().numpy()
        labels = output["labels"].detach().cpu().numpy()

        detections: List[dict] = []
        for box, score, label in zip(boxes, scores, labels):
            if float(score) < conf_threshold:
                continue
            x1 = max(0.0, min(float(img_w), float(box[0])))
            y1 = max(0.0, min(float(img_h), float(box[1])))
            x2 = max(0.0, min(float(img_w), float(box[2])))
            y2 = max(0.0, min(float(img_h), float(box[3])))
            cat_id = int(label)
            detections.append({
                "category_id": cat_id,
                "class_name": COCO_ID_TO_NAME.get(cat_id, f"id_{cat_id}"),
                "confidence": float(score),
                "bbox_xyxy": [x1, y1, x2, y2],
            })
        return detections

    def predict(self, image_bgr: np.ndarray, conf_threshold: float = 0.25) -> List[dict]:
        h, w = image_bgr.shape[:2]
        tensor = self.preprocess(image_bgr)
        output = self.forward_only(tensor)
        return self.postprocess(output, w, h, conf_threshold=conf_threshold)


def create_side_by_side(
    panels: List[np.ndarray], target_height: int = 420
) -> np.ndarray:
    """Resize annotated images to uniform height and concatenate horizontally."""
    resized = []
    for img in panels:
        h, w = img.shape[:2]
        scale = target_height / float(h)
        new_w = max(1, int(round(w * scale)))
        resized.append(cv2.resize(img, (new_w, target_height), interpolation=cv2.INTER_AREA))
    return cv2.hconcat(resized)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 2: YOLOv3, SSD, RetinaNet Detection")
    parser.add_argument("--conf", type=float, default=0.25, help="Visualization confidence threshold")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device (default: cpu)")
    parser.add_argument("--num-comparisons", type=int, default=6, help="Number of side-by-side comparison images")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images_dir = DATA_DIR / "images"
    ann_path = DATA_DIR / "annotations" / "instances_val2017_subset.json"

    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    image_records = coco["images"]
    print(f"[Task 2] Loaded {len(image_records)} images from {ann_path}")

    detectors = {
        "yolov3": YOLOv3Detector(MODELS_DIR / "yolov3.cfg", MODELS_DIR / "yolov3.weights"),
        "ssd": TorchvisionDetector("ssd", device=args.device),
        "retinanet": TorchvisionDetector("retinanet", device=args.device),
    }

    for key in detectors:
        (OUTPUT_DIR / key).mkdir(parents=True, exist_ok=True)
    comp_dir = OUTPUT_DIR / "comparison_images"
    comp_dir.mkdir(parents=True, exist_ok=True)

    all_results: Dict[str, List[dict]] = {k: [] for k in detectors}
    annotated_cache: Dict[str, Dict[str, np.ndarray]] = {k: {} for k in detectors}

    for idx, img_info in enumerate(image_records, 1):
        fname = img_info["file_name"]
        img_id = img_info["id"]
        img_path = images_dir / fname
        image_bgr = cv2.imread(str(img_path))
        if image_bgr is None:
            raise FileNotFoundError(f"Missing image: {img_path}")

        print(f"[{idx}/{len(image_records)}] Running detections on {fname}...")
        for key, detector in detectors.items():
            dets = detector.predict(image_bgr, conf_threshold=args.conf)
            all_results[key].append({
                "image_id": img_id,
                "file_name": fname,
                "detections": dets,
            })
            vis = draw_detections(image_bgr, dets, detector.name, conf_threshold=args.conf)
            out_img_path = OUTPUT_DIR / key / fname
            cv2.imwrite(str(out_img_path), vis)
            if idx <= args.num_comparisons:
                annotated_cache[key][fname] = vis

    for key, records in all_results.items():
        json_path = OUTPUT_DIR / f"{key}_detections.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        total_dets = sum(len(r["detections"]) for r in records)
        print(f"[Task 2] {key}: saved {total_dets} detections (>= {args.conf}) to {json_path}")

    for img_info in image_records[: args.num_comparisons]:
        fname = img_info["file_name"]
        panel = create_side_by_side([
            annotated_cache["yolov3"][fname],
            annotated_cache["ssd"][fname],
            annotated_cache["retinanet"][fname],
        ])
        comp_path = comp_dir / f"compare_{fname}"
        cv2.imwrite(str(comp_path), panel)
    print(f"[Task 2] Saved {min(args.num_comparisons, len(image_records))} side-by-side comparison images to {comp_dir}")


if __name__ == "__main__":
    main()
