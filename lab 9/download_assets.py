"""
Download pretrained model weights and a reproducible COCO val2017 subset
for Computer Vision Lab 09.
"""

import csv
import json
import os
import random
import urllib.request
import zipfile
from pathlib import Path

import requests
import torch
from torchvision.models.detection import (
    RetinaNet_ResNet50_FPN_V2_Weights,
    SSD300_VGG16_Weights,
    retinanet_resnet50_fpn_v2,
    ssd300_vgg16,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"
ANNOTATIONS_DIR = DATA_DIR / "annotations"

TORCH_CACHE_DIR = MODELS_DIR / "torch_cache"
os.environ["TORCH_HOME"] = str(TORCH_CACHE_DIR)


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> None:
    """Download a file with streaming if it does not already exist."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size / (1024*1024):.2f} MiB)")
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DOWNLOAD] {url} -> {dest}")
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    downloaded = 0
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    with open(tmp_dest, "wb") as f:
        for chunk in resp.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = (downloaded / total) * 100
                    print(f"\r  {downloaded / (1024*1024):.1f} / {total / (1024*1024):.1f} MiB ({pct:.1f}%)", end="")
    print()
    tmp_dest.replace(dest)
    print(f"[OK] Saved {dest.name} ({dest.stat().st_size / (1024*1024):.2f} MiB)")


def download_models() -> None:
    """Download YOLOv8n, YOLOv3, SSD300-VGG16, RetinaNet-ResNet50-FPN-V2, and MediaPipe Pose."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. YOLOv8n for Task 1
    yolo8_dest = MODELS_DIR / "yolov8n.pt"
    download_file(
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
        yolo8_dest,
    )

    # 2. YOLOv3 Darknet config, names, and weights for Tasks 2 & 3
    download_file(
        "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg",
        MODELS_DIR / "yolov3.cfg",
    )
    download_file(
        "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names",
        MODELS_DIR / "coco.names",
    )
    # Try official pjreddie URL, fall back to HuggingFace mirror if needed
    yolov3_weights = MODELS_DIR / "yolov3.weights"
    if not (yolov3_weights.exists() and yolov3_weights.stat().st_size > 0):
        try:
            download_file("https://pjreddie.com/media/files/yolov3.weights", yolov3_weights)
        except Exception as exc:
            print(f"[WARN] pjreddie.com failed ({exc}), trying mirror...")
            download_file(
                "https://huggingface.co/spaces/Hmrishav/yolov3-opencv/resolve/main/yolov3.weights",
                yolov3_weights,
            )

    # 3. Torchvision SSD300_VGG16 and RetinaNet_ResNet50_FPN_V2
    print("[TORCHVISION] Ensuring SSD300_VGG16_Weights.COCO_V1 is cached...")
    _ = ssd300_vgg16(weights=SSD300_VGG16_Weights.COCO_V1)
    print("[TORCHVISION] Ensuring RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1 is cached...")
    _ = retinanet_resnet50_fpn_v2(weights=RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1)

    # 4. MediaPipe Pose Landmarker Lite for Task 5
    download_file(
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
        MODELS_DIR / "pose_landmarker_lite.task",
    )


def prepare_coco_subset(num_images: int = 30, seed: int = 42) -> None:
    """Download COCO val2017 annotations, select a diverse subset, and download only those images."""
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)

    subset_ann_path = ANNOTATIONS_DIR / "instances_val2017_subset.json"
    manifest_path = DATA_DIR / "dataset_manifest.csv"

    if subset_ann_path.exists() and manifest_path.exists():
        existing_imgs = list(IMAGES_DIR.glob("*.jpg"))
        if len(existing_imgs) >= num_images:
            print(f"[SKIP] COCO subset already prepared ({len(existing_imgs)} images).")
            return

    full_ann_path = ANNOTATIONS_DIR / "instances_val2017.json"
    if not full_ann_path.exists():
        ann_zip = ANNOTATIONS_DIR / "annotations_trainval2017.zip"
        download_file(
            "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
            ann_zip,
        )
        print("[EXTRACT] Extracting instances_val2017.json from zip...")
        with zipfile.ZipFile(ann_zip, "r") as zf:
            with zf.open("annotations/instances_val2017.json") as src, open(full_ann_path, "wb") as dst:
                dst.write(src.read())
        ann_zip.unlink(missing_ok=True)
        print("[OK] Extracted instances_val2017.json and removed zip to save disk space.")

    print("[SELECT] Selecting reproducible diverse subset of COCO val2017 images...")
    with open(full_ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    cat_id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
    anns_by_img = {}
    for ann in coco["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    # Categorize candidate images to guarantee diversity (small, medium, large, crowded)
    candidates_small = []
    candidates_crowded = []
    candidates_vehicles = []
    candidates_indoor = []
    candidates_general = []

    vehicle_cats = {"car", "bus", "truck", "motorcycle", "bicycle"}
    indoor_cats = {"chair", "laptop", "tv", "keyboard", "mouse", "bottle", "book", "cup", "cell phone"}

    for img in coco["images"]:
        img_id = img["id"]
        anns = anns_by_img.get(img_id, [])
        if len(anns) < 2:
            continue
        areas = [a["area"] for a in anns if not a.get("iscrowd", 0)]
        if not areas:
            continue
        names = {cat_id_to_name[a["category_id"]] for a in anns}
        has_small = any(a < 32 * 32 for a in areas)
        if len(anns) >= 8 and has_small:
            candidates_crowded.append(img)
        elif has_small and "person" in names:
            candidates_small.append(img)
        elif names & vehicle_cats:
            candidates_vehicles.append(img)
        elif names & indoor_cats:
            candidates_indoor.append(img)
        else:
            candidates_general.append(img)

    rng = random.Random(seed)
    rng.shuffle(candidates_crowded)
    rng.shuffle(candidates_small)
    rng.shuffle(candidates_vehicles)
    rng.shuffle(candidates_indoor)
    rng.shuffle(candidates_general)

    selected = []
    seen_ids = set()
    buckets = [
        (candidates_crowded, 8),
        (candidates_small, 8),
        (candidates_vehicles, 7),
        (candidates_indoor, 7),
    ]
    for bucket, quota in buckets:
        count = 0
        for img in bucket:
            if img["id"] not in seen_ids:
                selected.append(img)
                seen_ids.add(img["id"])
                count += 1
                if count >= quota:
                    break

    for img in candidates_general + candidates_small + candidates_indoor + candidates_vehicles:
        if len(selected) >= num_images:
            break
        if img["id"] not in seen_ids:
            selected.append(img)
            seen_ids.add(img["id"])

    selected = selected[:num_images]
    selected_ids = {img["id"] for img in selected}
    selected_anns = [a for a in coco["annotations"] if a["image_id"] in selected_ids]

    subset_coco = {
        "info": coco.get("info", {}),
        "licenses": coco.get("licenses", []),
        "categories": coco["categories"],
        "images": selected,
        "annotations": selected_anns,
    }
    with open(subset_ann_path, "w", encoding="utf-8") as f:
        json.dump(subset_coco, f)
    print(f"[OK] Saved subset annotations: {len(selected)} images, {len(selected_anns)} annotations.")

    # Download each selected image and write dataset_manifest.csv
    manifest_rows = []
    for idx, img in enumerate(selected, 1):
        fname = img["file_name"]
        url = img.get("coco_url") or f"http://images.cocodataset.org/val2017/{fname}"
        dest = IMAGES_DIR / fname
        if not (dest.exists() and dest.stat().st_size > 0):
            print(f"[{idx}/{len(selected)}] Downloading {fname}...")
            urllib.request.urlretrieve(url, dest)
        anns = anns_by_img[img["id"]]
        areas = [a["area"] for a in anns]
        cats = sorted({cat_id_to_name[a["category_id"]] for a in anns})
        manifest_rows.append({
            "image_id": img["id"],
            "file_name": fname,
            "coco_url": url,
            "width": img["width"],
            "height": img["height"],
            "num_annotations": len(anns),
            "categories": ";".join(cats),
            "has_small": any(a < 32 * 32 for a in areas),
            "has_medium": any(32 * 32 <= a < 96 * 96 for a in areas),
            "has_large": any(a >= 96 * 96 for a in areas),
        })

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"[OK] Saved dataset manifest to {manifest_path}")

    # Remove huge full instances_val2017.json to keep disk usage lean
    if full_ann_path.exists():
        full_ann_path.unlink()
        print("[CLEANUP] Removed full instances_val2017.json after extracting subset.")


if __name__ == "__main__":
    download_models()
    prepare_coco_subset(num_images=30, seed=42)
    print("All assets downloaded and verified.")
