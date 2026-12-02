"""
Task 3: Comprehensive Benchmarking of YOLOv3, SSD300-VGG16, and RetinaNet-ResNet50-FPN-V2
on the common COCO val2017 subset.
"""

import csv
import json
import os
import statistics
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from coco_utils import COCO_ID_TO_NAME, calculate_fps, compute_iou
from task2_object_detection import TorchvisionDetector, YOLOv3Detector

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs" / "task3_benchmark"

os.environ["TORCH_HOME"] = str(MODELS_DIR / "torch_cache")


def find_torch_checkpoint(prefix: str) -> Path:
    ckpt_dir = MODELS_DIR / "torch_cache" / "hub" / "checkpoints"
    matches = sorted(ckpt_dir.glob(f"{prefix}*.pth"))
    if not matches:
        raise FileNotFoundError(f"No checkpoint matching {prefix}*.pth in {ckpt_dir}")
    return matches[0]


def get_model_size_records() -> List[dict]:
    yolov3_w = MODELS_DIR / "yolov3.weights"
    yolov3_cfg = MODELS_DIR / "yolov3.cfg"
    ssd_w = find_torch_checkpoint("ssd300_vgg16")
    ret_w = find_torch_checkpoint("retinanet_resnet50_fpn_v2")

    def row(name: str, artifact: str, path: Path) -> dict:
        size_bytes = path.stat().st_size
        return {
            "Model": name,
            "Artifact": artifact,
            "File": path.name,
            "Size (Bytes)": size_bytes,
            "Size (MiB)": round(size_bytes / (1024 * 1024), 2),
        }

    return [
        row("YOLOv3", "Weights", yolov3_w),
        row("YOLOv3", "Config", yolov3_cfg),
        row("SSD", "Weights", ssd_w),
        row("RetinaNet", "Weights", ret_w),
    ]


def compute_prf1_class_aware(
    coco_gt: COCO,
    preds_by_img: Dict[int, List[dict]],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
) -> Tuple[float, float, float, Dict[int, dict]]:
    """
    One-to-one class-aware greedy matching at IoU >= 0.50 and conf >= 0.25.
    Returns overall (precision, recall, f1) and per-category stats.
    """
    per_cat = {}  # cat_id -> {tp, fp, fn, confs}

    def ensure_cat(cid: int) -> dict:
        if cid not in per_cat:
            per_cat[cid] = {"tp": 0, "fp": 0, "fn": 0, "confs": []}
        return per_cat[cid]

    for img_id in coco_gt.getImgIds():
        ann_ids = coco_gt.getAnnIds(imgIds=[img_id])
        anns = coco_gt.loadAnns(ann_ids)

        # Group non-crowd GT boxes by category
        gt_by_cat: Dict[int, List[Tuple[List[float], bool]]] = {}
        for ann in anns:
            if ann.get("iscrowd", 0) == 1:
                continue
            x, y, w, h = ann["bbox"]
            cid = ann["category_id"]
            gt_by_cat.setdefault(cid, []).append(([x, y, x + w, y + h], False))

        preds = [p for p in preds_by_img.get(img_id, []) if p["confidence"] >= conf_threshold]
        preds.sort(key=lambda d: d["confidence"], reverse=True)

        # Track matched GT boxes
        matched = {cid: [False] * len(boxes) for cid, boxes in gt_by_cat.items()}

        for pred in preds:
            cid = pred["category_id"]
            entry = ensure_cat(cid)
            entry["confs"].append(pred["confidence"])

            gt_list = gt_by_cat.get(cid, [])
            best_iou = 0.0
            best_idx = -1
            for idx, (gt_box, _) in enumerate(gt_list):
                if matched[cid][idx]:
                    continue
                iou = compute_iou(pred["bbox_xyxy"], gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_idx >= 0 and best_iou >= iou_threshold:
                matched[cid][best_idx] = True
                entry["tp"] += 1
            else:
                entry["fp"] += 1

        for cid, gt_list in gt_by_cat.items():
            entry = ensure_cat(cid)
            unmatched = sum(1 for m in matched[cid] if not m)
            entry["fn"] += unmatched

    total_tp = sum(v["tp"] for v in per_cat.values())
    total_fp = sum(v["fp"] for v in per_cat.values())
    total_fn = sum(v["fn"] for v in per_cat.values())

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1, per_cat


def evaluate_coco_ap(coco_gt: COCO, preds_by_img: Dict[int, List[dict]]) -> dict:
    """Run official pycocotools COCOeval using low-confidence predictions (>= 0.01)."""
    coco_dets = []
    for img_id, dets in preds_by_img.items():
        for d in dets:
            x1, y1, x2, y2 = d["bbox_xyxy"]
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            if w <= 0 or h <= 0:
                continue
            coco_dets.append({
                "image_id": int(img_id),
                "category_id": int(d["category_id"]),
                "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                "score": round(float(d["confidence"]), 6),
            })

    if not coco_dets:
        return {"mAP50_95": 0.0, "AP50": 0.0, "AP_small": 0.0, "AP_medium": 0.0, "AP_large": 0.0}

    coco_dt = coco_gt.loadRes(coco_dets)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    stats = coco_eval.stats
    return {
        "mAP50_95": float(max(0.0, stats[0])),
        "AP50": float(max(0.0, stats[1])),
        "AP_small": float(max(0.0, stats[3])),
        "AP_medium": float(max(0.0, stats[4])),
        "AP_large": float(max(0.0, stats[5])),
    }


def benchmark_model(
    detector,
    image_items: List[Tuple[int, str, np.ndarray]],
    coco_gt: COCO,
    weight_mib: float,
    warmup_iters: int = 5,
    eval_conf: float = 0.01,
    vis_conf: float = 0.25,
) -> Tuple[dict, List[dict], List[dict]]:
    """Run warm-up, timed inference + end-to-end measurement, and accuracy evaluation."""
    print(f"\n[Benchmark] Running {warmup_iters} warm-up iterations for {detector.name}...")
    sample_img = image_items[0][2]
    for _ in range(warmup_iters):
        _ = detector.predict(sample_img, conf_threshold=eval_conf)

    inf_times_ms: List[float] = []
    e2e_times_ms: List[float] = []
    preds_by_img: Dict[int, List[dict]] = {}
    per_image_rows: List[dict] = []
    vis_confs_all: List[float] = []

    print(f"[Benchmark] Timing {len(image_items)} images for {detector.name}...")
    for img_id, fname, img_bgr in image_items:
        h, w = img_bgr.shape[:2]

        t_e2e_start = time.perf_counter()
        preprocessed = detector.preprocess(img_bgr)
        if isinstance(detector, YOLOv3Detector):
            prep_input = preprocessed[0]
        else:
            prep_input = preprocessed

        t_inf_start = time.perf_counter()
        raw_out = detector.forward_only(prep_input)
        t_inf_end = time.perf_counter()

        dets = detector.postprocess(raw_out, w, h, conf_threshold=eval_conf)
        t_e2e_end = time.perf_counter()

        inf_ms = (t_inf_end - t_inf_start) * 1000.0
        e2e_ms = (t_e2e_end - t_e2e_start) * 1000.0
        inf_times_ms.append(inf_ms)
        e2e_times_ms.append(e2e_ms)
        preds_by_img[img_id] = dets

        vis_dets = [d for d in dets if d["confidence"] >= vis_conf]
        vis_confs = [d["confidence"] for d in vis_dets]
        vis_confs_all.extend(vis_confs)

        per_image_rows.append({
            "Model": detector.name,
            "Image ID": img_id,
            "File Name": fname,
            "Width": w,
            "Height": h,
            "Inference Time (ms)": round(inf_ms, 3),
            "End-to-End Time (ms)": round(e2e_ms, 3),
            "Detections (>=0.25)": len(vis_dets),
            "Mean Confidence (>=0.25)": round(statistics.mean(vis_confs), 4) if vis_confs else 0.0,
        })

    total_inf_s = sum(inf_times_ms) / 1000.0
    total_e2e_s = sum(e2e_times_ms) / 1000.0
    inf_fps = calculate_fps(len(image_items), total_inf_s)
    e2e_fps = calculate_fps(len(image_items), total_e2e_s)

    ap_metrics = evaluate_coco_ap(coco_gt, preds_by_img)
    precision, recall, f1, per_cat = compute_prf1_class_aware(
        coco_gt, preds_by_img, conf_threshold=vis_conf, iou_threshold=0.50
    )

    summary_row = {
        "Model": detector.name,
        "Architecture Variant": detector.variant,
        "Device": "CPU",
        "Input Resolution": detector.input_resolution,
        "Number of Images": len(image_items),
        "Model Size (MiB)": weight_mib,
        "Mean Inference Time (ms)": round(statistics.mean(inf_times_ms), 2),
        "Median Inference Time (ms)": round(statistics.median(inf_times_ms), 2),
        "Min Inference Time (ms)": round(min(inf_times_ms), 2),
        "Max Inference Time (ms)": round(max(inf_times_ms), 2),
        "Std Inference Time (ms)": round(statistics.stdev(inf_times_ms), 2),
        "End-to-End Time (ms)": round(statistics.mean(e2e_times_ms), 2),
        "Inference FPS": round(inf_fps, 2),
        "End-to-End FPS": round(e2e_fps, 2),
        "Mean Confidence": round(statistics.mean(vis_confs_all), 4) if vis_confs_all else 0.0,
        "Min Confidence": round(min(vis_confs_all), 4) if vis_confs_all else 0.0,
        "Max Confidence": round(max(vis_confs_all), 4) if vis_confs_all else 0.0,
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1 Score": round(f1, 4),
        "AP50": round(ap_metrics["AP50"], 4),
        "mAP50-95": round(ap_metrics["mAP50_95"], 4),
        "AP Small": round(ap_metrics["AP_small"], 4),
        "AP Medium": round(ap_metrics["AP_medium"], 4),
        "AP Large": round(ap_metrics["AP_large"], 4),
    }

    per_class_rows: List[dict] = []
    for cid, stats in sorted(per_cat.items()):
        tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_c = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        confs = stats["confs"]
        per_class_rows.append({
            "Model": detector.name,
            "Category ID": cid,
            "Class Name": COCO_ID_TO_NAME.get(cid, f"id_{cid}"),
            "GT Count": tp + fn,
            "Detections (>=0.25)": len(confs),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Precision": round(p, 4),
            "Recall": round(r, 4),
            "F1 Score": round(f1_c, 4),
            "Mean Confidence": round(statistics.mean(confs), 4) if confs else 0.0,
        })

    return summary_row, per_image_rows, per_class_rows


def save_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def generate_charts(summary_rows: List[dict], out_dir: Path) -> None:
    models = [r["Model"] for r in summary_rows]
    x = np.arange(len(models))
    colors = ["#2b6cb0", "#dd6b20", "#2f855a"]

    # 1. FPS Comparison
    fig, ax = plt.subplots(figsize=(7, 4.5))
    w = 0.35
    ax.bar(x - w / 2, [r["Inference FPS"] for r in summary_rows], w, label="Inference FPS", color="#2b6cb0")
    ax.bar(x + w / 2, [r["End-to-End FPS"] for r in summary_rows], w, label="End-to-End FPS", color="#63b3ed")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Frames Per Second (FPS)")
    ax.set_title("Detection Speed Comparison (CPU, Batch Size 1)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "fps_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Inference Time Comparison
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(
        x - w / 2,
        [r["Mean Inference Time (ms)"] for r in summary_rows],
        w,
        yerr=[r["Std Inference Time (ms)"] for r in summary_rows],
        capsize=4,
        label="Mean Inference Time (ms)",
        color="#c53030",
    )
    ax.bar(x + w / 2, [r["End-to-End Time (ms)"] for r in summary_rows], w, label="Mean End-to-End Time (ms)", color="#fc8181")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Per-Frame Latency Comparison (Lower is Faster)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "inference_time_comparison.png", dpi=150)
    plt.close(fig)

    # 3. Model Size Comparison
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(models, [r["Model Size (MiB)"] for r in summary_rows], color=colors)
    ax.set_ylabel("Weight File Size (MiB)")
    ax.set_title("Pretrained Model Weight Size Comparison")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2, f"{h:.1f} MiB", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "model_size_comparison.png", dpi=150)
    plt.close(fig)

    # 4. Confidence Comparison
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(models, [r["Mean Confidence"] for r in summary_rows], color=colors)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Mean Confidence Score (>= 0.25)")
    ax.set_title("Mean Detection Confidence Comparison")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "confidence_comparison.png", dpi=150)
    plt.close(fig)

    # 5. Overall Accuracy / AP Comparison
    fig, ax = plt.subplots(figsize=(8, 4.8))
    w3 = 0.25
    ax.bar(x - w3, [r["mAP50-95"] for r in summary_rows], w3, label="mAP@0.50:0.95", color="#2f855a")
    ax.bar(x, [r["AP50"] for r in summary_rows], w3, label="AP@0.50", color="#68d391")
    ax.bar(x + w3, [r["F1 Score"] for r in summary_rows], w3, label="F1 (IoU=0.50, conf>=0.25)", color="#2b6cb0")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Score")
    ax.set_title("COCO Subset Detection Accuracy Comparison")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "accuracy_comparison.png", dpi=150)
    plt.close(fig)

    # 6. Precision, Recall, F1 Comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(x - w3, [r["Precision"] for r in summary_rows], w3, label="Precision", color="#3182ce")
    ax.bar(x, [r["Recall"] for r in summary_rows], w3, label="Recall", color="#ed8936")
    ax.bar(x + w3, [r["F1 Score"] for r in summary_rows], w3, label="F1 Score", color="#38a169")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Score (IoU=0.50, conf>=0.25)")
    ax.set_title("Precision, Recall, and F1 Score Comparison")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "precision_recall_f1_comparison.png", dpi=150)
    plt.close(fig)

    # 7. Small / Medium / Large Object AP Comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(x - w3, [r["AP Small"] for r in summary_rows], w3, label="AP Small (<32^2)", color="#805ad5")
    ax.bar(x, [r["AP Medium"] for r in summary_rows], w3, label="AP Medium", color="#319795")
    ax.bar(x + w3, [r["AP Large"] for r in summary_rows], w3, label="AP Large (>96^2)", color="#d69e2e")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("COCO AP")
    ax.set_title("Object Scale Performance (Small vs Medium vs Large)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "small_object_comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ann_path = DATA_DIR / "annotations" / "instances_val2017_subset.json"
    coco_gt = COCO(str(ann_path))

    image_items: List[Tuple[int, str, np.ndarray]] = []
    for img_id in coco_gt.getImgIds():
        info = coco_gt.loadImgs([img_id])[0]
        fname = info["file_name"]
        img_bgr = cv2.imread(str(DATA_DIR / "images" / fname))
        if img_bgr is None:
            raise FileNotFoundError(f"Missing image: {fname}")
        image_items.append((img_id, fname, img_bgr))

    size_rows = get_model_size_records()
    save_csv(OUTPUT_DIR / "model_sizes.csv", size_rows)
    weight_mib_map = {r["Model"]: r["Size (MiB)"] for r in size_rows if r["Artifact"] == "Weights"}

    detectors = [
        YOLOv3Detector(MODELS_DIR / "yolov3.cfg", MODELS_DIR / "yolov3.weights"),
        TorchvisionDetector("ssd", device="cpu"),
        TorchvisionDetector("retinanet", device="cpu"),
    ]

    summary_rows: List[dict] = []
    all_per_image: List[dict] = []
    all_per_class: List[dict] = []

    for det in detectors:
        s_row, img_rows, cls_rows = benchmark_model(
            det, image_items, coco_gt, weight_mib=weight_mib_map[det.name]
        )
        summary_rows.append(s_row)
        all_per_image.extend(img_rows)
        all_per_class.extend(cls_rows)

    save_csv(OUTPUT_DIR / "benchmark_results.csv", summary_rows)
    save_csv(OUTPUT_DIR / "per_image_results.csv", all_per_image)
    save_csv(OUTPUT_DIR / "per_class_results.csv", all_per_class)
    generate_charts(summary_rows, OUTPUT_DIR)

    print("\n[Task 3] Benchmark complete. Summary:")
    for r in summary_rows:
        print(
            f"  {r['Model']:10s} | Inf: {r['Mean Inference Time (ms)']:7.1f} ms ({r['Inference FPS']:5.2f} FPS) "
            f"| E2E FPS: {r['End-to-End FPS']:5.2f} | mAP: {r['mAP50-95']:.4f} | AP50: {r['AP50']:.4f} "
            f"| F1: {r['F1 Score']:.4f} | Size: {r['Model Size (MiB)']:.2f} MiB"
        )


if __name__ == "__main__":
    main()
