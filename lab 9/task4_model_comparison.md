# Task 4: Model Performance Discussion and Comparison

## 1. Experimental Context

All three object detectors—**YOLOv3** (Darknet 416x416 via OpenCV DNN), **SSD** (`SSD300-VGG16` via Torchvision `COCO_V1`), and **RetinaNet** (`RetinaNet-ResNet50-FPN-V2` via Torchvision `COCO_V1`)—were evaluated on the same reproducible subset of **30 COCO 2017 validation images** (212 ground-truth annotations across diverse indoor, outdoor, vehicle, and crowded scenes). Because PyTorch 2.10 on this machine has `CUDA Available: False` (the NVIDIA Quadro K1100M Kepler GPU is not supported by modern CUDA builds), all benchmarks were executed on the **Intel Core i7-4810MQ CPU** with batch size 1.

| Model | Input Resolution | Weight Size (MiB) | Mean Inf. Time (ms) | End-to-End Time (ms) | Inf. FPS | E2E FPS | Mean Conf. | Precision (IoU=0.50) | Recall (IoU=0.50) | F1 Score | AP50 | mAP50-95 | AP Small | AP Medium | AP Large |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv3 | 416x416 | 236.52 | 735.70 | 744.18 | 1.36 | 1.34 | 0.7835 | 0.8333 | 0.5714 | 0.6780 | 0.6157 | 0.3879 | 0.2657 | 0.4131 | 0.6157 |
| SSD | 300x300 | 135.99 | 877.64 | 882.99 | 1.14 | 1.13 | 0.6166 | 0.7458 | 0.4190 | 0.5366 | 0.4777 | 0.3077 | 0.1539 | 0.3288 | 0.5873 |
| RetinaNet | 800x1333 (dynamic) | 146.04 | 5346.22 | 5351.86 | 0.19 | 0.19 | 0.5063 | 0.4188 | 0.7000 | 0.5241 | 0.6776 | 0.4830 | 0.4144 | 0.4486 | 0.6725 |

---

## 2. Best Model for Real-Time Detection

- **Fastest model measured:** **YOLOv3** achieved the highest throughput on CPU at **1.36 Inference FPS** (**1.34 End-to-End FPS**) and the lowest mean inference latency (**735.70 ms**, median **678.43 ms**).
- **Comparison with SSD and RetinaNet:** SSD was slightly slower on this CPU (**1.14 Inference FPS**, **877.64 ms** mean inference time), while RetinaNet was roughly 7x slower (**0.19 FPS**, **5346.22 ms** mean inference time) because of its high dynamic input resolution (`800x1333`) and heavier ResNet-50 FPN backbone.
- **Is this real-time?** None of the three full-sized architectures achieved true video real-time speed (typically >= 15–30 FPS) on a 4-core laptop CPU. For genuine real-time webcam use on CPU-only hardware, a lightweight nano/tiny model such as YOLOv8n (used in Task 1) is needed. Among the three Task 2/3 models, **YOLOv3** is the closest to interactive speed while also maintaining solid detection quality (`AP50 = 0.6157`, `F1 = 0.6780`).

---

## 3. Best Model for Small-Object Recognition

- **Best small-object detector:** **RetinaNet (`RetinaNet-ResNet50-FPN-V2`)** clearly led on small objects (`area < 32^2` px), achieving **AP Small = 0.4144**, compared to **0.2657** for YOLOv3 and **0.1539** for SSD.
- **Recall and detection behavior:** RetinaNet also achieved the highest overall recall (**0.7000** at `conf >= 0.25, IoU=0.50`) and highest overall `mAP@0.50:0.95` (**0.4830**) and `AP50` (**0.6776**). Across the 30 images at `conf >= 0.25`, RetinaNet produced **351** detections compared to **144** for YOLOv3 and **118** for SSD. However, its higher sensitivity at `0.25` also introduced more false positives, lowering its threshold-specific precision (**0.4188**) and mean confidence (**0.5063**) relative to YOLOv3 (precision **0.8333**, mean confidence **0.7835**).
- **Why RetinaNet excels on small objects:** RetinaNet resizes images to `800x1333`, preserving far more spatial detail for small objects than SSD's `300x300` or YOLOv3's `416x416` inputs. In addition, its Feature Pyramid Network (FPN) combines high-resolution shallow features with semantically strong deep features, and Focal Loss prevents easy background anchors from overwhelming training on small foreground targets.
- **Why SSD struggles on small objects:** SSD300 downscales inputs to `300x300` and predicts small objects from earlier VGG-16 conv layers (`conv4_3`) that lack top-down semantic context, causing many small background or crowded objects to be missed (`AP Small = 0.1539`, `Recall = 0.4190`).

---

## 4. Best Model for Resource-Limited (CPU-Only) Systems

- **CPU speed vs. weight size trade-off:**
  - **YOLOv3** delivered the fastest CPU inference (**1.34 End-to-End FPS**) and highest F1 score (**0.6780**), despite having the largest weight file (**236.52 MiB** plus `0.01 MiB` config). OpenCV's DNN CPU backend executed Darknet convolutions more efficiently than Torchvision's VGG-16 SSD implementation on this CPU.
  - **SSD300-VGG16** had the smallest weight file (**135.99 MiB**), making it the lightest in disk storage, though its CPU speed (**1.13 End-to-End FPS**) and accuracy (**mAP50-95 = 0.3077**) both trailed YOLOv3.
  - **RetinaNet** (`146.04 MiB`) is unsuitable for resource-limited CPU-only systems due to its ~5.35 s per-frame latency.
- **Suitability:** For a CPU-only machine where execution speed and accuracy both matter, **YOLOv3** is the most practical choice among these three models. If disk footprint is strictly constrained below ~150 MiB, **SSD300-VGG16** is the smallest, though a modern lightweight model (e.g., YOLOv8n at `6.25 MiB`) would be preferred in practice.

---

## 5. Brief Architecture Summary

- **YOLOv3:** A single-stage Darknet-53 detector that predicts bounding boxes, objectness, and class probabilities at three spatial scales (`13x13`, `26x26`, `52x52` for 416x416 input) using residual connections and feature concatenation.
- **SSD (SSD300-VGG16):** A single-stage detector built on VGG-16 that places dense default (anchor) boxes across six multi-scale feature maps, predicting class scores and box offsets in one forward pass at fixed `300x300` resolution.
- **RetinaNet (ResNet50-FPN-V2):** A single-stage detector pairing a ResNet-50 backbone with a top-down Feature Pyramid Network (FPN) and Focal Loss, which down-weights easy background examples so the detector focuses on hard, often small objects.

---

## 6. Final Recommendation Table

| Use Case | Best Model | Measured Evidence | Reason |
|---|---|---|---|
| Real-time detection | YOLOv3 | 1.36 Inference FPS, 1.34 End-to-End FPS, 735.70 ms mean inference | Lowest latency and highest CPU throughput among the three evaluated models, with strong F1 (0.6780). |
| Small-object recognition | RetinaNet | AP Small = 0.4144, Recall = 0.7000, mAP50-95 = 0.4830 | High input resolution (800x1333) + FPN + Focal Loss preserve fine spatial detail and detect small targets missed by SSD/YOLOv3. |
| Resource-limited systems (CPU-only) | YOLOv3 (speed/accuracy) / SSD (storage) | YOLOv3: 1.34 E2E FPS, 236.52 MiB; SSD: 1.13 E2E FPS, 135.99 MiB | YOLOv3 runs fastest on CPU with much higher AP50 (0.6157 vs 0.4777); SSD has the smallest weight file. |

---

## 7. Limitations

1. **Dataset Subset Size:** Metrics were measured on a 30-image (212-annotation) subset of COCO `val2017`, not the full 5,000-image validation set.
2. **Hardware:** All measurements were collected on a 4-core CPU (`i7-4810MQ`) without CUDA acceleration; relative rankings can shift on modern GPUs.
3. **Input Resolution Differences:** Each model used its standard documented input resolution (`300x300`, `416x416`, and `800x1333`), which directly affects both latency and small-object recall.
4. **Pretrained Classes:** All three models are restricted to the 80 COCO object categories.
