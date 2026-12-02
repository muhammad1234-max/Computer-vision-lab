# Computer Vision Lab 09

**Student Name:** ___________________________  
**Roll Number:** ___________________________  
**Section:** ___________________________  
**Date:** December 2, 2026  

---

## 1. Computer Vision Lab 09

This lab implements and evaluates modern object detection architectures and real-time human pose estimation using pretrained deep learning models in Python.

## 2. Objectives

1. Perform live webcam lab-asset detection using a pretrained YOLO model (`YOLOv8n`).
2. Implement and run **YOLOv3**, **SSD (`SSD300-VGG16`)**, and **RetinaNet (`RetinaNet-ResNet50-FPN-V2`)** on a common COCO `val2017` image subset.
3. Benchmark inference latency, end-to-end FPS, model weight size, detection confidence, and COCO accuracy (`Precision`, `Recall`, `F1`, `AP50`, `mAP50-95`, and scale-specific `AP`).
4. Compare the three detectors for real-time performance, small-object recognition, and CPU-only deployment.
5. Implement real-time webcam human pose estimation with skeleton overlay, joint coordinate logging, and elbow/knee joint-angle calculation.

## 3. Environment and Libraries

Full system details are recorded in `outputs/environment_info.txt`.

- **Operating System:** Microsoft Windows 10 Pro (64-bit, `10.0.19045`)
- **CPU:** Intel Core i7-4810MQ @ 2.80 GHz (4 cores, 8 logical processors)
- **RAM:** 7.88 GB
- **GPU / CUDA:** NVIDIA Quadro K1100M (2 GB Kepler, unsupported by PyTorch 2.10); `CUDA Available: False` — all inference executed on **CPU**
- **Python:** 3.13.7 (isolated `.venv` inside `CV_Lab_09/`)
- **Libraries:** `opencv-python==4.13.0`, `torch==2.10.0+cpu`, `torchvision==0.25.0+cpu`, `ultralytics==8.4.225`, `mediapipe==0.10.35`, `pycocotools==2.0.11`, `numpy==2.1.2`, `pandas==2.2.3`, `matplotlib==3.10.8`, `Pillow==12.3.0`, `requests==2.34.2`, `pytest==9.0.2`

---

## 4. Task 1: Live YOLO Object Detection

### Requirement
Use any YOLO version with a live webcam to detect lab assets, displaying bounding boxes, class labels, confidence scores, live FPS, and model name, with controls for quit (`Q`), screenshot (`S`), and recording (`R`).

### Implementation Approach
`task1_yolo_webcam.py` loads `models/yolov8n.pt` (`6.25 MiB`) via Ultralytics and opens webcam index `0` (`640x480`) using OpenCV (`CAP_DSHOW` with fallback to `CAP_ANY`). After a single warm-up frame, each captured frame is passed to `model.predict(conf=0.25, device="cpu")`. Detected objects are drawn with bounding boxes, class labels, confidence scores, and a top HUD showing `Model: YOLOv8n` and live FPS. All detections are logged frame-by-frame to `outputs/task1_yolo/detections.csv`.

### Results & Evidence
- Headless webcam verification (`--camera 0 --duration 3 --auto-record --no-display`) confirmed live webcam capture (`640x480`), model inference, and CSV/MP4 output generation (`outputs/task1_yolo/detections.csv`, `outputs/task1_yolo/webcam_detection.mp4`).
- **Interactive capture status:** Full 15–30 s demonstration video and multi-object lab-asset screenshots (`outputs/task1_yolo/screenshots/`) require physical object presentation in front of the webcam by the user.

---

## 5. Task 2: YOLOv3, SSD and RetinaNet

### Requirement
Implement and run YOLOv3, SSD, and RetinaNet on a common image dataset using pretrained weights, displaying bounding boxes, class labels, and confidence scores.

### Implementation Approach
`task2_object_detection.py` evaluates all three architectures on the exact same **30-image COCO `val2017` subset** (`data/dataset_manifest.csv`, 212 ground-truth annotations, selected with `seed=42` across crowded, small-object, vehicle, and indoor scenes):

1. **YOLOv3 (`YOLOv3Detector`):** Uses OpenCV DNN (`cv2.dnn.readNetFromDarknet`) with `yolov3.cfg` and `yolov3.weights` at `416x416` input resolution, `blobFromImage` normalization (`1/255.0`, `swapRB=True`), `obj_score * class_score` confidence, `cv2.dnn.NMSBoxes(nms_threshold=0.45)`, and `darknet_index_to_coco_id` mapping to official COCO category IDs.
2. **SSD (`TorchvisionDetector("ssd")`):** Uses Torchvision `ssd300_vgg16(weights=SSD300_VGG16_Weights.COCO_V1)` at `300x300` resolution with official `weights.transforms()` and built-in NMS.
3. **RetinaNet (`TorchvisionDetector("retinanet")`):** Uses Torchvision `retinanet_resnet50_fpn_v2(weights=RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1)` at `800x1333` dynamic resolution with official `weights.transforms()` and built-in NMS.

All visual comparisons use batch size 1 and a common confidence threshold of `0.25`.

### Results & Evidence
- Annotated images saved under `outputs/task2_detection/yolov3/`, `outputs/task2_detection/ssd/`, and `outputs/task2_detection/retinanet/`.
- Total detections (`conf >= 0.25`): **YOLOv3 = 144**, **SSD = 118**, **RetinaNet = 351** (saved in `yolov3_detections.json`, `ssd_detections.json`, `retinanet_detections.json`).
- Six side-by-side comparison panels saved in `outputs/task2_detection/comparison_images/` (e.g., `compare_000000508917.jpg`, `compare_000000323496.jpg`).

![Side-by-Side Comparison Sample](outputs/task2_detection/comparison_images/compare_000000508917.jpg)

---

## 6. Task 3: Experimental Results and Benchmarking

### Requirement
Measure and record detection speed (FPS), inference time per frame, model weight size, confidence scores, and accuracy on the common dataset.

### Implementation Approach
`task3_model_benchmark.py` loads each model, runs 5 warm-up iterations, and times all 30 images using `time.perf_counter()` with `torch.inference_mode()`. Forward-pass inference time and full end-to-end time (preprocess + forward + postprocess) are recorded separately. Low-confidence predictions (`>= 0.01`) are evaluated with `pycocotools` (`COCOeval`) for `mAP50-95`, `AP50`, `AP Small`, `AP Medium`, and `AP Large`, while `Precision`, `Recall`, and `F1` are computed using one-to-one class-aware greedy matching at `IoU >= 0.50` and `conf >= 0.25`.

### Overall Model Performance Table (30 COCO val2017 Images, CPU, Batch Size 1)

| Model | Variant | Input Resolution | Weight Size (MiB) | Mean Inf. (ms) | Median Inf. (ms) | E2E Time (ms) | Inf. FPS | E2E FPS | Mean Conf. | Precision | Recall | F1 | AP50 | mAP50-95 | AP Small | AP Medium | AP Large |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv3 | Darknet (OpenCV DNN) | 416x416 | 236.52 | 735.70 | 678.43 | 744.18 | 1.36 | 1.34 | 0.7835 | 0.8333 | 0.5714 | 0.6780 | 0.6157 | 0.3879 | 0.2657 | 0.4131 | 0.6157 |
| SSD | SSD300-VGG16 | 300x300 | 135.99 | 877.64 | 883.27 | 882.99 | 1.14 | 1.13 | 0.6166 | 0.7458 | 0.4190 | 0.5366 | 0.4777 | 0.3077 | 0.1539 | 0.3288 | 0.5873 |
| RetinaNet | ResNet50-FPN-V2 | 800x1333 | 146.04 | 5346.22 | 5362.82 | 5351.86 | 0.19 | 0.19 | 0.5063 | 0.4188 | 0.7000 | 0.5241 | 0.6776 | 0.4830 | 0.4144 | 0.4486 | 0.6725 |

### Generated Outputs & Graphs
- CSV tables: `outputs/task3_benchmark/benchmark_results.csv`, `per_image_results.csv`, `per_class_results.csv`, `model_sizes.csv`.
- Charts: `fps_comparison.png`, `inference_time_comparison.png`, `model_size_comparison.png`, `confidence_comparison.png`, `accuracy_comparison.png`, `precision_recall_f1_comparison.png`, `small_object_comparison.png`.

![FPS Comparison](outputs/task3_benchmark/fps_comparison.png)

![Accuracy Comparison](outputs/task3_benchmark/accuracy_comparison.png)

---

## 7. Task 4: Comparative Discussion

Detailed analysis is provided in `task4_model_comparison.md` and `outputs/task4_comparison/comparison_summary.csv`.

- **Real-time detection:** **YOLOv3** achieved the highest CPU speed (`1.36 Inference FPS`, `1.34 End-to-End FPS`, `735.70 ms` mean latency). While none of the three full-sized detectors reaches true 15–30 FPS video real-time speed on a 4-core CPU (where lightweight models like `YOLOv8n` are required), YOLOv3 is the fastest of the three.
- **Small-object recognition:** **RetinaNet** achieved the best small-object accuracy (`AP Small = 0.4144` vs. `0.2657` for YOLOv3 and `0.1539` for SSD) and highest overall `mAP50-95` (`0.4830`) and `Recall` (`0.7000`), driven by its `800x1333` input resolution, Feature Pyramid Network, and Focal Loss.
- **Resource-limited (CPU-only) systems:** **YOLOv3** provides the best CPU speed-accuracy balance (`1.34 E2E FPS`, `F1 = 0.6780`), whereas **SSD300-VGG16** has the smallest weight file (`135.99 MiB` vs. `146.04 MiB` for RetinaNet and `236.52 MiB` for YOLOv3).

---

## 8. Task 5: Real-Time Pose Estimation

### Requirement
Access the webcam using OpenCV, detect human pose frame by frame, draw skeletons and joint coordinates in real time, and optionally calculate joint angles.

### Implementation Approach
`task5_pose_estimation.py` uses MediaPipe `PoseLandmarker` (`models/pose_landmarker_lite.task`, `RunningMode.VIDEO`) on OpenCV webcam frames (`640x480`). It tracks all 33 landmarks, converts normalized coordinates to pixel coordinates, draws skeleton connections and joint markers for landmarks with `visibility >= 0.5`, displays live FPS and selected coordinates on screen, and computes **left elbow**, **right elbow**, **left knee**, and **right knee** angles in degrees using the dot-product vector formula. Coordinates, angles, and per-frame performance are saved to `joint_coordinates.csv`, `joint_angles.csv`, and `pose_performance.csv` under `outputs/task5_pose/`.

### Results & Evidence
- Headless webcam verification (`--camera 0 --duration 3 --auto-record --no-display`) processed **90 frames in 3.0 s** (~30 FPS) and verified `pose_performance.csv` and `pose_estimation.mp4` generation.
- **Interactive capture status:** Full 15–30 s demonstration video and pose screenshots (standing, arms raised, elbows bent, knee bent) require the user to stand in front of the webcam.

---

## 9. Conclusion

All five lab tasks were implemented, verified with automated unit tests (`8/8` passed in `tests/test_lab09.py`), and executed against genuine pretrained weights and a reproducible 30-image COCO `val2017` subset. The benchmark demonstrates the classic speed-vs-accuracy trade-off: **YOLOv3** leads in CPU throughput (`1.34 E2E FPS`) and F1 (`0.6780`), **SSD300-VGG16** has the smallest weight footprint (`135.99 MiB`), and **RetinaNet-ResNet50-FPN-V2** leads in overall `mAP50-95` (`0.4830`) and small-object detection (`AP Small = 0.4144`).

## 10. References

1. Redmon, J., & Farhadi, A. (2018). *YOLOv3: An Incremental Improvement*. arXiv:1804.02767.
2. Liu, W., et al. (2016). *SSD: Single Shot MultiBox Detector*. ECCV 2016.
3. Lin, T.-Y., et al. (2017). *Focal Loss for Dense Object Detection (RetinaNet)*. ICCV 2017.
4. Lin, T.-Y., et al. (2014). *Microsoft COCO: Common Objects in Context*. ECCV 2014.
5. Google MediaPipe Pose Landmarker Documentation & Ultralytics YOLOv8 Documentation.
