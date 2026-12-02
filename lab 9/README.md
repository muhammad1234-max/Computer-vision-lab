# Computer Vision Lab 09: Object Detection, Benchmarking, and Real-Time Pose Estimation

## Objectives

1. Implement real-time lab asset detection from a live webcam feed using a lightweight pretrained YOLO model (`YOLOv8n`).
2. Implement and run three established object detection architectures—**YOLOv3**, **SSD (`SSD300-VGG16`)**, and **RetinaNet (`RetinaNet-ResNet50-FPN-V2`)**—on a common COCO `val2017` image subset.
3. Benchmark all three detectors for inference latency, end-to-end FPS, model weight size, detection confidence, and COCO accuracy (`Precision`, `Recall`, `F1`, `AP50`, `mAP50-95`, and scale-specific `AP`).
4. Compare and discuss which architecture is best suited for real-time detection, small-object recognition, and CPU-only resource-limited systems.
5. Implement real-time human pose estimation from a webcam feed using MediaPipe Pose Landmarker, including skeleton rendering, coordinate logging, and elbow/knee joint-angle calculation.

## Libraries and Pretrained Models

- **Python:** 3.13.7 (Windows 10 Pro, 64-bit, Intel Core i7-4810MQ CPU, 7.88 GB RAM)
- **Libraries:** `opencv-python`, `torch` (CPU), `torchvision`, `ultralytics`, `mediapipe`, `pycocotools`, `numpy`, `pandas`, `matplotlib`, `Pillow`, `requests`, `pytest`
- **Pretrained Models:**
  - Task 1: `yolov8n.pt` (Ultralytics YOLOv8n, COCO 80 classes, `6.25 MiB`)
  - Tasks 2 & 3:
    - `yolov3.weights` + `yolov3.cfg` (Darknet YOLOv3 via OpenCV DNN, 416x416, `236.52 MiB`)
    - `SSD300_VGG16_Weights.COCO_V1` (Torchvision, 300x300, `135.99 MiB`)
    - `RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1` (Torchvision, 800x1333 dynamic, `146.04 MiB`)
  - Task 5: `pose_landmarker_lite.task` (MediaPipe Pose Landmarker Lite, 33 landmarks)

## Environment Setup (Windows PowerShell)

```powershell
cd CV_Lab_09
python -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python download_assets.py
```

## Execution Commands

Run all offline tasks (Tasks 2, 3, 4, and unit tests):

```powershell
.\.venv\Scripts\python.exe run_all.py --offline
```

Run individual tasks:

```powershell
.\.venv\Scripts\python.exe run_all.py --task 1   # Live YOLO webcam detection
.\.venv\Scripts\python.exe run_all.py --task 2   # YOLOv3, SSD, RetinaNet on COCO subset
.\.venv\Scripts\python.exe run_all.py --task 3   # Full benchmark and plots
.\.venv\Scripts\python.exe run_all.py --task 4   # Generate Task 4 comparison summary CSV
.\.venv\Scripts\python.exe run_all.py --task 5   # Live Pose Estimation + joint angles
.\.venv\Scripts\python.exe run_all.py --all      # Run complete pipeline
```

Run unit tests:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_lab09.py -v
```

### Webcam Controls (Tasks 1 and 5)

- `Q`: Quit and release webcam
- `S`: Save screenshot to `screenshots/`
- `R`: Start or stop MP4 video recording

## Actual Benchmark Results (30 COCO val2017 Images, CPU, Batch Size 1)

| Model | Input Size | Weight Size (MiB) | Mean Inf. (ms) | E2E Time (ms) | Inf. FPS | E2E FPS | F1 (IoU=0.50) | AP50 | mAP50-95 | AP Small |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv3 | 416x416 | 236.52 | 735.70 | 744.18 | 1.36 | 1.34 | 0.6780 | 0.6157 | 0.3879 | 0.2657 |
| SSD | 300x300 | 135.99 | 877.64 | 882.99 | 1.14 | 1.13 | 0.5366 | 0.4777 | 0.3077 | 0.1539 |
| RetinaNet | 800x1333 | 146.04 | 5346.22 | 5351.86 | 0.19 | 0.19 | 0.5241 | 0.6776 | 0.4830 | 0.4144 |

## Folder Structure

- `download_assets.py` — Downloads pretrained models and prepares the 30-image COCO `val2017` subset.
- `coco_utils.py` — Shared COCO category ID mapping, IoU, box conversion, and drawing helpers.
- `task1_yolo_webcam.py` — Live YOLOv8n webcam lab-asset detector.
- `task2_object_detection.py` — Runs YOLOv3, SSD, and RetinaNet on the common dataset and saves comparison panels.
- `task3_model_benchmark.py` — Measures latency, FPS, model sizes, confidence, and COCO accuracy, and generates charts.
- `task4_model_comparison.md` — Comparative performance discussion grounded in Task 3 measurements.
- `task5_pose_estimation.py` — Real-time MediaPipe pose estimation with elbow/knee angle calculation.
- `run_all.py` — Master orchestration script.
- `tests/test_lab09.py` — Automated unit tests.
- `outputs/` — Saved CSVs, annotated images, charts, screenshots, videos, and execution logs.

## Known Limitations

- Inference was performed on CPU (`Intel Core i7-4810MQ`) because the system's legacy NVIDIA Quadro K1100M (Kepler) does not support CUDA in PyTorch 2.10.
- The Task 2/3 evaluation uses a 30-image reproducible subset of COCO `val2017` rather than the full 5,000-image validation set.
- Pretrained models are limited to standard COCO 80 object categories.
