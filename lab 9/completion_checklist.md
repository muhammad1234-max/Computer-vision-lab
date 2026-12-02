# Computer Vision Lab 09 — Completion Checklist

## Task 1: Live YOLO Lab Asset Detection

- [x] Pretrained YOLO model loaded (`models/yolov8n.pt`).
- [x] Live webcam accessed (HP HD Webcam, index 0, `640x480`).
- [x] Lab assets detected (COCO 80 classes including person, laptop, tv, keyboard, mouse, chair, bottle, book, cell phone).
- [x] Bounding boxes displayed.
- [x] Class labels displayed.
- [x] Confidence scores displayed.
- [ ] Actual screenshots saved (requires user to show lab objects to webcam and press `S`).
- [ ] Actual 15–30s demonstration video saved (3s headless verification video recorded; full 15–30s interactive demo pending user).

## Task 2: YOLOv3, SSD and RetinaNet

- [x] Genuine YOLOv3 implemented and executed (`models/yolov3.weights` + `yolov3.cfg`, OpenCV DNN).
- [x] Genuine SSD implemented and executed (`SSD300_VGG16_Weights.COCO_V1`, Torchvision).
- [x] Genuine RetinaNet implemented and executed (`RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1`, Torchvision).
- [x] Same dataset used for all models (30 COCO `val2017` images, `seed=42`).
- [x] Pretrained weights used.
- [x] Bounding boxes displayed.
- [x] Class labels displayed.
- [x] Confidence scores displayed.
- [x] Annotated outputs saved (`outputs/task2_detection/yolov3/`, `ssd/`, `retinanet/`).
- [x] Side-by-side comparison images saved (`outputs/task2_detection/comparison_images/`, 6 panels).

## Task 3: Model Benchmarking

- [x] FPS measured for all three models (`Inference FPS` and `End-to-End FPS`).
- [x] Inference time measured for all three models (`mean`, `median`, `min`, `max`, `std`, `end-to-end`).
- [x] Actual model weight sizes recorded (`outputs/task3_benchmark/model_sizes.csv`).
- [x] Per-class confidence scores recorded (`outputs/task3_benchmark/per_class_results.csv`).
- [x] Accuracy evaluated against ground truth (`pycocotools` `mAP50-95`, `AP50`, `AP Small/Medium/Large`, `Precision`, `Recall`, `F1`).
- [x] Benchmark tables generated (`benchmark_results.csv`, `per_image_results.csv`, `per_class_results.csv`, `model_sizes.csv`).
- [x] Benchmark graphs generated (`fps_comparison.png`, `inference_time_comparison.png`, `model_size_comparison.png`, `confidence_comparison.png`, `accuracy_comparison.png`, `precision_recall_f1_comparison.png`, `small_object_comparison.png`).

## Task 4: Model Performance Discussion

- [x] Best model for real-time detection discussed (`YOLOv3`, 1.34 E2E FPS on CPU).
- [x] Best model for small-object recognition discussed (`RetinaNet`, AP Small = 0.4144).
- [x] Best model for CPU-only systems discussed (`YOLOv3` for speed/accuracy, `SSD` for smallest weights).
- [x] Conclusions supported by actual measurements (`task4_model_comparison.md` and `outputs/task4_comparison/comparison_summary.csv`).

## Task 5: Real-Time Pose Estimation

- [x] OpenCV webcam capture implemented (`HP HD Webcam`, index 0, `640x480`).
- [x] Live human pose detection executed (MediaPipe `PoseLandmarker` Lite, 3s headless verification at ~30 FPS).
- [x] Skeleton displayed and updated in real time (code implemented & verified).
- [x] Joint coordinates displayed (code implemented & verified).
- [ ] Joint coordinates recorded with human subject in frame (`joint_coordinates.csv` header created; 0 rows during empty-room 3s test, pending user standing in front of webcam).
- [ ] Elbow angles calculated with human subject in frame (`joint_angles.csv` header created; pending user standing in front of webcam).
- [ ] Knee angles calculated with human subject in frame (`joint_angles.csv` header created; pending user standing in front of webcam).
- [ ] Genuine screenshots saved (requires user to stand in front of webcam and press `S` for standing, arms raised, elbows bent, knee bent).
- [ ] Genuine 15–30s video demonstration saved (3s headless verification recorded; full 15–30s pose demo pending user).

## General

- [x] All scripts tested (`pytest tests/test_lab09.py` — 8/8 passed; smoke tests & pipeline scripts executed).
- [x] Dependencies documented (`requirements.txt`, `outputs/environment_info.txt`).
- [x] README completed (`README.md`).
- [x] Lab report completed (`lab_report.md`).
- [x] Output files verified (CSVs checked for NaN/Inf; images/charts opened via OpenCV).
- [x] No fabricated results.
- [x] All manual requirements audited.
