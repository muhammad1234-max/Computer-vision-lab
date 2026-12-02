"""
Task 1: Live YOLO Lab Asset Detection using YOLOv8n and OpenCV webcam capture.

Controls during live display:
    Q - Quit
    S - Save screenshot
    R - Start or stop video recording
"""

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = BASE_DIR / "models" / "yolov8n.pt"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs" / "task1_yolo"

# Common lab-relevant COCO classes (all genuinely present in YOLOv8n COCO weights)
LAB_ASSET_CLASSES = {
    "person", "chair", "laptop", "tv", "mouse", "keyboard",
    "cell phone", "book", "bottle", "cup", "backpack", "clock", "scissors",
}


def open_capture(camera_index: int, video_fallback: str | None = None):
    """Open webcam with Windows-friendly DSHOW fallback, or open video file if requested."""
    if video_fallback:
        cap = cv2.VideoCapture(video_fallback)
        if cap.isOpened():
            return cap, f"video:{video_fallback}", False
        raise RuntimeError(f"Could not open fallback video: {video_fallback}")

    for backend in (cv2.CAP_DSHOW, cv2.CAP_ANY):
        cap = cv2.VideoCapture(camera_index, backend)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                return cap, f"webcam:{camera_index}", True
        cap.release()
    raise RuntimeError(f"Could not access webcam at index {camera_index}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 1: Live YOLOv8n Lab Asset Detection")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--device", type=str, default="cpu", help="Inference device (default: cpu)")
    parser.add_argument("--duration", type=float, default=0.0, help="Optional max run duration in seconds (0 = until Q)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to YOLOv8 weights")
    parser.add_argument("--video-fallback", type=str, default=None, help="Optional video file fallback")
    parser.add_argument("--auto-record", action="store_true", help="Start recording automatically on launch")
    parser.add_argument("--no-display", action="store_true", help="Run without OpenCV GUI window")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.output_dir
    screenshots_dir = out_dir / "screenshots"
    screenshots_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "detections.csv"
    video_path = out_dir / "webcam_detection.mp4"

    print(f"[Task 1] Loading YOLOv8n from {args.model} on device={args.device}...")
    model = YOLO(str(args.model))
    model_name = "YOLOv8n"

    cap, source_desc, is_live_webcam = open_capture(args.camera, args.video_fallback)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    print(f"[Task 1] Opened {source_desc} ({frame_w}x{frame_h}). Live webcam={is_live_webcam}")
    if not args.no_display:
        print("[Task 1] Controls: Q = Quit | S = Save Screenshot | R = Start/Stop Recording")

    recording = args.auto_record
    writer = None
    if recording:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, 15.0, (frame_w, frame_h))
        print(f"[Task 1] Recording started -> {video_path}")

    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "timestamp", "frame_number", "detected_class",
        "confidence", "x1", "y1", "x2", "y2", "fps",
    ])

    # Warm up YOLO model on a dummy frame so duration timer reflects active capture
    import numpy as np
    _ = model.predict(source=np.zeros((frame_h, frame_w, 3), dtype=np.uint8), conf=args.conf, device=args.device, verbose=False)

    frame_num = 0
    screenshot_count = 0
    start_time = time.perf_counter()
    prev_time = start_time

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_num += 1
            results = model.predict(
                source=frame,
                conf=args.conf,
                device=args.device,
                verbose=False,
            )

            now = time.perf_counter()
            dt = max(now - prev_time, 1e-6)
            fps = 1.0 / dt
            prev_time = now
            ts_str = datetime.now().isoformat(timespec="milliseconds")

            annotated = frame.copy()
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    cls_name = model.names[cls_id]
                    conf = float(box.conf[0].item())
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]

                    is_lab_asset = cls_name in LAB_ASSET_CLASSES
                    color = (0, 220, 0) if is_lab_asset else (255, 180, 0)

                    cv2.rectangle(
                        annotated,
                        (int(round(x1)), int(round(y1))),
                        (int(round(x2)), int(round(y2))),
                        color,
                        2,
                    )
                    label = f"{cls_name} {conf:.2f}"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                    ty = max(int(round(y1)), th + 6)
                    cv2.rectangle(
                        annotated,
                        (int(round(x1)), ty - th - 6),
                        (int(round(x1)) + tw + 4, ty),
                        color,
                        -1,
                    )
                    cv2.putText(
                        annotated,
                        label,
                        (int(round(x1)) + 2, ty - 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 0, 0),
                        2,
                        cv2.LINE_AA,
                    )

                    csv_writer.writerow([
                        ts_str,
                        frame_num,
                        cls_name,
                        f"{conf:.4f}",
                        f"{x1:.2f}",
                        f"{y1:.2f}",
                        f"{x2:.2f}",
                        f"{y2:.2f}",
                        f"{fps:.2f}",
                    ])

            # HUD overlay: model name, live FPS, recording indicator
            rec_text = " | REC" if recording else ""
            hud = f"Model: {model_name} | FPS: {fps:.1f}{rec_text}"
            cv2.rectangle(annotated, (0, 0), (420, 34), (20, 20, 20), -1)
            cv2.putText(
                annotated, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (0, 255, 255) if not recording else (0, 80, 255), 2, cv2.LINE_AA
            )

            if recording and writer is not None:
                writer.write(annotated)

            if not args.no_display:
                cv2.imshow("Task 1 - Live YOLOv8n Lab Asset Detection", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    print("[Task 1] Quit requested by user.")
                    break
                elif key in (ord("s"), ord("S")):
                    screenshot_count += 1
                    shot_path = screenshots_dir / f"yolo_shot_{screenshot_count:02d}.png"
                    cv2.imwrite(str(shot_path), annotated)
                    print(f"[Task 1] Saved screenshot: {shot_path}")
                elif key in (ord("r"), ord("R")):
                    recording = not recording
                    if recording:
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(video_path), fourcc, 15.0, (frame_w, frame_h))
                        print(f"[Task 1] Recording started -> {video_path}")
                    else:
                        if writer is not None:
                            writer.release()
                            writer = None
                        print("[Task 1] Recording stopped.")

            if args.duration > 0 and (now - start_time) >= args.duration:
                print(f"[Task 1] Reached target duration ({args.duration:.1f}s).")
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        csv_file.close()
        if not args.no_display:
            cv2.destroyAllWindows()

    print(f"[Task 1] Processed {frame_num} frames. CSV saved to {csv_path}")


if __name__ == "__main__":
    main()
