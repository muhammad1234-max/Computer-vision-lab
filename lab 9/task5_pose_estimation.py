"""
Task 5: Real-Time Human Pose Estimation with MediaPipe Pose Landmarker and OpenCV.
Includes skeleton rendering, real-time coordinate tracking, and elbow/knee joint-angle calculation.

Controls during live display:
    Q - Quit
    S - Save screenshot
    R - Start or stop video recording
"""

import argparse
import csv
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = BASE_DIR / "models" / "pose_landmarker_lite.task"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs" / "task5_pose"

POSE_LANDMARK_NAMES: List[str] = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

POSE_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]

JOINT_ANGLE_TRIPLETS: Dict[str, Tuple[int, int, int]] = {
    "left_elbow": (11, 13, 15),
    "right_elbow": (12, 14, 16),
    "left_knee": (23, 25, 27),
    "right_knee": (24, 26, 28),
}

HUD_LANDMARKS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def calculate_angle_deg(
    point_a: Sequence[float],
    point_b: Sequence[float],
    point_c: Sequence[float],
) -> Optional[float]:
    """
    Calculate the angle ABC (in degrees, 0..180) at vertex B using:
        BA = A - B, BC = C - B
        angle = arccos(dot(BA, BC) / (norm(BA) * norm(BC)))
    Returns None if either vector has near-zero length.
    """
    a = np.asarray(point_a, dtype=np.float64)
    b = np.asarray(point_b, dtype=np.float64)
    c = np.asarray(point_c, dtype=np.float64)

    ba = a - b
    bc = c - b
    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba < 1e-8 or norm_bc < 1e-8:
        return None

    cosine = float(np.dot(ba, bc) / (norm_ba * norm_bc))
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def normalized_to_pixel(
    norm_x: float, norm_y: float, frame_w: int, frame_h: int
) -> Tuple[int, int]:
    """Convert normalized [0, 1] landmark coordinates to pixel coordinates."""
    px = int(round(max(0.0, min(1.0, norm_x)) * (frame_w - 1)))
    py = int(round(max(0.0, min(1.0, norm_y)) * (frame_h - 1)))
    return px, py


def open_capture(camera_index: int, video_fallback: Optional[str] = None):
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
    parser = argparse.ArgumentParser(description="Task 5: Real-Time Pose Estimation")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to pose_landmarker_lite.task")
    parser.add_argument("--vis-threshold", type=float, default=0.5, help="Minimum landmark visibility (default: 0.5)")
    parser.add_argument("--duration", type=float, default=0.0, help="Optional max duration in seconds (0 = until Q)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory")
    parser.add_argument("--video-fallback", type=str, default=None, help="Optional fallback video file")
    parser.add_argument("--auto-record", action="store_true", help="Start recording automatically")
    parser.add_argument("--no-display", action="store_true", help="Run without OpenCV GUI window")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.output_dir
    screenshots_dir = out_dir / "screenshots"
    screenshots_dir.mkdir(parents=True, exist_ok=True)

    coords_csv_path = out_dir / "joint_coordinates.csv"
    angles_csv_path = out_dir / "joint_angles.csv"
    perf_csv_path = out_dir / "pose_performance.csv"
    video_path = out_dir / "pose_estimation.mp4"

    base_options = mp_tasks.BaseOptions(model_asset_path=str(args.model))
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    cap, source_desc, is_live_webcam = open_capture(args.camera, args.video_fallback)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    print(f"[Task 5] Opened {source_desc} ({frame_w}x{frame_h}). Live webcam={is_live_webcam}")
    if not args.no_display:
        print("[Task 5] Controls: Q = Quit | S = Save Screenshot | R = Start/Stop Recording")

    recording = args.auto_record
    writer = None
    if recording:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, 15.0, (frame_w, frame_h))
        print(f"[Task 5] Recording started -> {video_path}")

    coords_file = open(coords_csv_path, "w", newline="", encoding="utf-8")
    coords_writer = csv.writer(coords_file)
    coords_writer.writerow([
        "Timestamp", "Frame Number", "Landmark ID", "Landmark Name",
        "Normalized X", "Normalized Y", "Normalized Z", "Pixel X", "Pixel Y", "Visibility",
    ])

    angles_file = open(angles_csv_path, "w", newline="", encoding="utf-8")
    angles_writer = csv.writer(angles_file)
    angles_writer.writerow([
        "Timestamp", "Frame Number", "Joint Name", "Angle (deg)",
        "Vertex Pixel X", "Vertex Pixel Y", "Min Visibility",
    ])

    perf_file = open(perf_csv_path, "w", newline="", encoding="utf-8")
    perf_writer = csv.writer(perf_file)
    perf_writer.writerow(["Frame Number", "Inference Time (ms)", "FPS", "Detected Pose"])

    frame_num = 0
    screenshot_count = 0
    start_time = time.perf_counter()
    prev_time = start_time
    last_timestamp_ms = -1

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_num += 1
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            elapsed_ms = int((time.perf_counter() - start_time) * 1000)
            if elapsed_ms <= last_timestamp_ms:
                elapsed_ms = last_timestamp_ms + 1
            last_timestamp_ms = elapsed_ms

            t_inf0 = time.perf_counter()
            result = landmarker.detect_for_video(mp_image, elapsed_ms)
            t_inf1 = time.perf_counter()
            inf_ms = (t_inf1 - t_inf0) * 1000.0

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            ts_str = datetime.now().isoformat(timespec="milliseconds")

            annotated = frame.copy()
            detected_pose = bool(result.pose_landmarks)
            perf_writer.writerow([frame_num, f"{inf_ms:.2f}", f"{fps:.2f}", detected_pose])

            if detected_pose:
                landmarks = result.pose_landmarks[0]
                pixel_pts: Dict[int, Tuple[int, int, float]] = {}

                for idx, lm in enumerate(landmarks):
                    vis = float(getattr(lm, "visibility", 1.0) or 0.0)
                    px, py = normalized_to_pixel(lm.x, lm.y, frame_w, frame_h)
                    pixel_pts[idx] = (px, py, vis)
                    lm_name = POSE_LANDMARK_NAMES[idx] if idx < len(POSE_LANDMARK_NAMES) else f"lm_{idx}"
                    coords_writer.writerow([
                        ts_str, frame_num, idx, lm_name,
                        f"{lm.x:.5f}", f"{lm.y:.5f}", f"{lm.z:.5f}",
                        px, py, f"{vis:.4f}",
                    ])

                # Draw skeleton connections
                for a_idx, b_idx in POSE_CONNECTIONS:
                    if a_idx in pixel_pts and b_idx in pixel_pts:
                        ax, ay, avis = pixel_pts[a_idx]
                        bx, by, bvis = pixel_pts[b_idx]
                        if avis >= args.vis_threshold and bvis >= args.vis_threshold:
                            cv2.line(annotated, (ax, ay), (bx, by), (0, 220, 180), 2, cv2.LINE_AA)

                # Draw joints
                for idx, (px, py, vis) in pixel_pts.items():
                    if vis >= args.vis_threshold:
                        cv2.circle(annotated, (px, py), 4, (0, 100, 255), -1)

                # Calculate and draw elbow & knee angles
                for joint_name, (a_idx, b_idx, c_idx) in JOINT_ANGLE_TRIPLETS.items():
                    ax, ay, avis = pixel_pts[a_idx]
                    bx, by, bvis = pixel_pts[b_idx]
                    cx, cy, cvis = pixel_pts[c_idx]
                    min_vis = min(avis, bvis, cvis)
                    if min_vis >= args.vis_threshold:
                        angle = calculate_angle_deg((ax, ay), (bx, by), (cx, cy))
                        if angle is not None:
                            angles_writer.writerow([
                                ts_str, frame_num, joint_name, f"{angle:.2f}",
                                bx, by, f"{min_vis:.4f}",
                            ])
                            cv2.putText(
                                annotated,
                                f"{joint_name}: {angle:.1f} deg",
                                (bx + 8, by - 6),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.45,
                                (255, 255, 0),
                                1,
                                cv2.LINE_AA,
                            )

                # Display selected real-time coordinates on side panel
                y_off = 55
                for idx in [0, 11, 12, 13, 14, 15, 16]:
                    px, py, vis = pixel_pts[idx]
                    if vis >= args.vis_threshold:
                        txt = f"{POSE_LANDMARK_NAMES[idx]}: ({px}, {py}) v={vis:.2f}"
                        cv2.putText(
                            annotated, txt, (10, y_off),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 255, 230), 1, cv2.LINE_AA
                        )
                        y_off += 16

            rec_text = " | REC" if recording else ""
            hud = f"MediaPipe Pose | FPS: {fps:.1f}{rec_text}"
            cv2.rectangle(annotated, (0, 0), (360, 34), (20, 20, 20), -1)
            cv2.putText(
                annotated, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (0, 255, 255) if not recording else (0, 80, 255), 2, cv2.LINE_AA
            )

            if recording and writer is not None:
                writer.write(annotated)

            if not args.no_display:
                cv2.imshow("Task 5 - Real-Time Pose Estimation", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    print("[Task 5] Quit requested by user.")
                    break
                elif key in (ord("s"), ord("S")):
                    screenshot_count += 1
                    shot_path = screenshots_dir / f"pose_shot_{screenshot_count:02d}.png"
                    cv2.imwrite(str(shot_path), annotated)
                    print(f"[Task 5] Saved screenshot: {shot_path}")
                elif key in (ord("r"), ord("R")):
                    recording = not recording
                    if recording:
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(video_path), fourcc, 15.0, (frame_w, frame_h))
                        print(f"[Task 5] Recording started -> {video_path}")
                    else:
                        if writer is not None:
                            writer.release()
                            writer = None
                        print("[Task 5] Recording stopped.")

            if args.duration > 0 and (now - start_time) >= args.duration:
                print(f"[Task 5] Reached target duration ({args.duration:.1f}s).")
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        coords_file.close()
        angles_file.close()
        perf_file.close()
        landmarker.close()
        if not args.no_display:
            cv2.destroyAllWindows()

    print(f"[Task 5] Processed {frame_num} frames. Saved CSVs under {out_dir}")


if __name__ == "__main__":
    main()
