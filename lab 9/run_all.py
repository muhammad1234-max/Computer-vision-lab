"""
Main orchestration runner for Computer Vision Lab 09.

Usage:
    python run_all.py --all
    python run_all.py --offline
    python run_all.py --task 1
    python run_all.py --task 2
    python run_all.py --task 3
    python run_all.py --task 4
    python run_all.py --task 5
"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PYTHON_EXE = sys.executable


def ensure_directories() -> None:
    dirs = [
        BASE_DIR / "models",
        BASE_DIR / "data" / "images",
        BASE_DIR / "data" / "annotations",
        BASE_DIR / "data" / "videos",
        BASE_DIR / "outputs" / "task1_yolo" / "screenshots",
        BASE_DIR / "outputs" / "task2_detection" / "yolov3",
        BASE_DIR / "outputs" / "task2_detection" / "ssd",
        BASE_DIR / "outputs" / "task2_detection" / "retinanet",
        BASE_DIR / "outputs" / "task2_detection" / "comparison_images",
        BASE_DIR / "outputs" / "task3_benchmark",
        BASE_DIR / "outputs" / "task4_comparison",
        BASE_DIR / "outputs" / "task5_pose" / "screenshots",
        BASE_DIR / "outputs" / "execution_logs",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def assets_ready() -> bool:
    required = [
        BASE_DIR / "models" / "yolov8n.pt",
        BASE_DIR / "models" / "yolov3.cfg",
        BASE_DIR / "models" / "yolov3.weights",
        BASE_DIR / "models" / "pose_landmarker_lite.task",
        BASE_DIR / "data" / "annotations" / "instances_val2017_subset.json",
    ]
    if not all(p.exists() and p.stat().st_size > 0 for p in required):
        return False
    images = list((BASE_DIR / "data" / "images").glob("*.jpg"))
    return len(images) >= 20


def run_subprocess(script_name: str, extra_args: list[str] | None = None) -> bool:
    cmd = [PYTHON_EXE, str(BASE_DIR / script_name)] + (extra_args or [])
    print(f"\n=== Running: {' '.join(cmd)} ===")
    proc = subprocess.run(cmd, cwd=str(BASE_DIR))
    if proc.returncode != 0:
        print(f"[FAIL] {script_name} exited with code {proc.returncode}")
        return False
    print(f"[PASS] {script_name} completed.")
    return True


def generate_task4_summary() -> bool:
    """Generate outputs/task4_comparison/comparison_summary.csv from Task 3 benchmark results."""
    bench_csv = BASE_DIR / "outputs" / "task3_benchmark" / "benchmark_results.csv"
    out_csv = BASE_DIR / "outputs" / "task4_comparison" / "comparison_summary.csv"
    if not bench_csv.exists():
        print(f"[FAIL] Missing {bench_csv}. Run Task 3 first.")
        return False

    with open(bench_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("[FAIL] benchmark_results.csv is empty.")
        return False

    best_rt = max(rows, key=lambda r: float(r["End-to-End FPS"]))
    best_small = max(rows, key=lambda r: float(r["AP Small"]))
    # Resource-limited: highest End-to-End FPS on CPU + smallest model size trade-off
    best_cpu_fps = max(rows, key=lambda r: float(r["End-to-End FPS"]))
    smallest_model = min(rows, key=lambda r: float(r["Model Size (MiB)"]))

    summary = [
        {
            "Use Case": "Real-time detection (CPU)",
            "Best Model": best_rt["Model"],
            "Measured Evidence": (
                f"End-to-End FPS={best_rt['End-to-End FPS']}, "
                f"Inference FPS={best_rt['Inference FPS']}, "
                f"Mean Inference={best_rt['Mean Inference Time (ms)']} ms"
            ),
            "Reason": "Achieved the highest throughput and lowest per-frame latency on CPU.",
        },
        {
            "Use Case": "Small-object recognition",
            "Best Model": best_small["Model"],
            "Measured Evidence": (
                f"AP Small={best_small['AP Small']}, "
                f"AP50={best_small['AP50']}, mAP50-95={best_small['mAP50-95']}"
            ),
            "Reason": "Achieved the highest COCO AP on small objects (<32x32 px) on the common subset.",
        },
        {
            "Use Case": "Resource-limited systems (CPU-only)",
            "Best Model": (
                best_cpu_fps["Model"]
                if best_cpu_fps["Model"] == smallest_model["Model"]
                else f"{best_cpu_fps['Model']} (speed) / {smallest_model['Model']} (storage)"
            ),
            "Measured Evidence": (
                f"Fastest CPU: {best_cpu_fps['Model']} ({best_cpu_fps['End-to-End FPS']} FPS, "
                f"{best_cpu_fps['Model Size (MiB)']} MiB); "
                f"Smallest weights: {smallest_model['Model']} ({smallest_model['Model Size (MiB)']} MiB, "
                f"{smallest_model['End-to-End FPS']} FPS)"
            ),
            "Reason": "Balances CPU execution speed and disk/memory footprint.",
        },
    ]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    print(f"[PASS] Generated Task 4 comparison summary at {out_csv}")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CV Lab 09 Master Runner")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="Run all tasks (1 through 5)")
    group.add_argument("--offline", action="store_true", help="Run non-webcam tasks (2, 3, 4, tests)")
    group.add_argument("--task", type=int, choices=[1, 2, 3, 4, 5], help="Run a specific task (1-5)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_directories()

    if not assets_ready():
        if not run_subprocess("download_assets.py"):
            sys.exit(1)
    else:
        print("[SKIP] Model weights and dataset subset already present.")

    results: dict[str, bool] = {}

    if args.task == 1:
        results["Task 1"] = run_subprocess("task1_yolo_webcam.py")
    elif args.task == 2:
        results["Task 2"] = run_subprocess("task2_object_detection.py")
    elif args.task == 3:
        results["Task 3"] = run_subprocess("task3_model_benchmark.py")
    elif args.task == 4:
        results["Task 4"] = generate_task4_summary()
    elif args.task == 5:
        results["Task 5"] = run_subprocess("task5_pose_estimation.py")
    elif args.offline:
        results["Task 2"] = run_subprocess("task2_object_detection.py")
        results["Task 3"] = run_subprocess("task3_model_benchmark.py")
        results["Task 4"] = generate_task4_summary()
        proc = subprocess.run([PYTHON_EXE, "-m", "pytest", "tests/test_lab09.py", "-v"], cwd=str(BASE_DIR))
        results["Tests"] = proc.returncode == 0
    elif args.all:
        # Preserve genuine webcam evidence if already collected unless run explicitly with --task
        t1_vid = BASE_DIR / "outputs" / "task1_yolo" / "webcam_detection.mp4"
        if t1_vid.exists() and t1_vid.stat().st_size > 0:
            print("[SKIP] Task 1 webcam output already exists (use --task 1 to re-run).")
            results["Task 1"] = True
        else:
            results["Task 1"] = run_subprocess("task1_yolo_webcam.py")

        results["Task 2"] = run_subprocess("task2_object_detection.py")
        results["Task 3"] = run_subprocess("task3_model_benchmark.py")
        results["Task 4"] = generate_task4_summary()

        t5_vid = BASE_DIR / "outputs" / "task5_pose" / "pose_estimation.mp4"
        if t5_vid.exists() and t5_vid.stat().st_size > 0:
            print("[SKIP] Task 5 webcam output already exists (use --task 5 to re-run).")
            results["Task 5"] = True
        else:
            results["Task 5"] = run_subprocess("task5_pose_estimation.py")

        proc = subprocess.run([PYTHON_EXE, "-m", "pytest", "tests/test_lab09.py", "-v"], cwd=str(BASE_DIR))
        results["Tests"] = proc.returncode == 0

    print("\n=== Execution Summary ===")
    failed = False
    for name, ok in results.items():
        status = "PASS" if ok else "FAIL"
        print(f"  {name}: {status}")
        if not ok:
            failed = True
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
