r"""
Benchmark - how fast is each step of the pipeline, and how big is the model?

Run:  .venv\Scripts\python.exe benchmark.py

Uses the recorded clips instead of the webcam, so every run gets the same
frames. Time per frame (milliseconds) for each step:
  1. read + decode a video frame       (stands in for the webcam)
  2. MediaPipe pose + our features      (pose.py)
  3. smoothing + rules                  (detection.py)
"""

import glob
import os
import platform
import statistics
import time

import cv2

from check_data import read_calibration
from config import POSE_MODEL_PATH, PROJECT_DIR, RECORDINGS_DIR
from detection import Smoother, get_verdict
from pose import PoseDetector

FRAMES_PER_CLIP = 100  # enough for stable averages, keeps the run short


def ms_since(start):
    return (time.perf_counter() - start) * 1000


def main():
    times = {"decode": [], "pose": [], "rules": []}

    for session_dir in sorted(glob.glob(os.path.join(RECORDINGS_DIR, "session_*"))):
        straight, _ = read_calibration(os.path.join(session_dir, "calibration.csv"))
        if straight is None:
            continue  # no straight calibration -> the rules can't run
        for video in sorted(glob.glob(os.path.join(session_dir, "clip_*.mp4"))):
            detector = PoseDetector()  # loading the model is NOT timed (happens once)
            cap = cv2.VideoCapture(video)
            fps = cap.get(cv2.CAP_PROP_FPS) or 20
            smoother = Smoother()
            for index in range(FRAMES_PER_CLIP):
                start = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    break
                times["decode"].append(ms_since(start))

                start = time.perf_counter()
                pose = detector.detect(frame, index * 1000 / fps)
                times["pose"].append(ms_since(start))
                if pose.features is None:
                    continue  # nothing to decide on this frame

                start = time.perf_counter()
                smoothed = smoother.update(pose.features)
                get_verdict(smoothed, pose.nose_y, straight)
                times["rules"].append(ms_since(start))
            cap.release()
            detector.close()

    print(f"\nCPU: {platform.processor()}   Python {platform.python_version()}")
    print(f"Frames timed: {len(times['decode'])}\n")
    print(f"  {'step':28s} {'mean ms':>8s} {'median ms':>10s}")
    names = {"decode": "1. read + decode frame", "pose": "2. MediaPipe pose + features",
             "rules": "3. smoothing + rules"}
    for key, name in names.items():
        print(f"  {name:28s} {statistics.mean(times[key]):8.3f} "
              f"{statistics.median(times[key]):10.3f}")

    # Fastest possible frame rate if the camera were infinitely fast.
    # The mean includes slow first frames after each model load; the median doesn't.
    for kind, avg in [("mean", statistics.mean), ("median", statistics.median)]:
        per_frame = avg(times["pose"]) + avg(times["rules"])
        print(f"Pose + rules per frame ({kind}): {per_frame:.1f} ms -> "
              f"at most {1000 / per_frame:.0f} FPS")

    print("\nSizes:")
    print(f"  MediaPipe pose model (pose_landmarker_lite.task): "
          f"{os.path.getsize(POSE_MODEL_PATH) / 1e6:.2f} MB")
    lines = sum(len(open(p, encoding="utf-8").readlines())
                for p in glob.glob(os.path.join(PROJECT_DIR, "*.py")))
    print(f"  Our Python code (all .py files):                  {lines} lines")


if __name__ == "__main__":
    main()
