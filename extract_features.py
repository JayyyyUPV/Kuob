r"""
Phase 5 (part 2) - Turn the recorded videos into numbers for train.py.

Run:  .venv\Scripts\python.exe extract_features.py
      (after recording / curating the clips in recordings\)

For every session folder:
  - copies the calibration numbers from calibration.csv
  - runs the SAME PoseDetector as the live app on every frame of every clip
    video; the label comes from the file name (..._good.mp4 / ..._bad.mp4)
Everything goes into recordings\features.csv.

Re-run this whenever you delete, rename or add clips, or change the
feature code in pose.py - no need to record again.
"""

import csv
import glob
import os
import re
import sys

import cv2

from config import FEATURES_PATH, RECORDINGS_DIR
from pose import FEATURE_NAMES, PoseDetector


def clip_features(video_path):
    """Yield (t, features) for every frame where the nose + shoulders are in view."""
    detector = PoseDetector()  # a fresh one per video (its timestamps restart at 0)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        pose = detector.detect(frame, index * 1000 / fps)
        if pose.features is not None:
            yield index / fps, pose.features
        index += 1
    cap.release()
    detector.close()


def main():
    session_dirs = sorted(glob.glob(os.path.join(RECORDINGS_DIR, "session_*")))
    if not session_dirs:
        sys.exit(f"No sessions in {RECORDINGS_DIR} - record clips in main.py first (G / B / N).")

    with open(FEATURES_PATH, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["session", "phase", "clip", "t"] + FEATURE_NAMES)

        for session_dir in session_dirs:
            name = os.path.basename(session_dir)
            session = int(re.search(r"session_(\d+)", name).group(1))
            calibration_path = os.path.join(session_dir, "calibration.csv")
            if not os.path.exists(calibration_path):
                print(f"{name}: no calibration.csv - skipped")
                continue

            # Calibration numbers, copied as they are
            with open(calibration_path, newline="") as f:
                for row in csv.DictReader(f):
                    writer.writerow([session, row["phase"], 0, row["t"]] +
                                    [row[feature] for feature in FEATURE_NAMES])

            # Clip videos -> features
            for video in sorted(glob.glob(os.path.join(session_dir, "clip_*.mp4"))):
                match = re.search(r"clip_(\d+)_(good|bad)\.mp4$", os.path.basename(video))
                if not match:
                    print(f"  {os.path.basename(video)}: name must end in _good.mp4 "
                          "or _bad.mp4 - skipped")
                    continue
                clip, label = int(match.group(1)), match.group(2)
                n = 0
                for t, features in clip_features(video):
                    writer.writerow([session, label, clip, round(t, 3)] +
                                    [features[feature] for feature in FEATURE_NAMES])
                    n += 1
                print(f"  session {session} clip {clip:2d} {label:4s}: {n} usable frames")

    print(f"Saved {FEATURES_PATH} - now run train.py")


if __name__ == "__main__":
    main()
