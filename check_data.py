r"""
Phase 5 helper - check the recordings before extracting / training.

Run:  .venv\Scripts\python.exe check_data.py

For every session folder in recordings\ it shows:
  - the calibration: straight values (older sessions also have a slouch step,
    used only for the tree comparison in train.py)
  - every clip video: its label (from the file name), length and frame count
And at the end, whether features.csv is up to date and there's enough data.

To fix things, use File Explorer: delete a clip, rename _good <-> _bad,
or delete a whole session folder. Then run extract_features.py again.
"""

import csv
import glob
import os
import re
import sys

import cv2

from calibration import baseline_from, is_separated
from config import FEATURES_PATH, RECORDINGS_DIR
from pose import FEATURE_NAMES as FEATURES


def read_calibration(path):
    """(straight, slouch) from a session's calibration.csv (either can be None)."""
    timed = {"straight": [], "slouch": []}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            timed[row["phase"]].append((float(row["t"]), {n: float(row[n]) for n in FEATURES}))
    return baseline_from(timed["straight"]), baseline_from(timed["slouch"])


def main():
    session_dirs = sorted(glob.glob(os.path.join(RECORDINGS_DIR, "session_*")))
    if not session_dirs:
        sys.exit(f"No sessions in {RECORDINGS_DIR} yet - record clips in main.py (G / B / N).")

    usable_sessions = 0
    clip_counts = {"good": 0, "bad": 0}
    newest_change = 0.0

    for session_dir in session_dirs:
        print(f"\n===== {os.path.basename(session_dir)} =====")
        newest_change = max(newest_change, os.path.getmtime(session_dir))

        # --- Calibration ---
        calibration_path = os.path.join(session_dir, "calibration.csv")
        usable = False
        if not os.path.exists(calibration_path):
            print("Calibration: MISSING - this session will be skipped")
        else:
            straight, slouch = read_calibration(calibration_path)
            if straight is None:
                print("Calibration: NO STRAIGHT STEP - this session will be skipped")
            else:
                usable = True
                if slouch is None:
                    print("Calibration: OK (straight only)")
                elif is_separated(straight, slouch):
                    print("Calibration: OK (+ slouch step, used for the tree comparison)")
                else:
                    print("Calibration: OK (slouch step NOT SEPARATED - left out of the tree comparison)")
                header = f"  {'feature':15s} {'straight':>9s}"
                if slouch:
                    header += f" {'slouch':>9s} {'change':>9s}"
                print(header)
                for n in FEATURES:
                    line = f"  {n:15s} {straight[n]:9.3f}"
                    if slouch:
                        line += f" {slouch[n]:9.3f} {slouch[n] - straight[n]:+9.3f}"
                    print(line)

        # --- Clip videos ---
        videos = sorted(glob.glob(os.path.join(session_dir, "clip_*.mp4")))
        print(f"Clips: {len(videos)}")
        for video in videos:
            name = os.path.basename(video)
            newest_change = max(newest_change, os.path.getmtime(video))
            match = re.search(r"_(good|bad)\.mp4$", name)
            cap = cv2.VideoCapture(video)
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 20
            cap.release()
            seconds = frames / fps
            note = ""
            if not match:
                note = "   <- name must end in _good.mp4 or _bad.mp4 (will be skipped)"
            elif seconds < 5:
                note = "   <- short, consider deleting"
            print(f"  {name:22s} {seconds:5.1f} s  {frames:5d} frames{note}")
            if usable and match:
                clip_counts[match.group(1)] += 1
        if usable:
            usable_sessions += 1

    # --- Overall ---
    print("\n===== Overall =====")
    print(f"Usable sessions: {usable_sessions}   clips: "
          f"{clip_counts['good']} good, {clip_counts['bad']} bad")
    if not os.path.exists(FEATURES_PATH) or os.path.getmtime(FEATURES_PATH) < newest_change:
        print("features.csv is missing or older than the recordings - run extract_features.py")
    if usable_sessions < 2:
        print("Not ready: need at least 2 usable sessions (5+ recommended).")
    elif clip_counts["good"] == 0 or clip_counts["bad"] == 0:
        print("Not ready: need both good (G) and bad (B) clips.")
    else:
        print("Ready - run extract_features.py, then train.py")


if __name__ == "__main__":
    main()
