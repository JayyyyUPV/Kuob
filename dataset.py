"""
Phase 5 (part 1) - Record training sessions as videos.

A session = one calibration + the clips recorded after it:

    recordings/
      session_001/
        calibration.csv     <- calibration as NUMBERS only (no video)
        clip_01_good.mp4    <- G pressed ... N pressed
        clip_02_bad.mp4     <- B pressed ... N pressed
      session_002/
        ...

Curating = managing files in File Explorer:
  - watch a clip; delete it if it's wrong
  - relabel a clip by renaming it (clip_03_good.mp4 -> clip_03_bad.mp4)
  - delete a whole session folder
Then run extract_features.py to turn the videos into numbers for train.py.

A normal user who only calibrates (never presses G/B) creates NO files:
the session folder is only made when the first clip is recorded.
Pressing C (recalibrate) starts a new session.
"""

import csv
import glob
import os
import re

import cv2

from config import PROJECT_DIR, RECORDINGS_DIR


def next_number(pattern, regex):
    """1 + the highest number among existing files/folders matching pattern."""
    numbers = [int(re.search(regex, os.path.basename(p)).group(1)) for p in glob.glob(pattern)]
    return max(numbers, default=0) + 1


class SessionRecorder:
    def __init__(self, feature_names):
        self.feature_names = feature_names
        self.calibration_raw = None  # set by new_session(), saved with the first clip
        self.session_dir = None      # created when the first clip is recorded
        self.writer = None           # open video file while recording
        self.label = None            # "good", "bad", or None (not recording)
        self.clip_name = ""
        self.frames_in_clip = 0

    def new_session(self, calibration_raw):
        """Call after each successful calibration (calibrator.raw)."""
        self.stop()
        self.calibration_raw = calibration_raw
        self.session_dir = None  # next clip goes into a NEW session folder

    def start(self, label, fps, frame_size):
        """Start recording a clip. frame_size = (width, height) of the frames."""
        if self.calibration_raw is None:
            return  # not calibrated yet
        self.stop()  # close any clip that's still open

        if self.session_dir is None:
            self._create_session_folder()

        number = next_number(os.path.join(self.session_dir, "clip_*.mp4"), r"clip_(\d+)")
        self.clip_name = f"clip_{number:02d}_{label}.mp4"
        path = os.path.join(self.session_dir, self.clip_name)
        self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size)
        self.label = label
        self.frames_in_clip = 0

    def record(self, frame):
        """Add one camera frame (without any on-screen text) to the clip."""
        if self.writer is not None:
            self.writer.write(frame)
            self.frames_in_clip += 1

    def stop(self):
        if self.writer is not None:
            self.writer.release()  # finishes the .mp4 file
            path = os.path.join(self.session_dir, self.clip_name)
            print(f"Saved {os.path.relpath(path, PROJECT_DIR)} ({self.frames_in_clip} frames)")
        self.writer = None
        self.label = None

    def _create_session_folder(self):
        os.makedirs(RECORDINGS_DIR, exist_ok=True)
        number = next_number(os.path.join(RECORDINGS_DIR, "session_*"), r"session_(\d+)")
        self.session_dir = os.path.join(RECORDINGS_DIR, f"session_{number:03d}")
        os.makedirs(self.session_dir)

        # Save this session's calibration as numbers (no video)
        with open(os.path.join(self.session_dir, "calibration.csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["phase", "t"] + self.feature_names)
            for phase, frames in self.calibration_raw.items():  # just "straight" now
                for t, features in frames:
                    writer.writerow([phase, round(t, 3)] +
                                    [features[name] for name in self.feature_names])
