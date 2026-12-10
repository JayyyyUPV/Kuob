"""
Project settings in one place: which camera to use and where files live.

All paths are built from this project folder, so the app and the tools
work no matter which folder you start them from.
"""

import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

CAMERA_INDEX = 0  # 0 = built-in laptop webcam; try 1 if it opens the wrong camera

# MediaPipe pose model (downloaded automatically the first time, ~5 MB)
POSE_MODEL_PATH = os.path.join(PROJECT_DIR, "pose_landmarker_lite.task")
POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")

# Our own files
LOGO_PATH = os.path.join(PROJECT_DIR, "kuob_logo.png")
ALERT_SOUND_PATH = os.path.join(PROJECT_DIR, "BadSound.wav")    # bad-posture alert (WAV only)
RECORDINGS_DIR = os.path.join(PROJECT_DIR, "recordings")       # training clips (dataset.py)
FEATURES_PATH = os.path.join(RECORDINGS_DIR, "features.csv")   # made by extract_features.py
CONFUSION_MATRIX_PATH = os.path.join(PROJECT_DIR, "confusion_matrices.png")  # made by train.py
