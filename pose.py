"""
Frame -> body landmarks -> posture features.

MediaPipe's PoseLandmarker (Tasks API; the old mp.solutions API was removed)
finds body landmarks in a frame. From the nose and shoulders we compute
5 numbers ("features") that describe posture.

Both the live app (main.py) and extract_features.py use PoseDetector, so
training data and live data are computed by exactly the same code.
"""

import math
import os
import urllib.request
from dataclasses import dataclass

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from config import POSE_MODEL_PATH, POSE_MODEL_URL

MIN_VISIBILITY = 0.5  # ignore points the model isn't confident about
# MediaPipe still "guesses" points that are off-screen and often reports them
# as visible, so key points must also be this far inside the frame.
EDGE_MARGIN = 0.03    # 3% of the frame size

# Upper-body landmark indices (the only ones a laptop webcam usually sees)
NOSE = 0
LEFT_EYE, RIGHT_EYE = 2, 5
LEFT_EAR, RIGHT_EAR = 7, 8
MOUTH_L, MOUTH_R = 9, 10
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
SHOULDERS = (LEFT_SHOULDER, RIGHT_SHOULDER)

UPPER_BODY = [NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR,
              MOUTH_L, MOUTH_R, LEFT_SHOULDER, RIGHT_SHOULDER]
CONNECTIONS = [  # lines drawn between landmarks in developer mode
    (LEFT_EAR, LEFT_EYE), (LEFT_EYE, NOSE), (NOSE, RIGHT_EYE), (RIGHT_EYE, RIGHT_EAR),
    (MOUTH_L, MOUTH_R),
    (LEFT_SHOULDER, RIGHT_SHOULDER),
]

# The posture features, in a fixed order (used for CSV columns and the model)
FEATURE_NAMES = ["neck_ratio", "shoulder_width", "shoulder_tilt", "nose_y", "shoulder_y"]


@dataclass
class Pose:
    """What PoseDetector found in one frame."""
    landmarks: list | None    # all landmarks (for drawing); None if no person
    features: dict | None     # the features; None unless nose + shoulders are in view
    nose_y: float | None      # nose height alone (works even without the shoulders)
    view_problem: str | None  # e.g. "Can't see both shoulders ..."; None if all is visible


class PoseDetector:
    """MediaPipe PoseLandmarker in VIDEO mode (it tracks the body between frames)."""

    def __init__(self):
        ensure_pose_model()
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        self.last_timestamp = -1

    def detect(self, frame, timestamp_ms):
        """Find the pose in one BGR frame and compute its features."""
        # VIDEO mode needs strictly increasing timestamps (in milliseconds)
        timestamp = max(int(timestamp_ms), self.last_timestamp + 1)
        self.last_timestamp = timestamp

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # MediaPipe wants RGB; OpenCV gives BGR
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(image, timestamp)
        if not result.pose_landmarks:
            return Pose(None, None, None, "No person detected")

        landmarks = result.pose_landmarks[0]
        h, w = frame.shape[:2]
        nose_y = landmarks[NOSE].y if is_clearly_seen(landmarks[NOSE]) else None
        problem = check_view(landmarks)
        # Only compute features from points we can really see (never from guessed ones)
        features = compute_features(landmarks, w, h) if problem is None else None
        return Pose(landmarks, features, nose_y, problem)

    def close(self):
        self.landmarker.close()


def ensure_pose_model():
    """Download the MediaPipe pose model the first time (~5 MB)."""
    if not os.path.exists(POSE_MODEL_PATH):
        print(f"Downloading pose model to {POSE_MODEL_PATH} ...")
        urllib.request.urlretrieve(POSE_MODEL_URL, POSE_MODEL_PATH)
        print("Done.")


def to_pixels(landmark, width, height):
    """Landmarks are normalized 0..1; convert to pixel coordinates."""
    return int(landmark.x * width), int(landmark.y * height)


def is_clearly_seen(landmark):
    """True if the model is confident AND the point is well inside the frame."""
    inside = (EDGE_MARGIN < landmark.x < 1 - EDGE_MARGIN and
              EDGE_MARGIN < landmark.y < 1 - EDGE_MARGIN)
    return inside and landmark.visibility > MIN_VISIBILITY


def check_view(landmarks):
    """Return a message telling the user what we can't see, or None if all good."""
    if not is_clearly_seen(landmarks[NOSE]):
        return "Can't see your face - move into the frame"
    if not all(is_clearly_seen(landmarks[i]) for i in SHOULDERS):
        return "Can't see both shoulders - sit back or tilt the screen back"
    return None


def compute_features(landmarks, width, height):
    """Turn the landmarks into the posture features (see FEATURE_NAMES).

    Only call this when check_view() returned None (nose + shoulders in view).
    """
    nose = landmarks[NOSE]
    _, ny = to_pixels(nose, width, height)  # only the nose's height matters
    lx, ly = to_pixels(landmarks[LEFT_SHOULDER], width, height)
    rx, ry = to_pixels(landmarks[RIGHT_SHOULDER], width, height)

    shoulder_width = math.hypot(lx - rx, ly - ry)
    if shoulder_width < 1:
        return None
    shoulder_mid_y = (ly + ry) / 2

    return {
        # SLOUCH: how far the nose is above the shoulder line, divided by
        # shoulder width so it doesn't change when you move closer/farther.
        # Gets SMALLER when you slouch (head sinks toward the shoulders).
        "neck_ratio": (shoulder_mid_y - ny) / shoulder_width,

        # LEAN IN: shoulder width as a fraction of the frame width.
        # Gets BIGGER when you lean toward the screen.
        "shoulder_width": shoulder_width / width,

        # SHOULDER TILT: angle of the shoulder line in degrees (0 = level).
        "shoulder_tilt": math.degrees(math.atan2(ly - ry, abs(lx - rx))),

        # HEAD HEIGHT: nose height in the picture (0 = top, 1 = bottom).
        # Gets BIGGER when you slouch down in your chair.
        "nose_y": nose.y,

        # SHOULDER HEIGHT: shoulder line height in the picture (0 = top, 1 = bottom).
        # Gets BIGGER when you sink down. Steadier than nose_y: looking
        # around moves your nose, but not your shoulders.
        "shoulder_y": shoulder_mid_y / height,
    }
