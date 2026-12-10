"""
The webcam: gives clean, mirrored frames.

Some webcam drivers (including this laptop's) pad the real picture with
black borders. We find the real picture once at startup and crop every
frame to it. Without this, points on the black border would still look
"inside the frame" to the pose code.
"""

import cv2
import numpy as np

from config import CAMERA_INDEX

WARMUP_FRAMES = 15  # the first frames are often dark while the camera adjusts


def find_picture_area(frame):
    """Return (top, bottom, left, right) of the non-black part of the frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rows = np.where(gray.max(axis=1) > 20)[0]  # rows with any non-black pixel
    cols = np.where(gray.max(axis=0) > 20)[0]  # columns with any non-black pixel
    if len(rows) == 0 or len(cols) == 0:  # completely dark frame: don't crop
        return 0, frame.shape[0], 0, frame.shape[1]
    return rows[0], rows[-1] + 1, cols[0], cols[-1] + 1


class Camera:
    def __init__(self, index=CAMERA_INDEX):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise SystemExit(f"Could not open camera {index}. "
                             "Check camera permissions or set CAMERA_INDEX = 1 in config.py.")

        ok, frame = False, None
        for _ in range(WARMUP_FRAMES):
            ok, frame = self.cap.read()
        if not ok:
            raise SystemExit("Could not read from the camera (is another app using it?).")
        self.area = find_picture_area(frame)
        print("Camera picture area (top, bottom, left, right):", self.area)

    def read(self):
        """Next frame with the borders cut off and mirrored, or None if the camera stopped."""
        ok, frame = self.cap.read()
        if not ok:
            return None
        top, bottom, left, right = self.area
        return cv2.flip(frame[top:bottom, left:right], 1)  # mirror view feels natural

    def release(self):
        self.cap.release()
