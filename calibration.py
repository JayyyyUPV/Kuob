"""
Calibration (Phase 2).

Before posture is checked (and whenever C is pressed), the user sits straight
for 10 s, then clicks Complete -> the straight baseline. The first 2 s are
thrown away (the user is still moving into position); the rest of the frames
are averaged. The rules in detection.py compare every frame to this baseline.

Why calibrate at all? The camera sees your straight posture in a different
place every time (lid angle, chair height, distance). Without calibration,
accuracy on our recordings fell from 98.8% to 76.7%.

Older recordings (sessions 1-6) also have a 10 s "Slouch Heavily" step.
The live app no longer uses it; only train.py reads it, to compare the rules
with a decision tree. is_separated() and normalize() below exist for that.
"""

import time

STEP_SECONDS = 10    # length of the calibration step
DISCARD_SECONDS = 2  # ignore the first 2 s (user still moving)

# --- Only for the tree comparison in train.py (older sessions with a slouch step) ---
# Smallest straight-vs-slouch difference we trust, per feature (in the
# feature's own units). Smaller differences are just noise, and dividing
# by a tiny number would blow the normalized value up.
MIN_SPREAD = {
    "neck_ratio": 0.03,
    "shoulder_width": 0.02,
    "shoulder_tilt": 3.0,  # degrees
    "nose_y": 0.03,
    "shoulder_y": 0.03,
}
# The slouch step must clearly change at least one of these IN THIS DIRECTION,
# or we redo it: -1 = gets smaller when you slouch, +1 = gets bigger
SLOUCH_FEATURES = {"neck_ratio": -1, "nose_y": +1}


def average_features(samples):
    """Average a list of feature dicts into one dict (same keys)."""
    return {key: sum(s[key] for s in samples) / len(samples) for key in samples[0]}


def baseline_from(timed_samples):
    """timed_samples: list of (seconds_into_step, features).

    Drops the first DISCARD_SECONDS and averages the rest (None if nothing left).
    """
    kept = [features for t, features in timed_samples if t >= DISCARD_SECONDS]
    return average_features(kept) if kept else None


def is_separated(straight, slouch):
    """True if the slouch clearly moved a slouch feature the SLOUCH way
    (neck_ratio smaller, or nose lower in the picture).

    Checking the direction catches a wrong calibration, e.g. slouching while
    looking left and right, which made neck_ratio go UP instead of down.
    """
    return any((slouch[name] - straight[name]) * direction >= MIN_SPREAD[name]
               for name, direction in SLOUCH_FEATURES.items())


def normalize(features, straight, slouch):
    """Scale each feature so 0 = your straight posture and 1 = your slouch.

    Only the slouch features (neck_ratio, nose_y) are scaled by your own
    slouch. Shoulder width and tilt are not what the slouch step measures:
    one person's slouch widens their shoulders, another's narrows them, so
    dividing by it would flip the sign between sessions. Shoulder height
    does drop in a slouch, but often more in real slouches than in the
    calibration one. So these three are always measured in fixed units
    (MIN_SPREAD) away from your straight posture.
    """
    result = {}
    for name, value in features.items():
        spread = slouch[name] - straight[name]
        if name not in SLOUCH_FEATURES or abs(spread) < MIN_SPREAD[name]:
            # Fixed units instead. Always positive, so the sign means the
            # same thing for every user (e.g. + = shoulders look wider).
            spread = MIN_SPREAD[name]
        result[name] = (value - straight[name]) / spread
    return result


class Calibrator:
    """Runs the calibration, one frame at a time.

    Counts down STEP_SECONDS while you sit straight, then waits until the
    user presses the Complete button (finish()).
    """

    def __init__(self):
        self.active = False
        self.step_start = 0.0
        self.waiting = False  # True when the countdown is done and waits for the button
        self.message = ""     # shown when the step has to be redone
        self.straight = None  # the result, filled in when calibration finishes
        # Every frame as (seconds_into_step, features), keyed by phase.
        # Kept so the data recorder can save the calibration with the session.
        self.raw = {"straight": []}

    def start(self):
        self.straight = None
        self.message = ""
        self._begin()

    def _begin(self):
        """Start (or restart) the countdown."""
        self.active = True
        self.step_start = time.time()
        self.waiting = False
        self.raw["straight"] = []

    def seconds_left(self):
        return max(0.0, STEP_SECONDS - (time.time() - self.step_start))

    def update(self, features):
        """Call once per frame while calibrating: collects the frames."""
        if self.waiting:
            return  # done, waiting for the button - stop collecting
        t = time.time() - self.step_start
        if features is not None:
            self.raw["straight"].append((t, features))
        if t < STEP_SECONDS:
            return  # still counting down

        self.straight = baseline_from(self.raw["straight"])
        if self.straight is None:
            self.message = "Couldn't see your nose + shoulders - adjust and try again"
            self._begin()  # redo the step
            return

        self.message = ""
        self.waiting = True  # good result - wait for Complete

    def finish(self):
        """The Complete button. Returns True when calibration is finished."""
        if not self.waiting:
            return False  # countdown not done yet
        self.active = False
        self.waiting = False
        return True
