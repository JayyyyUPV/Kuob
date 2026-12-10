"""
Deciding GOOD or BAD posture (Phase 3).

1. Smoothing: the raw features jitter a little every frame, so we average
   the last SMOOTHING_FRAMES frames before deciding anything.
2. Rules: compare the smoothed features to the user's straight baseline.
   Each rule is a simple threshold, so it's easy to explain and tune.

(train.py also tests a decision tree on the recordings. The rules did better
on a held-out session, so the app uses only the rules.)
"""

from collections import deque

from calibration import average_features

# ---------------------------------------------------------------------------
# Tunable thresholds (change these if detection is too strict / too loose)
# ---------------------------------------------------------------------------
SMOOTHING_FRAMES = 15  # ~1 second of video at ~15 FPS
SLOUCH_DROP = 0.15     # slouch if neck_ratio drops more than 15% below baseline
LEAN_IN_GROW = 0.15    # lean in if shoulders look 15% wider than baseline
NOSE_DROP = 0.08       # slouch if the nose sits 8% of the frame height lower than baseline
SHOULDER_DROP = 0.05   # slouch if the shoulders sit 5% of the frame height lower than baseline


class Smoother:
    """Moving average of the last few frames' features."""

    def __init__(self, size=SMOOTHING_FRAMES):
        self.history = deque(maxlen=size)  # old frames drop off automatically

    def update(self, features):
        """Add this frame's features; return the smoothed features (or None)."""
        if features is None:
            return None  # not visible this frame -> no decision
        self.history.append(features)
        return average_features(list(self.history))


# ---------------------------------------------------------------------------
# Rules (Phase 3)
# ---------------------------------------------------------------------------
def feature_flags(features, nose_y, baseline):
    """Check each feature on its own (also shown on the feature cards).

    features: smoothed features, or None if the shoulders aren't in view
    nose_y:   smoothed nose height (0 = top, 1 = bottom), or None if not in view
    Returns {feature: True (problem) / False (ok) / None (can't see it)}.
    """
    flags = {"neck_ratio": None, "shoulder_width": None, "shoulder_y": None}

    # Head drop: the whole head is lower in the picture than when calibrated.
    # Only needs the nose, so it still works when slouching pushes the
    # shoulders off the bottom of the screen.
    flags["nose_y"] = None if nose_y is None else nose_y > baseline["nose_y"] + NOSE_DROP

    # The other rules need the shoulders
    if features is not None:
        # Slouch: head sinks toward the shoulders -> neck_ratio gets smaller
        flags["neck_ratio"] = features["neck_ratio"] < baseline["neck_ratio"] * (1 - SLOUCH_DROP)
        # Sinking down: the shoulders are lower in the picture than when calibrated
        flags["shoulder_y"] = features["shoulder_y"] > baseline["shoulder_y"] + SHOULDER_DROP
        # Lean in: closer to the camera -> shoulders look wider
        flags["shoulder_width"] = (features["shoulder_width"] >
                                   baseline["shoulder_width"] * (1 + LEAN_IN_GROW))
        # (No shoulder-tilt rule: in the recordings it changed only 2 of 13,862
        # verdicts - no clip had tilted shoulders - so it was removed.)
    return flags


def check_posture(features, nose_y, baseline):
    """The rules' verdict: a list of problems (empty list = good posture)."""
    flags = feature_flags(features, nose_y, baseline)
    problems = []
    if flags["nose_y"] or flags["neck_ratio"] or flags["shoulder_y"]:
        problems.append("Slouching")
    if flags["shoulder_width"]:
        problems.append("Leaning in")
    return problems


def get_verdict(smoothed, nose_y, straight):
    """Final verdict: a list of problems (bad), [] (good), or None (couldn't check)."""
    if smoothed or nose_y is not None:
        # If only the nose is in view, only the nose rule can run
        problems = check_posture(smoothed, nose_y, straight)
        if problems:
            return problems
        if smoothed:
            return []  # only say GOOD when the shoulders could be checked too
    return None
