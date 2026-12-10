"""
Phase 4 - Alert timing + session stats.

Every frame, main.py passes the posture verdict to update():
  - a list of problems  -> bad posture (e.g. ["Slouching"])
  - an empty list       -> good posture
  - None                -> couldn't check (calibrating, not in view, ...)

This class only keeps time and counts; it doesn't draw or play sounds.
update() returns True when an alert is due, and main.py then plays it.
"""

import time

ALERT_AFTER_SECONDS = 5    # bad posture this long in a row -> alert
ALERT_REPEAT_SECONDS = 10  # while still bad, alert again this often


class PostureSession:
    def __init__(self):
        self.start_time = time.time()
        self.last_update = self.start_time

        self.good_seconds = 0.0
        self.bad_seconds = 0.0
        self.problem_seconds = {}  # e.g. {"Slouching": 12.5, "Leaning in": 3.0}

        self.bad_since = None      # when the current bad-posture streak started
        self.last_alert = 0.0
        self.alert_count = 0

    def update(self, problems):
        """Record one frame's verdict. Returns True if an alert is due now."""
        now = time.time()
        dt = now - self.last_update  # seconds since the previous frame
        self.last_update = now

        if problems is None:
            return False  # couldn't check this frame -> don't count it

        if not problems:  # good posture
            self.good_seconds += dt
            self.bad_since = None  # streak broken
            return False

        # Bad posture
        self.bad_seconds += dt
        for p in problems:
            self.problem_seconds[p] = self.problem_seconds.get(p, 0.0) + dt
        if self.bad_since is None:
            self.bad_since = now

        bad_long_enough = now - self.bad_since >= ALERT_AFTER_SECONDS
        not_too_soon = now - self.last_alert >= ALERT_REPEAT_SECONDS
        if bad_long_enough and not_too_soon:
            self.last_alert = now
            self.alert_count += 1
            return True
        return False

    def elapsed_seconds(self):
        return time.time() - self.start_time

    def good_percent(self):
        """Percent of the checked time spent in good posture."""
        checked = self.good_seconds + self.bad_seconds
        return 100 * self.good_seconds / checked if checked > 0 else 0.0

    def summary(self):
        """Multi-line summary printed when the app closes."""
        lines = [
            "===== Session summary =====",
            f"Session length : {self.elapsed_seconds() / 60:.1f} min",
            f"Good posture   : {self.good_seconds / 60:.1f} min",
            f"Bad posture    : {self.bad_seconds / 60:.1f} min",
            f"Good posture % : {self.good_percent():.0f}% (of the time posture could be checked)",
            f"Alerts         : {self.alert_count}",
        ]
        for problem, seconds in sorted(self.problem_seconds.items(), key=lambda kv: -kv[1]):
            lines.append(f"  {problem:13s}: {seconds / 60:.1f} min")
        return "\n".join(lines)
