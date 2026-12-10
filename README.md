# Kuob: CV-Based Posture Detection

A Python desktop app that uses a laptop webcam to warn you when you slouch.
It uses MediaPipe pose landmarks (nose and shoulders) and simple rules that
compare your live posture against a short calibration of you sitting straight.

CMSC 174 class project.

## Setup (Windows, Python 3.14)

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

```
.venv\Scripts\python.exe main.py
```

1. Press **SPACE** to start.
2. Sit up straight and face the screen for 10 seconds while it calibrates.
3. The label shows **GOOD POSTURE** or **BAD POSTURE**. After 5 seconds of
   bad posture it plays an alert sound.

Keys: **SPACE** start · **C** recalibrate · **G / B** record a good/bad clip ·
**N** stop recording · **Q** quit (prints a session summary).

## How it works

From each frame it computes `nose_y`, `shoulder_y`, `neck_ratio` and
`shoulder_width`, smooths them over 15 frames, then compares them with your
straight baseline:

- **Slouching:** shoulders drop by more than 0.05, the nose drops by more than 0.08,
  or `neck_ratio` falls by more than 15%
- **Leaning in:** shoulder width grows by more than 15%

## Files

| File | Purpose |
|---|---|
| `main.py` | Camera loop, screens, verdict |
| `ui.py` | Drawing the interface |
| `camera.py`, `pose.py` | Webcam input and MediaPipe landmarks/features |
| `calibration.py` | Straight-posture baseline |
| `detection.py` | Smoothing and posture rules |
| `session.py` | Alerts and session stats |
| `config.py` | Settings and file paths |
| `dataset.py`, `check_data.py`, `extract_features.py` | Recording and preparing training data |
| `train.py` | Rules vs. decision tree comparison (leave-one-session-out) |
| `benchmark.py` | Per-frame speed measurement |

The recorded videos are not included in this repo (size and privacy). Only
`recordings/features.csv` is included, so `train.py` can be rerun.
