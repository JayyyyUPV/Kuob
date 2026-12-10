# Kuob — paper notes (IEEE, A4 two-column)

Raw material for the paper, based on the code and the recordings as of 2026-12-06.
Adapted from the asmex template you pasted (that project isn't in this workspace).
Items marked **[CHECK]** are things I'm unsure about or you must verify.

---

## 0. How "sitting straight" and "slouching" are defined (put this early in the paper)

There is no universal definition in the code. Posture is judged **relative to each user's own calibration**, which in the final app is a single 10 s "sit straight" step:

| Term | Definition (code) |
|---|---|
| **Straight baseline** | The user sits upright, facing the screen, for `STEP_SECONDS = 10` s (`Calibrator` in `calibration.py`). The first `DISCARD_SECONDS = 2` s are thrown away (user still settling). The remaining frames' features are averaged (`baseline_from`, `average_features`) into one vector `straight`. If the nose and shoulders were never visible, the step restarts. This is the app's only calibration. |
| **Slouch baseline (data collection only)** | The recorded sessions 1–6 also had a second 10 s step where the user deliberately slouched heavily, facing the screen. It is used only for the decision-tree comparison (the tree needs it to rescale features); the rules never used it, so it was removed from the app. |
| **Valid slouch (data collection only)** | `is_separated()`: `neck_ratio` must DROP by ≥ 0.03, or `nose_y` must RISE by ≥ 0.03 (`MIN_SPREAD`). Direction matters. Session 4's slouch step failed this check (done while looking sideways), so session 4 is left out of the tree comparison but still scored by the rules. |
| **Frame usable** | Nose and both shoulders must be clearly seen: MediaPipe visibility > 0.5 AND the point > 3 % inside the frame (`is_clearly_seen`, `EDGE_MARGIN`). |
| **Bad posture (rules)** | Compared with `straight`, smoothed over 15 frames (`SMOOTHING_FRAMES`): nose lower by > 0.08 of frame height, OR `neck_ratio` < 85 % of baseline, OR shoulder line lower by > 0.05 of frame height → "Slouching"; shoulder width > 115 % → "Leaning in". (A shoulder-tilt rule existed during development and was removed; see Implementation.) |
| **Alert** | Bad posture continuously for 5 s (`ALERT_AFTER_SECONDS`), repeating every 10 s (`session.py`). |
| **Ground-truth labels** | Whole clips, labelled by the author's intent and the file name (`clip_NN_good.mp4` / `_bad.mp4`). Every frame inherits its clip's label. Good = natural working postures (typing, reading, looking at keyboard, turning head). Bad = slight/moderate/heavy slouch, head forward, sunk in chair. **The labels are subjective and there is no independent expert/clinical reference [CHECK: say this in Limitations].** |

Key point to state: the **final app calibrates with one 10 s straight step and judges posture with rules against that baseline**. During development a second "slouch" step was recorded; the decision tree used it to rescale `neck_ratio` and `nose_y` to 0 = straight, 1 = slouch, and a rule that put the limit halfway between straight and slouch was tried and rejected (33 % false alarms). Because the rules performed best and never needed the slouch step, it was dropped, halving calibration time.

---

## 1. ABSTRACT INFO

**Draft (6 sentences):** Prolonged slouching at a laptop is common and easy to miss. We present Kuob, a desktop application that detects bad sitting posture in real time from an ordinary front-facing webcam, with no extra hardware. Kuob extracts upper-body landmarks with MediaPipe's pose landmarker, turns them into five scale-free features, and judges each frame against the user's own 10 s straight-posture calibration using simple threshold rules. On a held-out recording session not used for any tuning, the rules reached 99.9 % accuracy with no false alarms, compared with 98.3 % accuracy and 2.7 % false alarms for a depth-3 decision tree trained on four earlier sessions. Removing per-session calibration lowered accuracy from 98.8 % to 76.7 % and raised false alarms from 1.7 % to 30.3 %, showing that calibration is the key component. The pipeline runs on a laptop CPU at about 20 FPS, with the rule stage costing 0.05 ms per frame.

**[CHECK before submitting]** All results are from one person on one laptop, and the held-out test is a single session. Prefer "performed at least as well as" over "outperformed" when comparing rules and tree.

**IEEE keywords:** posture detection; pose estimation; computer vision; webcam; decision trees. (Alternates: human activity recognition; personal calibration; ergonomics.)

---

## 2. INTRODUCTION

**Motivation:** People work at laptops for hours. Slouching causes neck/back strain, and people don't notice it. Wearables and depth cameras work but cost extra. A built-in webcam is already there. The hard part is that "bad posture" looks different for every body, chair and camera angle, so fixed thresholds fail. A short per-user calibration is the answer.

**Contributions (3 bullets):**
- A **10-second per-user calibration** (sit straight once) that makes posture rules work across different camera setups without a trained model. Removing it cut accuracy from 98.8 % to 76.7 % in our recordings.
- A set of **five simple, scale-free landmark features** from a laptop webcam, and the finding that **shoulder height** and **nose height** separate good from bad posture far better than the neck ratio (on all six sessions, each rule alone: shoulder height caught 85.7 % of slouch frames with 0.0 % false alarms, nose height 84.9 % with 1.1 %, neck ratio only 31.3 % with 1.7 %, because slouching sinks the nose and shoulders together).
- A **real-time, explainable application** with alerts and session statistics, and an evaluation comparing hand-written rules against a decision tree under leave-one-session-out testing, with released benchmark scripts.

---

## 3. RELATED WORK (only sources I'm confident exist)

- **Pose estimation:** OpenPose [1] introduced real-time multi-person 2D keypoints; BlazePose [2] is the lightweight on-device model behind MediaPipe's pose landmarker, which we use via the MediaPipe framework [3]. We use the "lite" model (5.78 MB).
- **Classifiers:** Decision trees follow CART [4] and are implemented with scikit-learn [5]. We chose depth 3 so the model can be printed and explained.
- **Tools:** OpenCV [6] for capture, cropping, and video I/O.
- **How we differ:** Many posture systems train a classifier on pooled data. We instead (a) calibrate each user, (b) judge by deviation from the user's own straight posture, and (c) evaluate on a held-out session to mimic a new setup. **[CHECK: I did not cite specific posture-detection papers because I can't verify any from memory. Add 2–3 from your own literature search (e.g. search IEEE Xplore for "sitting posture webcam").]**

---

## 4. DESIGN

**Architecture (modules):**

| File | Role |
|---|---|
| `main.py` | camera loop, switches screens (start → ready → calibrating → live), key handling |
| `camera.py` | webcam capture; crops black borders (`find_picture_area`), mirrors |
| `pose.py` | `PoseDetector` (MediaPipe PoseLandmarker, VIDEO mode), `compute_features()`, `check_view()` |
| `calibration.py` | `Calibrator` (10 s straight step), `baseline_from`; `is_separated`, `normalize` (only for the offline tree comparison) |
| `detection.py` | `Smoother` (15-frame moving average), `feature_flags`, `check_posture`, `get_verdict` (rules only) |
| `session.py` | `PostureSession`: alert timing, good-posture percentage |
| `dataset.py` | `SessionRecorder`: saves clips + calibration CSV |
| `extract_features.py`, `train.py`, `check_data.py`, `benchmark.py` | offline pipeline |
| `ui.py` | drawing and alert sound |

**Features (`pose.compute_features`)** (all from nose + shoulder landmarks):
- `neck_ratio` = (shoulder-mid y − nose y in px) / shoulder width in px (smaller = slouch)
- `nose_y` = nose height, 0 top → 1 bottom (bigger = sunk)
- `shoulder_y` = shoulder line height, 0 top → 1 bottom (bigger = sunk)
- `shoulder_width` = shoulder width / frame width (bigger = leaning in)
- `shoulder_tilt` = shoulder line angle in degrees (still recorded and used by the tree comparison; no rule uses it)

**Step-by-step flow (for the figure):**
1. Webcam frame → crop black borders → mirror (`camera.py`)
2. MediaPipe PoseLandmarker → 33 landmarks (`pose.py`)
3. `check_view`: nose and both shoulders clearly inside the frame? If not → show "Can't see…" and skip
4. `compute_features` → 5 numbers
5. `Smoother` → average of last 15 frames
6. Calibration only: collect 10 s of sitting straight → average (first 2 s dropped) → `straight` (redo if the nose and shoulders were never seen)
7. Live: `get_verdict` → threshold rules against the straight baseline (the decision tree exists only as an offline comparison in `train.py`)
8. `PostureSession.update` → alert after 5 s of bad posture; update good %
9. `ui` draws label (GOOD/BAD), feature cards, stats

**Fallback:** if only the nose is visible (deep slouch pushes shoulders off-screen), only the nose-drop rule runs.

**Evaluation pipeline:** record clips (keys G/B/N) → `check_data.py` → `extract_features.py` (same `PoseDetector`) → `train.py` (scores the rules on every session; then rules vs `DecisionTreeClassifier(max_depth=3)`, leave-one-session-out, on the sessions with a valid slouch step). No model is saved.

---

## 5. IMPLEMENTATION

- **Language/stack:** Python 3.14.4, OpenCV 5.1.0, MediaPipe 1.2.3 (Tasks API), NumPy 2.5.5, scikit-learn 1.9.1, matplotlib 3.11.2. About 1,543 lines of Python in total (all `*.py` files, as counted by `benchmark.py`).
- **Hardware used for measurements:** Intel Core i7-13650HX, 23.7 GB RAM, Windows 11, CPU only.
- **Camera quirk:** the webcam returns 1280×720 with black borders (real picture about 960×540). `find_picture_area` finds them once at start-up; without the crop, points on the border look "inside the frame".
- **MediaPipe quirk:** off-screen landmarks are often reported ~98 % visible, so `is_clearly_seen` also demands a 3 % margin from the frame edge.
- **Normalisation (tree comparison only):** only `neck_ratio` and `nose_y` are divided by the user's slouch change. `shoulder_width` and `shoulder_tilt` change sign between people when slouching, and `shoulder_y` changes less in the calibration slouch than in real slouches, so those three are measured in fixed units away from straight.
- **Slouch-step direction check (data collection):** in session 4 the user slouched while looking left/right, which made `neck_ratio` go UP; it passed a size-only check. `is_separated` now checks direction, which is how session 4 is excluded from the tree comparison.
- **Shoulder-tilt rule removed:** the first version also flagged "Shoulders tilted" when the shoulder angle differed from straight by > 8°. On the six recorded sessions it caught 0.1 % of slouch frames on its own and changed only 2 of 13,862 verdicts (both slouch frames also missed by the other rules: session 6 recall 99.8 % → 99.7 %, session 4 accuracy 79.5 % → 79.4 %), so it was removed to keep the rules minimal. None of the clips contained tilted shoulders, so the rule was untested rather than shown useless.
- **Derived feature for old data:** `shoulder_y` was added after sessions 1–4 were recorded; their calibration CSVs were upgraded using `shoulder_y = nose_y + neck_ratio·shoulder_width·W/H` (verified within 1 px on 9,356 clip frames; originals in `recordings/backup_calibration/`).
- **Alert sound:** `BadSound.wav` (5.25 s) played with Windows' `PlaySoundW` (winmm.dll) through `ctypes`, asynchronously so the video doesn't freeze; if the file is missing, `MessageBeep(0x30)` instead. The `winsound` module is blocked on this machine, and MCI (`mciSendStringW`, which could play MP3) fails with error 277, so the sound must be a WAV file.
- **Observed MediaPipe/scikit-learn issue [CHECK: cause not determined]:** on this machine, once scikit-learn had been imported, MediaPipe's `detect_for_video` stalled (reproduced at clip 7 of a 22-clip loop; without scikit-learn all 22 finished). The final app and `benchmark.py` never import scikit-learn, so they are not affected; only `train.py` uses it, and it runs no pose detection. I only reproduced the stall when scikit-learn was loaded first, so the exact trigger is unconfirmed.

---

## 6. EVALUATION

**Data:** 6 recorded sessions (one person, one laptop), 13,862 usable labelled frames. The sessions were recorded with the development calibration (10 s straight + 10 s slouch); the rules use only the straight part, the tree also uses the slouch part. Session 4's slouch step failed the direction check (done while looking sideways), so session 4 is excluded from the rules-vs-tree comparison but scored by the rules (see "Hardest case" below).
- **Development set:** sessions 1, 2, 3, 5: **9,259 frames (5,365 good, 3,894 bad)**. The 0.05 shoulder threshold was chosen on sessions 1–4, before sessions 5 and 6 were recorded. Clips are 25–50 s (a few are < 5 s).
- **Held-out test set:** session 6, recorded afterwards with carefully labelled clips: **3,277 frames (1,846 good, 1,431 bad)**. Nothing was tuned on it.

**Ground truth:** the clip labels (`_good` / `_bad`) are treated as ground truth. Every frame where a method disagrees with its clip's label counts as an error.

**Main result: held-out session 6** (tree trained on sessions 1, 2, 3, 5; rules unchanged):

| Method | Accuracy | F1 (bad) | Recall (bad) | False alarms (good) | TP / FN / FP / TN |
|---|---|---|---|---|---|
| **Rules** | **99.9 %** | **0.999** | 99.7 % | **0.0 %** | 1427 / 4 / 0 / 1846 |
| Decision tree | 98.3 % | 0.981 | 99.6 % | 2.7 % | 1425 / 6 / 49 / 1797 |

Per clip (session 6, % of usable frames called BAD):

| Clip | Expected | Usable frames | Rules | Tree |
|---|---|---|---|---|
| 01 | good | 611 | 0 % | 0 % |
| 02 | good | 619 | 0 % | 0 % |
| 03 | good | 616 | 0 % | 8 % |
| 04 | bad | 547 of 663 | 99 % | 99 % |
| 05 | bad | 638 | 100 % | 100 % |
| 06 | bad | 246 of 609 | 100 % | 100 % |

Errors: rules missed 4 frames at the start of clip 04 (0.0–0.4 s, still moving into the slouch). The tree raised a 2 s false alarm in clip 03 (2.5–4.5 s) and missed 6 frames near the start of clip 04. In clip 06, deep slouching pushed the shoulders out of view in 363 of 609 frames; those frames were not scored (live, the nose-only rule still covers them).

**Ablation: is per-session calibration needed?** The rules were run on every usable session (1, 2, 3, 5, 6) twice: once with the session's own straight baseline, once with the average straight baseline of the *other* sessions (i.e. no calibration for this setup).

| Rules with… | Accuracy | Recall (bad) | False alarms (good) |
|---|---|---|---|
| **Own calibration** | **98.8 %** | 99.3 % | **1.7 %** |
| No calibration (average of other sessions) | 76.7 % | 86.2 % | 30.3 % |

Per session accuracy without calibration: 1: 70.3 %, 2: 94.2 %, 3: 62.8 %, 5: 98.9 %, 6: 70.1 % (with calibration: 99.2 %, 98.4 %, 96.1 %, 98.9 %, 99.9 %).

Why: the straight posture lands in a different place in the picture each session (lid angle, chair, distance). Straight nose height ranged from 0.308 (session 3) to 0.421 (session 6) of the frame, and straight shoulder height from 0.744 to 0.847, a spread larger than the thresholds themselves (0.08 and 0.05).

| Session | Straight nose_y | Straight shoulder_y | Straight neck_ratio | Straight shoulder_width |
|---|---|---|---|---|
| 1 | 0.393 | 0.844 | 0.599 | 0.423 |
| 2 | 0.345 | 0.800 | 0.593 | 0.431 |
| 3 | 0.308 | 0.744 | 0.627 | 0.391 |
| 5 | 0.346 | 0.822 | 0.650 | 0.414 |
| 6 | 0.421 | 0.847 | 0.622 | 0.387 |

**Hardest case: slouching while looking around (session 4).** Session 4's good and bad clips were both recorded while turning the head left and right. With only its straight baseline, the rules scored:

| Session 4 clip | Frames | Rules result |
|---|---|---|
| good (looking around) | 661 | 15 false-alarm frames (2.3 %) |
| bad (slouching while looking around) | 665 | **258 slouch frames missed (38.8 %)** |
| **Overall** | 1,326 | **79.4 % accuracy** |

Turning the head moves the nose sideways instead of down, so the nose rule fires less, and this session's slouch also lowered the shoulders less. This is the main weakness of the rules. **[CHECK: watch session_004/clip_02_bad.mp4 to describe what the missed frames look like.]**

**Rules on all six sessions** (13,862 frames, `train.py` "Rules on every session"): accuracy **96.9 %**, F1 0.964, recall 95.1 %, false alarms 1.7 % (TP 5697 / FN 293 / FP 136 / TN 7736). Without session 4 the rules score 98.8 % (the ablation row above).

**Development-set comparison** (sessions 1, 2, 3, 5; tree = trained on the other sessions, tested on the held-out one; rules = fixed thresholds, no training, but the 0.05 shoulder threshold was chosen on this data):

| Method | Accuracy | F1 (bad) | Recall (bad) | False alarms (good) |
|---|---|---|---|---|
| Rules without shoulder rule | 95.7 % | 0.948 | 92.9 % | 2.3 % |
| **Rules + shoulder rule (final)** | **98.4 %** | **0.981** | 99.2 % | 2.3 % |
| Rules, "halfway between straight and slouch" (rejected) | 80.8 % | 0.814 | 99.8 % | 33.0 % |
| Decision tree (leave-one-session-out) | 94.6 % | 0.939 | 98.4 % | 8.1 % |

**Per held-out session (accuracy):**

| Session | Rules | Tree |
|---|---|---|
| 1 | 99.2 % | 98.8 % |
| 2 | 98.4 % | 97.8 % |
| 3 | 96.1 % | 77.7 % (34.6 % false alarms) |
| 5 | 98.9 % | 99.1 % |

Tree performance rose from 84.4 % (3 sessions) to 94.6 % (4 sessions), but more sessions did not help every session (see the next table). The rules need no training, but their thresholds were chosen by looking at these recordings.

**What `train.py` prints (all five sessions with a valid slouch step, 1, 2, 3, 5, 6; tree = leave-one-session-out, so each tree is trained on the other four sessions, now including session 6):**

| Method | Accuracy | F1 (bad) | Recall (bad) | False alarms (good) | TP / FN / FP / TN |
|---|---|---|---|---|---|
| **Rules** | **98.8 %** | **0.985** | 99.3 % | **1.7 %** | 5290 / 35 / 121 / 7090 |
| Decision tree | 92.8 % | 0.914 | 90.4 % | 5.5 % | 4816 / 509 / 398 / 6813 |

| Held-out session | Rules | Tree |
|---|---|---|
| 1 | 99.2 % | 98.8 % |
| 2 | 98.4 % | **80.9 %** (97.8 % when session 6 was not in its training data) |
| 3 | 96.1 % | 81.6 % |
| 5 | 98.9 % | 99.0 % |
| 6 | 99.9 % | 98.3 % |

Adding session 6 to the tree's training data made session 2 much worse (97.8 % → 80.9 %), so one extra session can move the tree's thresholds a lot. The rules don't change between runs. **[CHECK: cause not investigated; one explanation is that session 6's normalised values differ from session 2's, so a depth-3 tree's splits move.]**

**Test-case table, development set (per clip; "actual" = % of usable frames the method called BAD):**

| Session | Clip | Input (what was done) | Expected | Frames | Rules | Tree |
|---|---|---|---|---|---|---|
| 1 | 01 | good | good | 850 | 0 % | 2 % |
| 1 | 03 | good | good | 663 | 0 % | 1 % |
| 1 | 04 | good | good | 795 | 4 % | 0 % |
| 1 | 06 | bad | bad | 658 | 100 % | 100 % |
| 1 | 08 | bad | bad | 661 | 100 % | 97 % |
| 2 | 01 | good | good | 607 | 1 % | 1 % |
| 2 | 02 | good | good | 612 | 2 % | 3 % |
| 2 | 03 | bad | bad | 616 | 99 % | 99 % |
| 2 | 04 | bad | bad | 623 | 99 % | 99 % |
| 3 | 01 | good (typing) | good | 612 | 0 % | 17 % |
| 3 | 03 | bad (typing) | bad | 612 | 100 % | 100 % |
| 3 | 04 | good | good | 496 | 14 % | 54 % |
| 5 | 01 | good | good | 608 | 0 % | 0 % |
| 5 | 02 | bad | bad | 621 | 98 % | 98 % |

Clips under 100 frames omitted for brevity (full list from `paper_eval.py`, see below). **[CHECK: I did not note exactly what the user did in each clip except session 3 (typing). Fill the "Input" column from your memory.]**

**Speed and size (`benchmark.py`, 2,505 frames from the clips — first 100 of each clip — CPU only):**

| Step | Mean (ms) | Median (ms) |
|---|---|---|
| Read + decode frame | 2.90 | 2.51 |
| MediaPipe pose + features | 48.57 | 49.42 |
| Smoothing + rules | 0.051 | 0.050 |
| **Pose + rules per frame** | **48.6 → about 21 FPS** | **49.5 → about 20 FPS** |

Pose estimation is almost all of the cost; the rules add about 0.1 %. For comparison, an earlier benchmark version timed the decision tree at 0.60 ms mean per frame (about 12× the rules). Timings vary between runs (an earlier run gave a 44.5 ms median pose time). **[CHECK: run `benchmark.py` 2–3 times and report the median across runs; live FPS with the real webcam was not measured — the dev panel in `main.py` (press D) shows it.]**

| Artifact | Size |
|---|---|
| MediaPipe pose model (`pose_landmarker_lite.task`) | 5.78 MB |
| Decision tree (comparison only; no longer saved by `train.py`) | 2.43 KB |

**Reproduce:** `check_data.py` → `extract_features.py` → `train.py` → `benchmark.py`. The tables above come from `train.py`, `benchmark.py` and a one-off script at `C:\Users\Ej\AppData\Local\Temp\claude\s\310292575302\scratchpad\paper_eval.py` (outside the project; copy it into the project if you want to cite it).

---

## 7. LIMITATIONS & FUTURE WORK

**Limitations (be honest about these):**
1. **One person, one laptop, 6 sessions.** Nothing here shows it works for other people, cameras or chairs.
2. **Only one dedicated held-out session.** The shoulder threshold (0.05) was picked on sessions 1–4, so development-set rule numbers are optimistic. Session 6 is an honest test, but it is a single session; a 99.9 % vs 98.3 % gap is weak evidence on its own.
3. **Labels are subjective and clip-level.** Every frame inherits its clip's label, including moments of transition; there is no clinical or expert reference for "good" or "bad".
4. **Session 3 is hard for the tree** (34.6 % false alarms), probably because good-posture frames there look like slouch frames in the normalised space. Cause not confirmed.
5. **Slouching while looking around is the weakest case:** in session 4 the rules missed 38.8 % of slouch frames (79.4 % accuracy), because a turned head moves the nose sideways rather than down.
6. **The final calibration was not used to record the data:** sessions 1–6 were recorded with straight + slouch steps. The rules only read the straight part, which is identical to the final 10 s step, so the results carry over, but no session was recorded with the final app.
7. **Deep slouches push shoulders off-screen**, so only the nose rule can run; those frames can't be scored.
8. **Camera position matters:** moving the laptop after calibrating breaks the baseline; the user must recalibrate (key C).
9. **Calibration depends on the user's honesty:** if the "straight" posture isn't actually good, the app learns a bad baseline.
10. **Only 2D** from a front view: forward head or lean toward the screen is inferred indirectly.
11. **Not every posture type was recorded:** no clip had tilted shoulders (the tilt rule was removed for that reason), and the lean-in rule never decided a verdict on its own, because the nose and shoulder-height rules also caught every frame it flagged. Both need dedicated clips before they can be evaluated.

**Future work (realistic):** handle slouching while the head is turned (e.g. rely more on shoulder height when the nose moves sideways); record 5+ more sessions from other people and fix the thresholds on some sessions, test on others; add a start screen / guided calibration; a side-view or depth cue; reminders based on time-in-posture; test other pose models.

---

## 8. REFERENCES (IEEE format; all real, verified from memory — **[CHECK]** page numbers and DOIs before submission)

[1] Z. Cao, G. Hidalgo, T. Simon, S.-E. Wei, and Y. Sheikh, "OpenPose: Realtime multi-person 2D pose estimation using part affinity fields," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 43, no. 1, pp. 172–186, Jan. 2021.

[2] V. Bazarevsky, I. Grishchenko, K. Raveendran, T. Zhu, F. Zhang, and M. Grundmann, "BlazePose: On-device real-time body pose tracking," arXiv:2006.10204, 2020.

[3] C. Lugaresi *et al.*, "MediaPipe: A framework for building perception pipelines," arXiv:1906.08172, 2019.

[4] L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, *Classification and Regression Trees*. Belmont, CA, USA: Wadsworth, 1984.

[5] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.

[6] G. Bradski, "The OpenCV Library," *Dr. Dobb's Journal of Software Tools*, 2000.

[7] C. R. Harris *et al.*, "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, 2020.
