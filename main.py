r"""
Kuob - CV-based posture detection. This file runs the app.

It only connects the parts and switches between the screens:
  camera.py       webcam frames (black borders removed, mirrored)
  pose.py         frame -> body landmarks -> posture features
  calibration.py  sit straight 10 s -> your straight baseline
  detection.py    smoothing + rules -> GOOD or BAD
  session.py      alert timing + session stats
  dataset.py      recording training clips (developer keys G / B / N)
  ui.py           everything you see and hear

Run:   .venv\Scripts\python.exe main.py
Keys:  click / Enter / Space = the button      C = calibrate
       D = developer panel      G / B = record good / bad clip, N = stop
       Q or Esc = quit
"""

import time

import cv2

import ui
from calibration import STEP_SECONDS, Calibrator
from camera import Camera
from dataset import SessionRecorder
from detection import Smoother, check_posture, feature_flags, get_verdict
from pose import FEATURE_NAMES, PoseDetector
from session import PostureSession

WINDOW = "Kuob - Posture Detector"
KEY_ENTER, KEY_SPACE, KEY_ESC = 13, 32, 27


def on_mouse(event, x, y, _flags, mouse):
    """OpenCV calls this on every mouse event; we remember the last click.
    (_flags is required by OpenCV but not needed here.)"""
    if event == cv2.EVENT_LBUTTONDOWN:
        mouse["click"] = (x, y)


def main():
    camera = Camera()
    detector = PoseDetector()

    calibrator = Calibrator()   # sit straight 10 s
    straight = None             # the user's straight baseline, filled in after "Complete"
    smoother = Smoother()       # smooths all features (needs nose + shoulders)
    nose_smoother = Smoother()  # smooths just the nose height (needs only the nose)
    stats = PostureSession()    # alert timing + good/bad time totals
    recorder = SessionRecorder(FEATURE_NAMES)  # training clips (Phase 5)

    # Window + mouse clicks (for the on-screen button)
    cv2.namedWindow(WINDOW)
    ui.use_normal_cursor(WINDOW)
    mouse = {"click": None}
    cv2.setMouseCallback(WINDOW, on_mouse, mouse)

    screen = "start"  # "start" -> "ready" -> "calibrating" -> "live"
    dev_mode = False  # D toggles the developer panel
    start = prev = time.time()
    frame_count = 0   # for the average FPS (playback speed of clip videos)

    while True:
        frame = camera.read()
        if frame is None:
            print("Failed to read frame from camera.")
            break
        clean_frame = frame.copy()  # saved to clip videos (no dots or text on it)
        frame_count += 1
        now = time.time()
        fps = 1.0 / max(now - prev, 1e-6)
        prev = now

        if screen == "start":
            canvas = ui.draw_start_screen()  # no pose detection on the title screen
        else:
            pose = detector.detect(frame, (now - start) * 1000)
            if dev_mode and pose.landmarks:
                ui.draw_skeleton(frame, pose.landmarks)

            # Average the last few frames so one jittery frame doesn't decide anything
            smoothed = smoother.update(pose.features)
            smoothed_nose = nose_smoother.update(
                None if pose.nose_y is None else {"nose_y": pose.nose_y})
            nose_y = smoothed_nose["nose_y"] if smoothed_nose else None

            if screen == "ready":
                label = pose.view_problem or "Get comfortable in front of the camera"
                canvas = ui.draw_main_screen(frame, label, ui.BLUE_BG, "Start Calibration")

            elif screen == "calibrating":
                # Sit straight 10 s -> Complete
                calibrator.update(pose.features)
                if calibrator.waiting:
                    button = "Complete"
                else:
                    button = f"{calibrator.seconds_left():.0f}"  # countdown, not clickable
                canvas = ui.draw_main_screen(frame, f"Sit Straight for {STEP_SECONDS} Seconds",
                                             ui.BLUE_BG, button, calibrator.waiting,
                                             calibrator.message or pose.view_problem or "")

            else:  # "live"
                verdict = get_verdict(smoothed, nose_y, straight)
                if stats.update(verdict):  # True when bad posture has lasted too long
                    ui.play_alert_sound()
                if verdict:
                    label, background = "BAD POSTURE", ui.RED_BG
                elif verdict == []:
                    label, background = "GOOD POSTURE", ui.BLUE_BG
                else:
                    label, background = pose.view_problem or "Checking...", ui.BLUE_BG
                canvas = ui.draw_main_screen(frame, label, background, "Start Calibration")
                ui.draw_feature_cards(canvas, feature_flags(smoothed, nose_y, straight))
                ui.draw_stats(canvas, stats.elapsed_seconds(), stats.good_percent(),
                              stats.alert_count)
                if recorder.label:
                    recorder.record(clean_frame)  # Phase 5 training clip

            if dev_mode:
                live = screen == "live"
                values = dict(smoothed or {})
                if nose_y is not None:
                    values["nose_y"] = nose_y  # known even when the shoulders aren't
                ui.draw_dev_panel(
                    canvas, fps, values, straight,
                    rules=check_posture(smoothed, nose_y, straight) if live else None,
                    recording=((recorder.clip_name, recorder.frames_in_clip)
                               if recorder.label else None),
                    show_keys=live)

        # --- Show the frame, then react to the keyboard / mouse ---
        cv2.imshow(WINDOW, canvas)
        key = cv2.waitKey(1) & 0xFF
        click, mouse["click"] = mouse["click"], None
        pressed = ui.button_clicked(click) or key in (KEY_ENTER, KEY_SPACE)

        if key in (ord("q"), KEY_ESC):
            break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break  # window closed with the X button
        if key == ord("d"):
            dev_mode = not dev_mode

        if screen == "start" and pressed:
            screen = "ready"
        elif screen in ("ready", "live") and (pressed or key == ord("c")):
            recorder.stop()  # don't record while calibrating
            calibrator.start()
            screen = "calibrating"
        elif screen == "calibrating" and pressed:
            if calibrator.finish():  # True after "Complete"
                straight = calibrator.straight
                recorder.new_session(calibrator.raw)
                print(f"Calibrated.\n  straight: {straight}")
                screen = "live"

        # Training recording keys (only once calibrated)
        if screen == "live":
            if key in (ord("g"), ord("b")):
                # Save the clip at the camera's real average speed, so it plays normally
                avg_fps = frame_count / max(time.time() - start, 1e-6)
                h, w = clean_frame.shape[:2]
                recorder.start("good" if key == ord("g") else "bad", avg_fps, (w, h))
            if key == ord("n"):
                recorder.stop()

    recorder.stop()  # finish a clip that's still recording
    camera.release()
    detector.close()
    cv2.destroyAllWindows()
    print(stats.summary())


if __name__ == "__main__":
    main()
