
import ctypes
import os

import cv2
import numpy as np

from config import ALERT_SOUND_PATH, LOGO_PATH
from pose import CONNECTIONS, FEATURE_NAMES, MIN_VISIBILITY, SHOULDERS, UPPER_BODY, to_pixels

# ---------------------------------------------------------------------------
# Look: colors (OpenCV uses BGR, not RGB), font and layout
# ---------------------------------------------------------------------------
BLUE_BG = (253, 219, 163)   # light blue background
RED_BG = (58, 54, 211)      # bad-posture background
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
DARK = (70, 70, 70)
GREY = (160, 160, 160)
ACCENT = (212, 176, 41)     # the wireframe's teal text color
OK_GREEN = (80, 170, 60)
PROBLEM_RED = (50, 50, 220)

FONT = cv2.FONT_HERSHEY_DUPLEX

# Layout in pixels: left column | video | right column
WIDTH, HEIGHT = 1360, 720
VIDEO_W, VIDEO_H = 800, 450
VIDEO_X, VIDEO_Y = (WIDTH - VIDEO_W) // 2, 20
SIDE_W = 240
LEFT_X = 20
RIGHT_X = WIDTH - SIDE_W - 20
LABEL_Y = VIDEO_Y + VIDEO_H + 60
BUTTON = (WIDTH // 2 - 180, VIDEO_Y + VIDEO_H + 95, 360, 80)  # x, y, width, height

# Feature cards: (title, feature name, text shown when it's a problem)
CARDS = [
    ("NECK", "neck_ratio", "Slouching"),
    ("NOSE", "nose_y", "Head dropped"),
    ("SHOULDER DROP", "shoulder_y", "Sunk down"),
    ("SHOULDERS", "shoulder_width", "Leaning in"),
]


# ---------------------------------------------------------------------------
# Logo (optional): if the file is missing, the title is drawn as text instead
# ---------------------------------------------------------------------------
def load_logo():
    """Load the logo and cut off its empty (fully transparent) border."""
    if not os.path.exists(LOGO_PATH):
        return None
    logo = cv2.imread(LOGO_PATH, cv2.IMREAD_UNCHANGED)  # UNCHANGED keeps transparency
    if logo.ndim == 2:  # grayscale image -> 3 color channels
        logo = cv2.cvtColor(logo, cv2.COLOR_GRAY2BGR)
    if logo.shape[2] == 4:
        ys, xs = np.where(logo[:, :, 3] > 0)  # pixels that aren't transparent
        logo = logo[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return logo


LOGO = load_logo()


# ---------------------------------------------------------------------------
# Windows extras. We call Windows directly with ctypes because the usual
# `winsound` module is blocked on this laptop. On other systems they do nothing.
# ---------------------------------------------------------------------------
SND_ASYNC = 0x1         # return right away: the sound plays in the background
SND_NODEFAULT = 0x2     # if the file can't play, stay silent (we beep instead)
SND_FILENAME = 0x20000  # the first argument is a file path


def play_alert_sound():
    """Play BadSound.wav in the background, so the video doesn't freeze.
    If the file is missing or can't play, use the Windows warning beep instead."""
    try:
        # PlaySoundW (Windows' winmm.dll) only plays WAV files; it returns 0 on failure
        if os.path.exists(ALERT_SOUND_PATH) and ctypes.windll.winmm.PlaySoundW(
                ALERT_SOUND_PATH, None, SND_FILENAME | SND_ASYNC | SND_NODEFAULT):
            return
        ctypes.windll.user32.MessageBeep(0x30)  # 0x30 = "exclamation" sound
    except Exception:
        pass  # no sound available -> the red screen still shows the problem


def use_normal_cursor(window_name):
    """OpenCV shows a crosshair over the picture; switch it to the normal arrow."""
    try:
        user32 = ctypes.windll.user32
        user32.FindWindowW.restype = ctypes.c_void_p
        user32.GetWindow.restype = ctypes.c_void_p
        user32.GetWindow.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        user32.LoadCursorW.restype = ctypes.c_void_p
        user32.LoadCursorW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        user32.SetClassLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]

        window = user32.FindWindowW(None, window_name)
        picture_area = user32.GetWindow(window, 5)                # 5 = GW_CHILD
        arrow = user32.LoadCursorW(None, ctypes.c_void_p(32512))  # 32512 = IDC_ARROW
        for hwnd in (window, picture_area):
            if hwnd:
                user32.SetClassLongPtrW(hwnd, -12, arrow)         # -12 = GCLP_HCURSOR
    except Exception:
        pass  # not on Windows -> keep the default cursor


# ---------------------------------------------------------------------------
# Small drawing helpers
# ---------------------------------------------------------------------------
def new_canvas(color):
    return np.full((HEIGHT, WIDTH, 3), color, dtype=np.uint8)


def text_center(canvas, text, cx, y, scale, color, thickness=2):
    """Draw text centered horizontally on cx (y = baseline)."""
    (w, _), _ = cv2.getTextSize(text, FONT, scale, thickness)
    cv2.putText(canvas, text, (cx - w // 2, y), FONT, scale, color, thickness, cv2.LINE_AA)


def text_left(canvas, text, x, y, scale=0.5, color=DARK, thickness=1):
    cv2.putText(canvas, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def card(canvas, x, y, w, h):
    """White card (a plain rectangle keeps it simple)."""
    cv2.rectangle(canvas, (x, y), (x + w, y + h), WHITE, -1)


def number(value):
    """Format a number for the developer panel ('--' when there's none)."""
    return "--" if value is None else f"{value:.2f}"


def draw_controls(canvas, text):
    """Keyboard controls along the bottom edge."""
    text_center(canvas, text, WIDTH // 2, HEIGHT - 14, 0.8, DARK, 2)


def paste_logo(canvas, logo, cx, bottom_y, max_w, max_h):
    """Paste the logo centered on cx, ending at bottom_y. A transparent PNG
    (4 channels) is blended in using its alpha channel."""
    scale = min(max_w / logo.shape[1], max_h / logo.shape[0])
    logo = cv2.resize(logo, (int(logo.shape[1] * scale), int(logo.shape[0] * scale)))
    h, w = logo.shape[:2]
    x, y = cx - w // 2, bottom_y - h
    area = canvas[y:y + h, x:x + w]
    if logo.shape[2] == 4:
        alpha = logo[:, :, 3:] / 255.0  # 0 = transparent, 1 = solid
        area[:] = (alpha * logo[:, :, :3] + (1 - alpha) * area).astype(np.uint8)
    else:
        area[:] = logo


# ---------------------------------------------------------------------------
# Button
# ---------------------------------------------------------------------------
def draw_button(canvas, text, enabled=True):
    x, y, w, h = BUTTON
    card(canvas, x, y, w, h)
    text_center(canvas, text, x + w // 2, y + h // 2 + 12, 1.1, ACCENT if enabled else GREY)


def button_clicked(click):
    """True if the mouse click (x, y) is inside the button."""
    if click is None:
        return False
    x, y, w, h = BUTTON
    return x <= click[0] <= x + w and y <= click[1] <= y + h


# ---------------------------------------------------------------------------
# Screens
# ---------------------------------------------------------------------------
def draw_start_screen():
    canvas = new_canvas(BLUE_BG)
    cx = WIDTH // 2
    if LOGO is not None:
        paste_logo(canvas, LOGO, cx, 510, max_w=1000, max_h=460)  # the logo is the title
    else:
        # No logo file: title text with a dark "shadow" drawn slightly offset underneath
        text_center(canvas, "Kuob", cx + 6, 356, 5.0, DARK, 14)
        text_center(canvas, "Kuob", cx, 350, 5.0, WHITE, 14)
    draw_button(canvas, "Start")
    draw_controls(canvas, "Enter / click Start      Q - Quit")
    return canvas


def draw_main_screen(video, label, background, button_text, button_enabled=True,
                     message=""):
    """Camera picture + status label + button (ready / calibrating / live)."""
    canvas = new_canvas(background)
    canvas[VIDEO_Y:VIDEO_Y + VIDEO_H, VIDEO_X:VIDEO_X + VIDEO_W] = cv2.resize(
        video, (VIDEO_W, VIDEO_H))
    text_center(canvas, label, WIDTH // 2, LABEL_Y, 1.3, BLACK, 2)
    if message:  # e.g. "Couldn't see your nose + shoulders - adjust and try again"
        text_center(canvas, message, WIDTH // 2, HEIGHT - 50, 0.7, PROBLEM_RED, 2)
    draw_button(canvas, button_text, button_enabled)
    draw_controls(canvas, "C - Calibrate     D - Developer     Q - Quit")
    return canvas


def draw_skeleton(frame, landmarks):
    """Developer mode: draw the upper-body landmarks onto the camera frame."""
    h, w = frame.shape[:2]
    for a, b in CONNECTIONS:
        if landmarks[a].visibility > MIN_VISIBILITY and landmarks[b].visibility > MIN_VISIBILITY:
            cv2.line(frame, to_pixels(landmarks[a], w, h), to_pixels(landmarks[b], w, h),
                     WHITE, 2)
    for i in UPPER_BODY:
        if landmarks[i].visibility > MIN_VISIBILITY:
            color = (0, 200, 255) if i in SHOULDERS else (0, 255, 0)
            cv2.circle(frame, to_pixels(landmarks[i], w, h), 5, color, -1)


# ---------------------------------------------------------------------------
# Side panels
# ---------------------------------------------------------------------------
def draw_feature_cards(canvas, flags):
    """Left column: one card per feature. flags[name] = True/False/None."""
    y = VIDEO_Y
    for title, name, problem_text in CARDS:
        flag = flags.get(name)
        if flag is None:
            color, status = GREY, "Not visible"
        elif flag:
            color, status = PROBLEM_RED, problem_text
        else:
            color, status = OK_GREEN, "OK"
        card(canvas, LEFT_X, y, SIDE_W, 95)
        cv2.rectangle(canvas, (LEFT_X, y), (LEFT_X + 8, y + 95), color, -1)  # color strip
        text_left(canvas, title, LEFT_X + 25, y + 40, 0.8, ACCENT, 2)
        text_left(canvas, status, LEFT_X + 25, y + 75, 0.65, color, 1)
        y += 95 + 10


def draw_stats(canvas, elapsed_seconds, good_percent, alerts):
    """Left column, at the bottom: session stats."""
    mins, secs = divmod(int(elapsed_seconds), 60)
    lines = [f"Session  {mins:02d}:{secs:02d}",
             f"Good posture  {good_percent:.0f}%",
             f"Alerts  {alerts}"]
    card_h = 30 + 28 * len(lines)
    y = HEIGHT - 20 - card_h
    card(canvas, LEFT_X, y, SIDE_W, card_h)
    for i, line in enumerate(lines):
        text_left(canvas, line, LEFT_X + 20, y + 32 + 28 * i, 0.6, DARK, 1)


def draw_dev_panel(canvas, fps, values, straight,
                   rules=None, recording=None, show_keys=False):
    """Right column: developer info (toggle with D).

    values:    live (smoothed) feature values; missing ones show as '--'
    straight:  the straight baseline, or None before calibrating
    rules:     the rules' list of problems, or None to leave it out
    recording: (clip name, frame count) while recording a clip, else None
    """
    lines = [(f"FPS: {fps:.0f}", DARK), ("", DARK)]
    for name in FEATURE_NAMES:
        lines.append((name, DARK))
        lines.append((f"  now {number(values.get(name))}"
                      f"  straight {number(straight[name] if straight else None)}", DARK))
    if rules is not None:
        lines += [("", DARK), ("Rules: " + (", ".join(rules) if rules else "good"), DARK)]
    if recording:
        clip_name, frames = recording
        lines += [("", DARK), (f"REC {clip_name}", PROBLEM_RED), (f"{frames} frames", PROBLEM_RED)]
    elif show_keys:
        lines += [("", DARK), ("Not recording", DARK)]
    if show_keys:
        lines += [("", DARK), ("G - record good", DARK), ("B - record bad", DARK),
                  ("N - stop", DARK)]

    card(canvas, RIGHT_X, VIDEO_Y, SIDE_W, HEIGHT - 2 * VIDEO_Y)
    text_left(canvas, "DEVELOPER", RIGHT_X + 15, VIDEO_Y + 32, 0.7, ACCENT, 2)
    y = VIDEO_Y + 62
    for text, color in lines:
        text_left(canvas, text, RIGHT_X + 15, y, 0.45, color, 1)
        y += 21
