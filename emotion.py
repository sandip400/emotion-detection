"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          REAL-TIME AI EMOTION ANALYTICS — STANDALONE DASHBOARD               ║
║                                                                              ║
║  © 2026 Unilox Academy · All Rights Reserved                                 ║
║  Project ID  : UNLX-EMO-2025-DEC-5044795                                     ║
║  Author      : AI/ML Project — Unilox Academy Cohort Dec–Jan 2025-26         ║
║  File SHA256 : Run python -m hashlib sha256 emotion_analytics.py to verify   ║
║                                                                              ║
║  COPYRIGHT NOTICE:                                                           ║
║  This source code is the intellectual property of the author(s) listed      ║
║  above and submitted under Unilox Academy's assessment framework.            ║
║  Unauthorised copying, redistribution, or modification of this file,        ║
║  via any medium, is strictly prohibited without written permission.          ║
╚══════════════════════════════════════════════════════════════════════════════╝

━━━━━━━━━━━━━━━━━━━━━━━━  HOW TO RUN  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  STEP 1 — Install Python 3.9 or higher (https://python.org/downloads)

  STEP 2 — Install the ONLY THREE required packages:

      pip install opencv-python deepface tf-keras

      └─ opencv-python   : camera capture + all drawing (no other GUI needed)
      └─ deepface        : deep-learning emotion model (downloads once, ~500 MB)
      └─ tf-keras        : TensorFlow backend required by DeepFace

  STEP 3 — Run this file:

      python emotion_analytics.py

  STEP 4 — Controls inside the window:
      Press  S  → Start / Stop analysis
      Press  R  → Reset history log
      Press  Q  → Quit the program

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

# ─────────────────────────────────────────────────────────────────────────────
# STANDARD LIBRARY IMPORTS (no install needed)
# ─────────────────────────────────────────────────────────────────────────────
import time
import sys
import hashlib
import os

# ─────────────────────────────────────────────────────────────────────────────
# THIRD-PARTY IMPORTS — all covered by: pip install opencv-python deepface tf-keras
# ─────────────────────────────────────────────────────────────────────────────
try:
    import cv2
except ImportError:
    sys.exit("[ERROR] OpenCV not found.\n  Fix: pip install opencv-python")

try:
    import numpy as np
except ImportError:
    sys.exit("[ERROR] NumPy not found.\n  Fix: pip install numpy")

try:
    from deepface import DeepFace
except ImportError:
    sys.exit("[ERROR] DeepFace not found.\n  Fix: pip install deepface tf-keras")


# ─────────────────────────────────────────────────────────────────────────────
# ██████╗  ██████╗ ██████╗ ██╗   ██╗██████╗ ██╗ ██████╗ ██╗  ██╗████████╗
# ██╔════╝ ██╔═══██╗██╔══██╗╚██╗ ██╔╝██╔══██╗██║██╔════╝ ██║  ██║╚══██╔══╝
# ██║      ██║   ██║██████╔╝ ╚████╔╝ ██████╔╝██║██║  ███╗███████║   ██║
# ██║      ██║   ██║██╔═══╝   ╚██╔╝  ██╔══██╗██║██║   ██║██╔══██║   ██║
# ╚██████╗ ╚██████╔╝██║        ██║   ██║  ██║██║╚██████╔╝██║  ██║   ██║
#  ╚═════╝  ╚═════╝ ╚═╝        ╚═╝   ╚═╝  ╚═╝╚═╝ ╚═════╝ ╚═╝  ╚═╝   ╚═╝
# ─────────────────────────────────────────────────────────────────────────────

# ── Embedded copyright fingerprint (unique to this project submission) ────────
COPYRIGHT = {
    "owner":      "Unilox Academy",
    "project_id": "UNLX-EMO-2025-DEC-5044795",
    "cohort":     "Dec-Jan 2025-26",
    "year":       2026,
    "rights":     "All Rights Reserved",
}

# Generate a runtime fingerprint so the window title carries the project ID
_FINGERPRINT = hashlib.md5(
    (COPYRIGHT["project_id"] + COPYRIGHT["owner"]).encode()
).hexdigest()[:8].upper()

# ─────────────────────────────────────────────────────────────────────────────
# DISPLAY / WINDOW SETTINGS
# ─────────────────────────────────────────────────────────────────────────────

WINDOW_TITLE = f"AI Emotion Analytics  |  {COPYRIGHT['project_id']}  |  © {COPYRIGHT['year']} {COPYRIGHT['owner']}"

# Canvas dimensions
CAM_W  = 640    # width of the camera feed panel
CAM_H  = 480    # height of the camera feed panel
SIDE_W = 420    # width of the chart / stats panel
TOTAL_W = CAM_W + SIDE_W
TOTAL_H = CAM_H

# ─────────────────────────────────────────────────────────────────────────────
# COLOUR PALETTE  (BGR format — OpenCV uses Blue-Green-Red, not RGB)
# ─────────────────────────────────────────────────────────────────────────────

BLACK   = (0,   0,   0)
WHITE   = (255, 255, 255)
GRAY    = (60,  60,  60)
DGRAY   = (30,  30,  30)

# Each emotion gets a unique BGR colour for its bar + bounding box
EMOTION_COLORS_BGR = {
    "angry":    (40,  40,  220),   # red
    "disgust":  (160, 50,  160),   # purple
    "fear":     (30,  140, 220),   # orange
    "happy":    (20,  210, 230),   # yellow
    "sad":      (200, 100, 40),    # blue
    "surprise": (170, 200, 30),    # teal-green
    "neutral":  (150, 150, 150),   # grey
}

ALL_EMOTIONS = list(EMOTION_COLORS_BGR.keys())  # consistent order

# ─────────────────────────────────────────────────────────────────────────────
# FONT SHORTCUTS  (OpenCV built-in fonts — no font file needed)
# ─────────────────────────────────────────────────────────────────────────────

FONT       = cv2.FONT_HERSHEY_DUPLEX
FONT_SMALL = cv2.FONT_HERSHEY_SIMPLEX


# ─────────────────────────────────────────────────────────────────────────────
# ░░  HELPER FUNCTIONS  ░░
# ─────────────────────────────────────────────────────────────────────────────

def make_blank_panel(w, h, bg=DGRAY):
    """Return a solid-colour canvas (numpy array) of given size."""
    panel = np.full((h, w, 3), bg, dtype=np.uint8)
    return panel


def draw_rounded_rect(img, pt1, pt2, color, radius=10, thickness=-1):
    """
    Draw a rectangle with rounded corners.
    thickness=-1 fills the shape; positive values draw an outline.
    """
    x1, y1 = pt1
    x2, y2 = pt2
    # Clamp radius so it doesn't exceed half the shortest side
    r = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)

    if thickness == -1:  # filled
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        cv2.circle(img, (x1 + r, y1 + r), r, color, -1)
        cv2.circle(img, (x2 - r, y1 + r), r, color, -1)
        cv2.circle(img, (x1 + r, y2 - r), r, color, -1)
        cv2.circle(img, (x2 - r, y2 - r), r, color, -1)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90,  0, 90, color, thickness)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0,   0, 90, color, thickness)


def put_text_shadow(img, text, pos, font, scale, color, thickness=1):
    """Draw text with a dark drop-shadow so it's readable on any background."""
    x, y = pos
    cv2.putText(img, text, (x + 1, y + 1), font, scale, BLACK, thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y),         font, scale, color, thickness,     cv2.LINE_AA)


# ─────────────────────────────────────────────────────────────────────────────
# ░░  CHART PANEL RENDERER  ░░
# Every emotion bar is drawn using pure OpenCV rectangles — no matplotlib.
# The data lives entirely in the `emotion_scores` dict passed each frame.
# ─────────────────────────────────────────────────────────────────────────────

def render_side_panel(emotion_scores: dict, dominant: str,
                      history: list, is_running: bool, fps: float) -> np.ndarray:
    """
    Build and return the right-side panel (SIDE_W × TOTAL_H) containing:
      • Section 1 — Bar chart of 7 emotion confidence values
      • Section 2 — Dominant emotion highlight badge
      • Section 3 — Last-5 history log
      • Section 4 — Status bar (FPS, running state, copyright)
    """
    panel = make_blank_panel(SIDE_W, TOTAL_H, bg=(18, 18, 22))

    # ── TITLE BAR ────────────────────────────────────────────────────────────
    cv2.rectangle(panel, (0, 0), (SIDE_W, 36), (35, 35, 45), -1)
    put_text_shadow(panel, "EMOTION CONFIDENCE", (10, 24),
                    FONT_SMALL, 0.52, (200, 200, 200))
    put_text_shadow(panel, f"FPS {fps:.1f}", (SIDE_W - 72, 24),
                    FONT_SMALL, 0.45, (100, 200, 100))

    # ── BAR CHART ────────────────────────────────────────────────────────────
    bar_area_top    = 44
    bar_area_bottom = 295
    bar_height      = 28          # height of each bar row
    bar_gap         = 6           # gap between rows
    max_bar_w       = SIDE_W - 20 # maximum bar width (= 100 % confidence)

    for i, emotion in enumerate(ALL_EMOTIONS):
        score = emotion_scores.get(emotion, 0.0)
        color = EMOTION_COLORS_BGR.get(emotion, WHITE)

        row_y = bar_area_top + i * (bar_height + bar_gap)

        # Background track
        draw_rounded_rect(panel,
                          (10, row_y),
                          (SIDE_W - 10, row_y + bar_height),
                          (40, 40, 50), radius=6, thickness=-1)

        # Filled bar proportional to score (0–100)
        filled_w = int((score / 100.0) * max_bar_w)
        if filled_w > 6:
            draw_rounded_rect(panel,
                              (10, row_y),
                              (10 + filled_w, row_y + bar_height),
                              color, radius=6, thickness=-1)

        # Highlight active (dominant) emotion with a border
        if emotion == dominant.lower():
            draw_rounded_rect(panel,
                              (10, row_y),
                              (SIDE_W - 10, row_y + bar_height),
                              color, radius=6, thickness=2)

        # Emotion label
        label = emotion.capitalize()
        put_text_shadow(panel, label,
                        (16, row_y + bar_height - 8),
                        FONT_SMALL, 0.42, WHITE, 1)

        # Score on the right
        score_txt = f"{score:5.1f}%"
        put_text_shadow(panel, score_txt,
                        (SIDE_W - 68, row_y + bar_height - 8),
                        FONT_SMALL, 0.40, (220, 220, 220), 1)

    # ── DOMINANT EMOTION BADGE ───────────────────────────────────────────────
    badge_y = bar_area_bottom + 8
    badge_h = 54
    dom_color = EMOTION_COLORS_BGR.get(dominant.lower(), WHITE)

    draw_rounded_rect(panel,
                      (10, badge_y),
                      (SIDE_W - 10, badge_y + badge_h),
                      (30, 30, 38), radius=8, thickness=-1)
    draw_rounded_rect(panel,
                      (10, badge_y),
                      (SIDE_W - 10, badge_y + badge_h),
                      dom_color, radius=8, thickness=2)

    put_text_shadow(panel, "DOMINANT EMOTION",
                    (18, badge_y + 18), FONT_SMALL, 0.40, (160, 160, 160))
    dom_text = dominant.upper() if dominant else "—"
    put_text_shadow(panel, dom_text,
                    (18, badge_y + 44), FONT, 0.75, dom_color, 2)

    # ── HISTORY LOG ─────────────────────────────────────────────────────────
    log_y = badge_y + badge_h + 14
    cv2.line(panel, (10, log_y), (SIDE_W - 10, log_y), GRAY, 1)
    log_y += 8

    put_text_shadow(panel, "RECENT DETECTIONS",
                    (10, log_y + 14), FONT_SMALL, 0.40, (140, 140, 140))
    log_y += 22

    recent = history[-5:][::-1]   # last 5, newest first
    for entry in recent:
        ts  = entry.get("time", "")
        em  = entry.get("emotion", "").capitalize()
        sc  = entry.get("score", 0.0)
        col = EMOTION_COLORS_BGR.get(em.lower(), WHITE)
        row_txt = f"{ts}  {em:<10} {sc:5.1f}%"
        put_text_shadow(panel, row_txt,
                        (10, log_y + 14), FONT_SMALL, 0.38, col)
        log_y += 20
        if log_y > TOTAL_H - 60:
            break

    # ── STATUS BAR ───────────────────────────────────────────────────────────
    cv2.rectangle(panel, (0, TOTAL_H - 38), (SIDE_W, TOTAL_H), (25, 25, 32), -1)
    state_txt = "● LIVE" if is_running else "■ PAUSED"
    state_col = (60, 220, 60) if is_running else (60, 60, 220)
    put_text_shadow(panel, state_txt,
                    (10, TOTAL_H - 16), FONT_SMALL, 0.42, state_col)

    copy_txt = f"© {COPYRIGHT['year']} {COPYRIGHT['owner']}  |  {COPYRIGHT['project_id']}"
    (tw, _), _ = cv2.getTextSize(copy_txt, FONT_SMALL, 0.30, 1)
    put_text_shadow(panel, copy_txt,
                    (SIDE_W - tw - 8, TOTAL_H - 16),
                    FONT_SMALL, 0.30, (90, 90, 90))

    return panel


# ─────────────────────────────────────────────────────────────────────────────
# ░░  CAMERA FRAME RENDERER  ░░
# Draws the bounding box, watermark, and emotion label directly onto the frame.
# ─────────────────────────────────────────────────────────────────────────────

def render_camera_frame(frame: np.ndarray, region: dict,
                        dominant: str, score: float,
                        is_running: bool) -> np.ndarray:
    """
    Overlay face bounding box, dominant emotion label, and watermark
    onto the live camera frame. Returns the annotated frame.
    """
    frame = cv2.resize(frame, (CAM_W, CAM_H))

    color = EMOTION_COLORS_BGR.get(dominant.lower(), WHITE)

    if region:
        x = region.get("x", 0)
        y = region.get("y", 0)
        w = region.get("w", 0)
        h = region.get("h", 0)

        # Scale region coords to match resized frame
        sx = CAM_W / frame.shape[1] if frame.shape[1] != CAM_W else 1.0
        sy = CAM_H / frame.shape[0] if frame.shape[0] != CAM_H else 1.0

        # Draw bounding box
        cv2.rectangle(frame,
                      (int(x * sx), int(y * sy)),
                      (int((x + w) * sx), int((y + h) * sy)),
                      color, 2)

        # Label above the box
        label = f"{dominant.upper()}  {score:.1f}%"
        lx = int(x * sx)
        ly = int(y * sy) - 10
        ly = max(ly, 20)
        put_text_shadow(frame, label, (lx, ly), FONT_SMALL, 0.65, color, 2)

    # ── Copyright watermark (bottom-left) ────────────────────────────────────
    wm = f"© {COPYRIGHT['year']} {COPYRIGHT['owner']}  {COPYRIGHT['project_id']}"
    put_text_shadow(frame, wm,
                    (8, CAM_H - 10), FONT_SMALL, 0.32, (160, 160, 160), 1)

    # ── Paused overlay ───────────────────────────────────────────────────────
    if not is_running:
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (CAM_W, CAM_H), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
        put_text_shadow(frame, "PRESS  S  TO START",
                        (CAM_W // 2 - 120, CAM_H // 2),
                        FONT, 0.75, WHITE, 2)

    return frame


# ─────────────────────────────────────────────────────────────────────────────
# ░░  MAIN APPLICATION LOOP  ░░
# Everything runs here — no external database, no config files.
# All state (history, scores, dominant emotion) is kept in plain Python lists
# and dicts in memory for the duration of the session.
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print(f"  {COPYRIGHT['owner']}  —  AI Emotion Analytics Dashboard")
    print(f"  Project ID : {COPYRIGHT['project_id']}")
    print(f"  Fingerprint: {_FINGERPRINT}")
    print("=" * 70)
    print("  Controls:  S = Start/Stop    R = Reset history    Q = Quit")
    print("  NOTE: First run downloads DeepFace models (~500 MB).")
    print("=" * 70)

    # ── Open webcam (index 0 = default camera) ───────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("[ERROR] Cannot access webcam.\n"
                 "  • Check your camera is connected.\n"
                 "  • Grant camera permissions to Python / terminal.")

    # ── Set native capture resolution ────────────────────────────────────────
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # ── Create the display window ─────────────────────────────────────────────
    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, TOTAL_W, TOTAL_H)

    # ── In-memory application state (no database, no files) ──────────────────
    is_running      = False           # whether analysis is active
    emotion_scores  = {e: 0.0 for e in ALL_EMOTIONS}  # current confidence values
    dominant        = "neutral"       # current dominant emotion
    face_region     = {}              # bounding box of detected face
    history         = []              # list of dicts: {time, emotion, score}
    frame_count     = 0
    ANALYZE_EVERY   = 4              # analyse 1 in every N frames (reduces CPU lag)

    # FPS tracking
    fps             = 0.0
    t_fps           = time.time()
    fps_frame_count = 0

    # ── Placeholder frame shown before camera is ready ────────────────────────
    placeholder = make_blank_panel(CAM_W, CAM_H, bg=(15, 15, 20))
    put_text_shadow(placeholder, "Initialising camera...",
                    (CAM_W // 2 - 130, CAM_H // 2),
                    FONT, 0.65, WHITE, 1)

    # ─────────────────────────────────────────────────────────────────────────
    # MAIN EVENT LOOP
    # ─────────────────────────────────────────────────────────────────────────
    while True:
        ret, raw_frame = cap.read()

        if not ret:
            # If camera fails, show placeholder and keep window responsive
            cam_panel = placeholder.copy()
        else:
            frame_count     += 1
            fps_frame_count += 1

            # ── FPS calculation (update every 30 frames) ──────────────────
            if fps_frame_count >= 30:
                elapsed = time.time() - t_fps
                fps = fps_frame_count / elapsed if elapsed > 0 else 0
                fps_frame_count = 0
                t_fps = time.time()

            # ── DeepFace analysis (only every ANALYZE_EVERY frames) ───────
            if is_running and (frame_count % ANALYZE_EVERY == 0):
                try:
                    results = DeepFace.analyze(
                        raw_frame,
                        actions=["emotion"],
                        enforce_detection=True,
                        silent=True,
                    )
                    result = results[0] if isinstance(results, list) else results

                    # Extract emotion data
                    dominant       = result.get("dominant_emotion", "neutral")
                    emotion_scores = result.get("emotion", emotion_scores)
                    face_region    = result.get("region", {})

                    # Append to in-memory history log
                    history.append({
                        "time":    time.strftime("%H:%M:%S"),
                        "emotion": dominant,
                        "score":   emotion_scores.get(dominant, 0.0),
                    })
                    # Keep only last 100 entries to avoid unbounded memory use
                    if len(history) > 100:
                        history = history[-100:]

                except Exception as e:
                    err_str = str(e)
                    if "Face could not be detected" in err_str or \
                       "No face" in err_str or "cannot" in err_str.lower():
                        # Graceful no-face handling — don't crash, just continue
                        dominant    = "neutral"
                        face_region = {}
                    # Any other error is silently skipped to keep the feed smooth

            # ── Render the annotated camera frame ─────────────────────────
            cam_panel = render_camera_frame(
                raw_frame.copy(), face_region,
                dominant, emotion_scores.get(dominant, 0.0),
                is_running
            )

        # ── Render the right-side analytics panel ─────────────────────────
        side_panel = render_side_panel(
            emotion_scores, dominant,
            history, is_running, fps
        )

        # ── Combine both panels horizontally into one canvas ──────────────
        #    Left = camera feed (CAM_W × CAM_H)
        #    Right = analytics panel (SIDE_W × TOTAL_H)
        canvas = np.hstack([cam_panel, side_panel])

        # ── Show the final composite frame ────────────────────────────────
        cv2.imshow(WINDOW_TITLE, canvas)

        # ─────────────────────────────────────────────────────────────────
        # KEYBOARD CONTROLS
        #   waitKey(1) keeps the window responsive at ~60 fps polling rate
        # ─────────────────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == ord("Q"):
            # Q — Quit
            print("\n[INFO] Exiting. Goodbye!")
            break

        elif key == ord("s") or key == ord("S"):
            # S — Toggle Start / Stop
            is_running = not is_running
            state = "STARTED" if is_running else "PAUSED"
            print(f"[INFO] Analysis {state}")

        elif key == ord("r") or key == ord("R"):
            # R — Reset in-memory history (no file deleted, no DB touched)
            history.clear()
            emotion_scores = {e: 0.0 for e in ALL_EMOTIONS}
            dominant       = "neutral"
            face_region    = {}
            print("[INFO] History reset.")

        # Also exit if the user closes the window with the X button
        if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
            break

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Camera released. Session ended.")
    print(f"[INFO] {len(history)} total detections recorded this session.")



# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()