"""
Real-Time AI Emotion Analytics Dashboard
Tech Stack: Streamlit | OpenCV | DeepFace | Pandas
Author: Unilox Academy Project
Deadline: 18 March 2026
"""

import streamlit as st
import cv2
import pandas as pd
import numpy as np
from deepface import DeepFace
import time

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Emotion Analytics Dashboard",
    page_icon="🧠",
    layout="wide",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
    <style>
        .main { background-color: #0e1117; }
        .stMetric { background-color: #1c1f26; border-radius: 10px; padding: 10px; }
        .title-text { font-size: 2.2rem; font-weight: 800; color: #00d4ff; }
        .sub-text  { font-size: 1rem; color: #aaaaaa; }
    </style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown('<p class="title-text">🧠 Real-Time AI Emotion Analytics</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-text">Powered by DeepFace · OpenCV · Streamlit</p>', unsafe_allow_html=True)
st.divider()

# ─────────────────────────────────────────────
# SIDEBAR CONTROLS
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Controls")
    analyze_every_n = st.slider(
        "Analyze every N frames (reduce lag)",
        min_value=1, max_value=10, value=3,
        help="Higher value = faster but less frequent analysis"
    )
    show_confidence = st.checkbox("Show confidence bar chart", value=True)
    show_history    = st.checkbox("Show emotion history log",  value=True)
    st.divider()
    st.info("💡 Tip: Good lighting improves accuracy significantly.")

# ─────────────────────────────────────────────
# LAYOUT: Video | Chart
# ─────────────────────────────────────────────
col_video, col_chart = st.columns([1.2, 1])

with col_video:
    st.subheader("📷 Live Camera Feed")
    video_placeholder = st.empty()
    dominant_placeholder = st.empty()

with col_chart:
    st.subheader("📊 Emotion Confidence Levels")
    chart_placeholder = st.empty()

# ─────────────────────────────────────────────
# EMOTION HISTORY TABLE
# ─────────────────────────────────────────────
if show_history:
    st.divider()
    st.subheader("📋 Emotion History Log")
    history_placeholder = st.empty()

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
if "running"       not in st.session_state: st.session_state.running       = False
if "history"       not in st.session_state: st.session_state.history       = []
if "last_emotions" not in st.session_state: st.session_state.last_emotions = {}

# ─────────────────────────────────────────────
# START / STOP BUTTONS
# ─────────────────────────────────────────────
btn_col1, btn_col2, _ = st.columns([1, 1, 4])
with btn_col1:
    if st.button("▶️ Start", use_container_width=True, type="primary"):
        st.session_state.running = True
with btn_col2:
    if st.button("⏹️ Stop", use_container_width=True):
        st.session_state.running = False

# ─────────────────────────────────────────────
# EMOTION COLORS (for the bar chart)
# ─────────────────────────────────────────────
EMOTION_COLORS = {
    "angry":    "#e74c3c",
    "disgust":  "#8e44ad",
    "fear":     "#e67e22",
    "happy":    "#f1c40f",
    "sad":      "#3498db",
    "surprise": "#1abc9c",
    "neutral":  "#95a5a6",
}

ALL_EMOTIONS = list(EMOTION_COLORS.keys())

# ─────────────────────────────────────────────
# HELPER: Draw bounding box + label on frame
# ─────────────────────────────────────────────
def draw_face_box(frame, region, dominant_emotion, score):
    """Draw a coloured bounding box and emotion label on the frame."""
    x, y, w, h = region.get("x", 0), region.get("y", 0), \
                 region.get("w", 0), region.get("h", 0)

    color_hex = EMOTION_COLORS.get(dominant_emotion.lower(), "#ffffff")
    # Convert hex → BGR
    color_hex = color_hex.lstrip("#")
    r, g, b   = tuple(int(color_hex[i:i+2], 16) for i in (0, 2, 4))
    bgr_color = (b, g, r)

    cv2.rectangle(frame, (x, y), (x + w, y + h), bgr_color, 2)

    label = f"{dominant_emotion.upper()}  {score:.1f}%"
    label_y = y - 10 if y - 10 > 10 else y + h + 20
    cv2.putText(
        frame, label, (x, label_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.75, bgr_color, 2, cv2.LINE_AA
    )
    return frame

# ─────────────────────────────────────────────
# HELPER: Render emotion bar chart with Pandas
# ─────────────────────────────────────────────
def render_chart(emotion_scores: dict):
    """Render a horizontal bar chart from emotion score dict."""
    df = pd.DataFrame(
        {"Emotion": list(emotion_scores.keys()),
         "Confidence (%)": list(emotion_scores.values())}
    ).sort_values("Confidence (%)", ascending=True)
    chart_placeholder.bar_chart(
        df.set_index("Emotion"),
        use_container_width=True,
        color="#00d4ff",
    )

# ─────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────
if st.session_state.running:
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("❌ Could not access the webcam. Please check your camera permissions.")
        st.session_state.running = False
    else:
        frame_count = 0

        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                st.warning("⚠️ Failed to read frame. Retrying...")
                time.sleep(0.1)
                continue

            frame_count += 1

            # ── Analyse every N frames to reduce CPU load ──
            if frame_count % analyze_every_n == 0:
                try:
                    results = DeepFace.analyze(
                        frame,
                        actions=["emotion"],
                        enforce_detection=True,   # raises if no face found
                        silent=True,
                    )

                    # DeepFace returns a list when multiple faces detected
                    result = results[0] if isinstance(results, list) else results

                    dominant_emotion = result["dominant_emotion"]
                    emotion_scores   = result["emotion"]          # dict of {emotion: score}
                    face_region      = result.get("region", {})

                    # Save for next frames (used while skipping)
                    st.session_state.last_emotions = emotion_scores

                    # Draw bounding box
                    score = emotion_scores.get(dominant_emotion, 0)
                    frame = draw_face_box(frame, face_region, dominant_emotion, score)

                    # Update dominant emotion label
                    dominant_placeholder.success(
                        f"Dominant Emotion: **{dominant_emotion.upper()}** — {score:.1f}% confidence"
                    )

                    # Update chart
                    if show_confidence:
                        render_chart(emotion_scores)

                    # Append to history log
                    st.session_state.history.append({
                        "Time":    time.strftime("%H:%M:%S"),
                        "Emotion": dominant_emotion.capitalize(),
                        "Confidence (%)": round(score, 2),
                    })
                    # Keep last 50 rows
                    if len(st.session_state.history) > 50:
                        st.session_state.history = st.session_state.history[-50:]

                    # Update history table
                    if show_history:
                        history_df = pd.DataFrame(
                            st.session_state.history[::-1]  # newest first
                        )
                        history_placeholder.dataframe(
                            history_df, use_container_width=True, hide_index=True
                        )

                except Exception as e:
                    err = str(e)
                    if "Face could not be detected" in err or "No face detected" in err:
                        dominant_placeholder.warning("⚠️ No face detected — adjust lighting or position.")
                    else:
                        dominant_placeholder.error(f"Analysis error: {err}")

                    # Still show last known chart
                    if show_confidence and st.session_state.last_emotions:
                        render_chart(st.session_state.last_emotions)

            # ── Convert BGR → RGB and display ──
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

        # ── Release camera on stop ──
        cap.release()
        st.info("📷 Camera released. Click ▶️ Start to begin again.")

else:
    video_placeholder.info("👆 Click **▶️ Start** to begin real-time emotion analysis.")

    # Show last chart if available
    if show_confidence and st.session_state.last_emotions:
        render_chart(st.session_state.last_emotions)

    if show_history and st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history[::-1])
        history_placeholder.dataframe(history_df, use_container_width=True, hide_index=True)
