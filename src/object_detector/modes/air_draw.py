import cv2
import numpy as np
import streamlit as st
from mediapipe.tasks.python import vision

from object_detector.detectors import get_index_finger_tip

COLOR_MAP: dict[str, tuple[int, int, int]] = {
    "Green": (0, 255, 0),
    "Red": (255, 0, 0),
    "Blue": (0, 128, 255),
    "Yellow": (255, 255, 0),
    "White": (255, 255, 255),
}


def render_air_draw_controls() -> tuple[tuple[int, int, int], int, bool]:
    """Render sidebar controls for Air Draw mode."""
    color_name = st.selectbox("Brush color", list(COLOR_MAP.keys()), index=0)
    thickness = st.slider("Brush thickness", min_value=2, max_value=14, value=5)
    clear_canvas = st.button("Clear canvas")
    return COLOR_MAP[color_name], thickness, clear_canvas


def process_air_draw_frame(
    frame_rgb: np.ndarray,
    hand_detector: vision.HandLandmarker,
    timestamp_ms: int,
    brush_color: tuple[int, int, int],
    thickness: int,
    clear_canvas: bool,
) -> tuple[np.ndarray, str]:
    """Track index finger and draw smooth strokes on a persistent canvas."""
    if (
        "draw_canvas" not in st.session_state
        or st.session_state.draw_canvas.shape != frame_rgb.shape
        or clear_canvas
    ):
        st.session_state.draw_canvas = np.zeros_like(frame_rgb)
        st.session_state.prev_draw_point = None

    tip = get_index_finger_tip(frame_rgb, hand_detector, timestamp_ms)
    prev = st.session_state.get("prev_draw_point")

    if tip is not None:
        if prev is not None:
            cv2.line(
                st.session_state.draw_canvas,
                prev,
                tip,
                brush_color,
                thickness,
            )
        st.session_state.prev_draw_point = tip
        cv2.circle(frame_rgb, tip, thickness + 2, brush_color, -1)
        status = f"Drawing at ({tip[0]}, {tip[1]})"
    else:
        st.session_state.prev_draw_point = None
        status = "Show your index finger to draw."

    # Blend the drawing canvas onto the live webcam frame
    output = cv2.addWeighted(frame_rgb, 1.0, st.session_state.draw_canvas, 0.9, 0)
    return output, status