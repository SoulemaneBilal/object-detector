import random
import time

import numpy as np
import streamlit as st
from mediapipe.tasks.python import vision

from object_detector.detectors import detect_hands_and_fingers


def _new_question() -> tuple[int, int]:
    """Generate a random addition whose sum is between 1 and 10."""
    target = random.randint(1, 10)
    a = random.randint(0, target)
    b = target - a
    return a, b


def init_math_game_state() -> None:
    """Initialize session state variables for the math game."""
    if "math_question" not in st.session_state:
        st.session_state.math_question = _new_question()
    if "math_score" not in st.session_state:
        st.session_state.math_score = 0
    if "math_correct_since" not in st.session_state:
        st.session_state.math_correct_since = None


def process_math_game_frame(
    frame_rgb: np.ndarray,
    hand_detector: vision.HandLandmarker,
    timestamp_ms: int,
) -> tuple[np.ndarray, int, str, bool]:
    """Detect fingers and check if they match the current math challenge answer."""
    init_math_game_state()
    a, b = st.session_state.math_question
    target = a + b

    annotated_rgb, total_fingers = detect_hands_and_fingers(
        frame_rgb,
        frame_rgb.copy(),
        hand_detector,
        timestamp_ms,
    )

    now = time.monotonic()
    is_correct = False
    if total_fingers == target:
        if st.session_state.math_correct_since is None:
            st.session_state.math_correct_since = now
        elapsed = now - st.session_state.math_correct_since
        if elapsed >= 0.8:
            st.session_state.math_score += 1
            st.session_state.math_question = _new_question()
            st.session_state.math_correct_since = None
            status = f"Bravo ! {a} + {b} = {target}"
            is_correct = True
        else:
            status = f"Hold {target} fingers... {max(0.0, 0.8 - elapsed):.1f}s"
    else:
        st.session_state.math_correct_since = None
        status = f"Question: **{a} + {b} = ?** (you show {total_fingers})"

    return annotated_rgb, total_fingers, status, is_correct
