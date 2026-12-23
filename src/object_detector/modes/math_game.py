import random
import time

import numpy as np
import streamlit as st
from mediapipe.tasks.python import vision

from object_detector.detectors import detect_hands_and_fingers

DIFFICULTY_LEVELS: list[str] = ["Easy", "Medium", "Hard"]


def _new_question(difficulty: str = "Easy") -> tuple[str, int]:
    """Generate a random math expression whose answer fits on 0 to 10 fingers."""
    if difficulty == "Easy":
        target = random.randint(1, 10)
        a = random.randint(0, target)
        b = target - a
        return f"{a} + {b}", target

    if difficulty == "Medium":
        op = random.choice(["+", "-"])
        if op == "+":
            target = random.randint(1, 10)
            a = random.randint(0, target)
            b = target - a
            return f"{a} + {b}", target
        a = random.randint(2, 10)
        b = random.randint(1, a)
        return f"{a} - {b}", a - b

    # Hard: additions, subtractions, and small multiplications (result <= 10)
    op = random.choice(["+", "-", "×"])
    if op == "+":
        target = random.randint(2, 10)
        a = random.randint(1, target - 1)
        b = target - a
        return f"{a} + {b}", target
    if op == "-":
        a = random.randint(3, 10)
        b = random.randint(1, a)
        return f"{a} - {b}", a - b

    pairs = [
        (a, b)
        for a in range(1, 6)
        for b in range(1, 11)
        if a * b <= 10
    ]
    a, b = random.choice(pairs)
    return f"{a} × {b}", a * b


def init_math_game_state(difficulty: str = "Easy") -> None:
    """Initialize or reset session state variables for the math game."""
    if "math_difficulty" not in st.session_state:
        st.session_state.math_difficulty = difficulty
    if (
        "math_question" not in st.session_state
        or st.session_state.math_difficulty != difficulty
    ):
        st.session_state.math_difficulty = difficulty
        st.session_state.math_question = _new_question(difficulty)
        st.session_state.math_correct_since = None
    if "math_score" not in st.session_state:
        st.session_state.math_score = 0
    if "math_correct_since" not in st.session_state:
        st.session_state.math_correct_since = None
    if "math_last_correct_until" not in st.session_state:
        st.session_state.math_last_correct_until = 0.0
    if "math_last_answer_text" not in st.session_state:
        st.session_state.math_last_answer_text = ""


def process_math_game_frame(
    frame_rgb: np.ndarray,
    hand_detector: vision.HandLandmarker,
    timestamp_ms: int,
    difficulty: str = "Easy",
) -> dict[str, object]:
    """Detect fingers and check if they match the current math challenge answer."""
    init_math_game_state(difficulty)
    expr, target = st.session_state.math_question

    annotated_rgb, total_fingers = detect_hands_and_fingers(
        frame_rgb,
        frame_rgb.copy(),
        hand_detector,
        timestamp_ms,
    )

    now = time.monotonic()
    feedback = ""
    is_correct = False

    if total_fingers == target:
        if st.session_state.math_correct_since is None:
            st.session_state.math_correct_since = now
        elapsed = now - st.session_state.math_correct_since
        if elapsed >= 0.8:
            st.session_state.math_score += 1
            st.session_state.math_last_answer_text = f"{expr} = {target}"
            st.session_state.math_last_correct_until = now + 2.0
            st.session_state.math_question = _new_question(difficulty)
            st.session_state.math_correct_since = None
            expr, target = st.session_state.math_question
            is_correct = True
            feedback = "Correct !"
        else:
            remaining = max(0.0, 0.8 - elapsed)
            feedback = f"Maintiens {target} doigts... {remaining:.1f}s"
    else:
        st.session_state.math_correct_since = None
        if now < st.session_state.math_last_correct_until:
            is_correct = True
            feedback = f"Correct ! ({st.session_state.math_last_answer_text})"

    return {
        "frame": annotated_rgb,
        "fingers": total_fingers,
        "question": f"{expr} = ?",
        "score": st.session_state.math_score,
        "feedback": feedback,
        "is_correct": is_correct,
    }
