import time

import cv2
import numpy as np
import streamlit as st
from mediapipe.tasks.python import vision
from ultralytics import YOLO

from object_detector.camera import open_webcam, save_capture
from object_detector.config import (
    CAPTURE_COOLDOWN_SECONDS,
    HOLD_TO_CAPTURE_SECONDS,
)
from object_detector.detectors import (
    create_hand_detector,
    create_yolo_model,
    detect_hands_and_fingers,
    run_object_detection,
)
from object_detector.modes.air_draw import (
    process_air_draw_frame,
    render_air_draw_controls,
)
from object_detector.modes.math_game import (
    DIFFICULTY_LEVELS,
    init_math_game_state,
    process_math_game_frame,
)

MODES: list[str] = [
    "Object Detection (YOLO)",
    "Finger Counting (MediaPipe)",
    "Air Draw (Index Finger)",
    "Math Game (Fingers)",
]


@st.cache_resource
def load_model() -> YOLO:
    """Load and cache the YOLO model across Streamlit reruns."""
    return create_yolo_model()


@st.cache_resource
def load_hand_detector() -> vision.HandLandmarker:
    """Load and cache the MediaPipe HandLandmarker across Streamlit reruns."""
    return create_hand_detector()


def next_timestamp_ms() -> int:
    """Return a strictly increasing timestamp in ms across Streamlit reruns."""
    now_ms = int(time.monotonic() * 1000)
    if now_ms <= st.session_state.last_timestamp_ms:
        now_ms = st.session_state.last_timestamp_ms + 1
    st.session_state.last_timestamp_ms = now_ms
    return now_ms


def main() -> None:
    """Main entry point for the multi-mode Computer Vision Streamlit app."""
    st.set_page_config(page_title="Computer Vision Playground", layout="wide")
    st.title("Computer Vision Playground")

    if "capture_count" not in st.session_state:
        st.session_state.capture_count = 0
    if "last_timestamp_ms" not in st.session_state:
        st.session_state.last_timestamp_ms = 0

    with st.sidebar:
        st.header("Choose a Mode")
        selected_mode = st.radio("Activity", MODES, index=0)

        video_width: int = st.slider(
            label="Webcam display width (px)",
            min_value=320,
            max_value=1000,
            value=640,
            step=40,
        )

        st.divider()
        st.header("Mode Settings")

        confidence = 0.5
        imgsz = 320
        enable_gesture_capture = False
        brush_color = (0, 255, 0)
        brush_thickness = 5
        clear_canvas = False
        math_difficulty = "Easy"

        if selected_mode == "Object Detection (YOLO)":
            confidence = st.slider("YOLO confidence threshold", 0.1, 0.9, 0.5, 0.05)
            imgsz = st.select_slider(
                "Inference size (smaller = faster on CPU)",
                options=[256, 320, 480, 640],
                value=320,
            )
        elif selected_mode == "Finger Counting (MediaPipe)":
            enable_gesture_capture = st.checkbox(
                "Gesture capture (hold 5 fingers)", value=True
            )
        elif selected_mode == "Air Draw (Index Finger)":
            brush_color, brush_thickness, clear_canvas = render_air_draw_controls()
        elif selected_mode == "Math Game (Fingers)":
            math_difficulty = st.selectbox("Difficulty", DIFFICULTY_LEVELS, index=0)
            init_math_game_state(math_difficulty)
            if st.button("Reset score"):
                st.session_state.math_score = 0

        st.divider()
        st.header("Live Metrics")
        col_a, col_b = st.columns(2)
        metric_a = col_a.empty()
        fps_placeholder = col_b.empty()
        status_placeholder = st.empty()
        extra_placeholder = st.empty()

    run_camera: bool = st.checkbox("Start Webcam", value=False)

    # Layout: camera on left + large math panel on right in Math Game mode
    if selected_mode == "Math Game (Fingers)":
        col_cam, col_math = st.columns([3, 2], gap="large")
        frame_placeholder = col_cam.empty()
        math_panel = col_math.container()
        math_question_placeholder = math_panel.empty()
        math_feedback_placeholder = math_panel.empty()
        math_score_placeholder = math_panel.empty()
        math_fingers_placeholder = math_panel.empty()
    else:
        frame_placeholder = st.empty()
        math_question_placeholder = None
        math_feedback_placeholder = None
        math_score_placeholder = None
        math_fingers_placeholder = None

    model = load_model() if selected_mode == "Object Detection (YOLO)" else None
    hand_detector = (
        load_hand_detector()
        if selected_mode != "Object Detection (YOLO)"
        else None
    )

    if run_camera:
        cap = open_webcam()
        if not cap.isOpened():
            st.error("Unable to access the webcam.")
            return

        prev_loop_time = time.monotonic()
        open_hand_since: float | None = None
        last_capture_time = 0.0

        try:
            while run_camera:
                success, frame_bgr = cap.read()
                if not success:
                    st.warning("Failed to grab frame from webcam.")
                    break

                frame_bgr = cv2.flip(frame_bgr, 1)
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                annotated_rgb = frame_rgb.copy()
                now = time.monotonic()

                if selected_mode == "Object Detection (YOLO)" and model is not None:
                    annotated_rgb, detected_labels = run_object_detection(
                        frame_bgr, model, confidence, imgsz=imgsz
                    )
                    metric_a.metric("Objects", len(detected_labels))
                    if detected_labels:
                        status_placeholder.success(
                            f"Detected: **{', '.join(detected_labels)}**"
                        )
                    else:
                        status_placeholder.info("No object detected.")
                    extra_placeholder.empty()

                elif (
                    selected_mode == "Finger Counting (MediaPipe)"
                    and hand_detector is not None
                ):
                    annotated_rgb, total_fingers = detect_hands_and_fingers(
                        frame_rgb,
                        annotated_rgb,
                        hand_detector,
                        next_timestamp_ms(),
                    )
                    metric_a.metric("Fingers", total_fingers)
                    status_placeholder.info(f"Raised fingers: **{total_fingers}**")

                    if enable_gesture_capture:
                        if total_fingers == 5:
                            if open_hand_since is None:
                                open_hand_since = now
                            elapsed_hold = now - open_hand_since
                            cooldown_ok = (
                                now - last_capture_time
                            ) >= CAPTURE_COOLDOWN_SECONDS
                            if elapsed_hold >= HOLD_TO_CAPTURE_SECONDS and cooldown_ok:
                                saved_path = save_capture(annotated_rgb)
                                st.session_state.capture_count += 1
                                last_capture_time = now
                                open_hand_since = None
                                extra_placeholder.success(f"Saved: `{saved_path.name}`")
                            elif cooldown_ok:
                                rem = max(0.0, HOLD_TO_CAPTURE_SECONDS - elapsed_hold)
                                extra_placeholder.warning(f"Hold 5 fingers... {rem:.1f}s")
                        else:
                            open_hand_since = None
                            if (now - last_capture_time) >= 2.0:
                                extra_placeholder.info(
                                    f"Captures: {st.session_state.capture_count} (5 fingers to save)"
                                )
                    else:
                        extra_placeholder.empty()

                elif (
                    selected_mode == "Air Draw (Index Finger)"
                    and hand_detector is not None
                ):
                    annotated_rgb, draw_status = process_air_draw_frame(
                        frame_rgb,
                        hand_detector,
                        next_timestamp_ms(),
                        brush_color,
                        brush_thickness,
                        clear_canvas,
                    )
                    clear_canvas = False
                    metric_a.metric("Mode", "Draw")
                    status_placeholder.info(draw_status)
                    extra_placeholder.empty()

                elif (
                    selected_mode == "Math Game (Fingers)"
                    and hand_detector is not None
                ):
                    game = process_math_game_frame(
                        frame_rgb,
                        hand_detector,
                        next_timestamp_ms(),
                        difficulty=math_difficulty,
                    )
                    annotated_rgb = game["frame"]  # type: ignore[assignment]
                    score = int(game["score"])  # type: ignore[arg-type]
                    fingers = int(game["fingers"])  # type: ignore[arg-type]
                    question = str(game["question"])
                    feedback = str(game["feedback"])
                    is_correct = bool(game["is_correct"])

                    metric_a.metric("Score", score)
                    status_placeholder.info(f"Fingers: **{fingers}**")
                    extra_placeholder.empty()

                    if math_question_placeholder is not None:
                        math_question_placeholder.markdown(
                            f"""
                            <div style="
                                background-color: #1e293b;
                                color: #f8fafc;
                                padding: 28px;
                                border-radius: 16px;
                                text-align: center;
                                font-size: 3.5rem;
                                font-weight: 800;
                                margin-bottom: 16px;
                            ">
                                {question}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    if math_feedback_placeholder is not None:
                        if is_correct:
                            math_feedback_placeholder.success(f"### {feedback}")
                        elif feedback:
                            math_feedback_placeholder.warning(f"### {feedback}")
                        else:
                            math_feedback_placeholder.info(
                                "Lève le bon nombre de doigts pour répondre !"
                            )
                    if math_score_placeholder is not None:
                        math_score_placeholder.metric("Score", score)
                    if math_fingers_placeholder is not None:
                        math_fingers_placeholder.metric("Doigts levés", fingers)

                dt = max(now - prev_loop_time, 1e-6)
                prev_loop_time = now
                fps_placeholder.metric("FPS", f"{1.0 / dt:.1f}")
                frame_placeholder.image(annotated_rgb, channels="RGB", width=video_width)
        finally:
            cap.release()
    else:
        st.info("Select an activity in the sidebar and check **Start Webcam** to begin.")


if __name__ == "__main__":
    main()
    