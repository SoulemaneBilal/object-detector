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
    init_math_game_state,
    process_math_game_frame,
)

MODES: list[str] = [
    "Object Detection & Counting",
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
            value=680,
            step=40,
        )

        st.divider()
        st.header("Mode Settings")

        # Default placeholders
        enable_objects = False
        enable_fingers = False
        enable_gesture_capture = False
        confidence = 0.5
        imgsz = 320
        brush_color = (0, 255, 0)
        brush_thickness = 5
        clear_canvas = False

        if selected_mode == "Object Detection & Counting":
            enable_objects = st.checkbox("Detect objects (YOLO)", value=True)
            enable_fingers = st.checkbox("Count fingers (MediaPipe)", value=True)
            enable_gesture_capture = st.checkbox(
                "Gesture capture (hold 5 fingers)", value=True
            )
            confidence = st.slider("YOLO confidence threshold", 0.1, 0.9, 0.5, 0.05)
            imgsz = st.select_slider(
                "Inference size (smaller = faster on CPU)",
                options=[256, 320, 480, 640],
                value=320,
            )
        elif selected_mode == "Air Draw (Index Finger)":
            brush_color, brush_thickness, clear_canvas = render_air_draw_controls()
        elif selected_mode == "Math Game (Fingers)":
            init_math_game_state()
            st.caption("Answer the addition using your raised fingers!")

        st.divider()
        st.header("Live Metrics")
        col_a, col_b = st.columns(2)
        metric_a = col_a.empty()
        fps_placeholder = col_b.empty()
        status_placeholder = st.empty()
        extra_placeholder = st.empty()

    run_camera: bool = st.checkbox("Start Webcam", value=False)
    frame_placeholder = st.empty()

    model = load_model() if selected_mode == "Object Detection & Counting" else None
    hand_detector = load_hand_detector()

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

                if selected_mode == "Object Detection & Counting":
                    detected_labels: list[str] = []
                    total_fingers = 0

                    if enable_objects and model is not None:
                        annotated_rgb, detected_labels = run_object_detection(
                            frame_bgr, model, confidence, imgsz=imgsz
                        )

                    if enable_fingers or enable_gesture_capture:
                        annotated_rgb, total_fingers = detect_hands_and_fingers(
                            frame_rgb,
                            annotated_rgb,
                            hand_detector,
                            next_timestamp_ms(),
                        )

                    if enable_gesture_capture:
                        if total_fingers == 5:
                            if open_hand_since is None:
                                open_hand_since = now
                            elapsed_hold = now - open_hand_since
                            cooldown_ok = (now - last_capture_time) >= CAPTURE_COOLDOWN_SECONDS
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

                    metric_a.metric("Fingers", total_fingers)
                    if detected_labels:
                        status_placeholder.success(f"Detected: **{', '.join(detected_labels)}**")
                    else:
                        status_placeholder.info("No object detected.")

                elif selected_mode == "Air Draw (Index Finger)":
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

                elif selected_mode == "Math Game (Fingers)":
                    annotated_rgb, total_fingers, game_status, is_correct = (
                        process_math_game_frame(
                            frame_rgb,
                            hand_detector,
                            next_timestamp_ms(),
                        )
                    )
                    metric_a.metric("Score", st.session_state.math_score)
                    if is_correct:
                        status_placeholder.success(game_status)
                    else:
                        status_placeholder.warning(game_status)
                    extra_placeholder.metric("Fingers shown", total_fingers)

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