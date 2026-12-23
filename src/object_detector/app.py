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


@st.cache_resource
def load_model() -> YOLO:
    """Load and cache the YOLO model across Streamlit reruns."""
    return create_yolo_model()


@st.cache_resource
def load_hand_detector() -> vision.HandLandmarker:
    """Load and cache the MediaPipe HandLandmarker across Streamlit reruns."""
    return create_hand_detector()


def main() -> None:
    """Main entry point for the Streamlit live object detection and finger counter app."""
    st.set_page_config(page_title="Live Object & Finger Detector", layout="wide")
    st.title("Live Object & Finger Detector")
    st.caption("Show an object to detect it, or hold 5 fingers open for 1s to take a screenshot.")

    if "capture_count" not in st.session_state:
        st.session_state.capture_count = 0
    if "last_timestamp_ms" not in st.session_state:
        st.session_state.last_timestamp_ms = 0

    with st.sidebar:
        st.header("Controls")
        enable_objects: bool = st.checkbox("Detect objects (YOLO)", value=True)
        enable_fingers: bool = st.checkbox("Count fingers (MediaPipe)", value=True)
        enable_gesture_capture: bool = st.checkbox(
            "Gesture capture (hold 5 fingers)",
            value=True,
        )

        video_width: int = st.slider(
            label="Webcam display width (px)",
            min_value=320,
            max_value=1000,
            value=680,
            step=40,
        )
        confidence: float = st.slider(
            label="YOLO confidence threshold",
            min_value=0.1,
            max_value=0.9,
            value=0.5,
            step=0.05,
        )
        imgsz: int = st.select_slider(
            label="Inference size (smaller = faster on CPU)",
            options=[256, 320, 480, 640],
            value=320,
        )

        st.divider()
        st.header("Live Metrics")
        col_fingers, col_fps = st.columns(2)
        fingers_placeholder = col_fingers.empty()
        fps_placeholder = col_fps.empty()
        captures_placeholder = st.empty()
        labels_placeholder = st.empty()
        gesture_status_placeholder = st.empty()

    run_camera: bool = st.checkbox("Start Webcam", value=False)
    frame_placeholder = st.empty()

    model: YOLO = load_model()
    hand_detector: vision.HandLandmarker | None = None
    if enable_fingers or enable_gesture_capture:
        hand_detector = load_hand_detector()

    if run_camera:
        cap = open_webcam()
        if not cap.isOpened():
            st.error("Unable to access the webcam. Check your camera permissions or device index.")
            return

        prev_loop_time: float = time.monotonic()
        open_hand_since: float | None = None
        last_capture_time: float = 0.0

        try:
            while run_camera:
                success, frame_bgr = cap.read()
                if not success:
                    st.warning("Failed to grab frame from webcam.")
                    break

                frame_bgr = cv2.flip(frame_bgr, 1)
                frame_rgb: np.ndarray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                annotated_rgb: np.ndarray = frame_rgb.copy()
                detected_labels: list[str] = []
                total_fingers: int = 0

                if enable_objects:
                    annotated_rgb, detected_labels = run_object_detection(
                        frame_bgr,
                        model,
                        confidence,
                        imgsz=imgsz,
                    )

                if (enable_fingers or enable_gesture_capture) and hand_detector is not None:
                    now_ms: int = int(time.monotonic() * 1000)
                    if now_ms <= st.session_state.last_timestamp_ms:
                        now_ms = st.session_state.last_timestamp_ms + 1
                    st.session_state.last_timestamp_ms = now_ms

                    annotated_rgb, total_fingers = detect_hands_and_fingers(
                        frame_rgb,
                        annotated_rgb,
                        hand_detector,
                        now_ms,
                    )

                now = time.monotonic()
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
                            gesture_status_placeholder.success(f"Saved: `{saved_path.name}`")
                        elif cooldown_ok:
                            remaining = max(0.0, HOLD_TO_CAPTURE_SECONDS - elapsed_hold)
                            gesture_status_placeholder.warning(
                                f"Hold 5 fingers... {remaining:.1f}s"
                            )
                    else:
                        open_hand_since = None
                        if (now - last_capture_time) >= 2.0:
                            gesture_status_placeholder.info("Show 5 fingers to capture.")
                else:
                    gesture_status_placeholder.empty()

                dt = max(now - prev_loop_time, 1e-6)
                prev_loop_time = now
                fps_value = 1.0 / dt

                frame_placeholder.image(annotated_rgb, channels="RGB", width=video_width)

                fingers_placeholder.metric(label="Fingers", value=total_fingers)
                fps_placeholder.metric(label="FPS", value=f"{fps_value:.1f}")
                captures_placeholder.metric(
                    label="Captures saved",
                    value=st.session_state.capture_count,
                )

                if enable_objects:
                    if detected_labels:
                        labels_text = ", ".join(detected_labels)
                        labels_placeholder.success(f"Detected: **{labels_text}**")
                    else:
                        labels_placeholder.info("No object detected.")
                else:
                    labels_placeholder.empty()
        finally:
            cap.release()
    else:
        fingers_placeholder.metric(label="Fingers", value=0)
        fps_placeholder.metric(label="FPS", value="0.0")
        captures_placeholder.metric(label="Captures saved", value=st.session_state.capture_count)
        st.info("Check **Start Webcam** above to begin detection.")


if __name__ == "__main__":
    main()