from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from ultralytics import YOLO

from object_detector.config import (
    HAND_CONNECTIONS,
    HAND_MODEL_PATH,
    YOLO_MODEL_PATH,
)


def create_yolo_model(model_path: str = YOLO_MODEL_PATH) -> YOLO:
    """Instantiate the YOLO object detection model."""
    return YOLO(model_path)


def create_hand_detector(model_path: str = HAND_MODEL_PATH) -> vision.HandLandmarker:
    """Instantiate the MediaPipe Tasks HandLandmarker."""
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Missing '{model_path}'. Download it to the project root first."
        )
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def count_fingers_in_hand(
    landmarks: list,
    handedness_label: str,
) -> int:
    """Count raised fingers for a single detected hand using normalized landmarks."""
    raised_fingers: int = 0

    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    if handedness_label == "Right":
        if thumb_tip.x < thumb_ip.x:
            raised_fingers += 1
    else:
        if thumb_tip.x > thumb_ip.x:
            raised_fingers += 1

    finger_tips: list[int] = [8, 12, 16, 20]
    finger_pips: list[int] = [6, 10, 14, 18]
    for tip_id, pip_id in zip(finger_tips, finger_pips):
        if landmarks[tip_id].y < landmarks[pip_id].y:
            raised_fingers += 1

    return raised_fingers


def draw_hand_landmarks(frame_rgb: np.ndarray, landmarks: list) -> None:
    """Draw hand skeleton connections and landmark points on the RGB frame."""
    height, width, _ = frame_rgb.shape
    points: list[tuple[int, int]] = [
        (int(lm.x * width), int(lm.y * height)) for lm in landmarks
    ]
    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame_rgb, points[start_idx], points[end_idx], (0, 255, 0), 2)
    for point in points:
        cv2.circle(frame_rgb, point, 3, (255, 0, 0), -1)


def detect_hands_and_fingers(
    frame_rgb: np.ndarray,
    annotated_rgb: np.ndarray,
    hand_detector: vision.HandLandmarker,
    timestamp_ms: int,
) -> tuple[np.ndarray, int]:
    """Detect hands, draw landmarks on the frame, and return total raised fingers."""
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = hand_detector.detect_for_video(mp_image, timestamp_ms)
    total_fingers: int = 0

    if result.hand_landmarks and result.handedness:
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            label: str = handedness[0].category_name
            total_fingers += count_fingers_in_hand(landmarks, label)
            draw_hand_landmarks(annotated_rgb, landmarks)

    return annotated_rgb, total_fingers


def run_object_detection(
    frame_bgr: np.ndarray,
    model: YOLO,
    confidence: float,
    imgsz: int = 320,
) -> tuple[np.ndarray, list[str]]:
    """Run YOLO object detection on a BGR frame and return annotated RGB frame and labels."""
    results = model.predict(source=frame_bgr, conf=confidence, imgsz=imgsz, verbose=False)
    result = results[0]

    annotated_bgr: np.ndarray = result.plot()
    annotated_rgb: np.ndarray = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    detected_labels: list[str] = []
    if result.boxes is not None and len(result.boxes) > 0:
        class_ids = result.boxes.cls.int().tolist()
        detected_labels = sorted({model.names[cls_id] for cls_id in class_ids})

    return annotated_rgb, detected_labels

def get_index_finger_tip(
    frame_rgb: np.ndarray,
    hand_detector: vision.HandLandmarker,
    timestamp_ms: int,
) -> tuple[int, int] | None:
    """Return (x, y) pixel coordinates of the index fingertip, or None if not detected."""
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = hand_detector.detect_for_video(mp_image, timestamp_ms)

    if not result.hand_landmarks:
        return None

    height, width, _ = frame_rgb.shape
    index_tip = result.hand_landmarks[0][8]
    return int(index_tip.x * width), int(index_tip.y * height)