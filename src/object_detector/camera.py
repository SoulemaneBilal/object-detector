from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from object_detector.config import (
    CAMERA_FORMAT,
    CAMERA_FPS,
    CAMERA_HEIGHT,
    CAMERA_INDEX,
    CAMERA_WIDTH,
    CAPTURES_DIR,
)


def open_webcam(
    camera_index: int = CAMERA_INDEX,
    pixel_format: str = CAMERA_FORMAT,
    width: int = CAMERA_WIDTH,
    height: int = CAMERA_HEIGHT,
    fps: int = CAMERA_FPS,
) -> cv2.VideoCapture:
    """Open the webcam using V4L2 on Linux with stable bandwidth settings."""
    cap = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*pixel_format))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def save_capture(frame_rgb: np.ndarray, output_dir: Path = CAPTURES_DIR) -> Path:
    """Save an annotated RGB frame as a timestamped PNG image."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"capture_{timestamp}.png"
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), frame_bgr)
    return output_path
