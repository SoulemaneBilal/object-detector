from pathlib import Path

# Model paths
YOLO_MODEL_PATH: str = "yolo11n.pt"
HAND_MODEL_PATH: str = "hand_landmarker.task"

# Output directory
CAPTURES_DIR: Path = Path("captures")

# Webcam settings (tuned for stable YUYV capture on Fedora/Linux)
CAMERA_INDEX: int = 0
CAMERA_FORMAT: str = "YUYV"
CAMERA_WIDTH: int = 320
CAMERA_HEIGHT: int = 240
CAMERA_FPS: int = 15

# Gesture capture settings
HOLD_TO_CAPTURE_SECONDS: float = 1.0
CAPTURE_COOLDOWN_SECONDS: float = 3.0

# MediaPipe hand skeleton connections
HAND_CONNECTIONS: list[tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
