import math
from typing import Any, Generator, Optional, Tuple

import cv2


class FrameSampler:

    def __init__(self, video_path: str, sample_every_n_frames: int = 5, max_width: Optional[int] = 1280):
        self.video_path = video_path
        self.sample_every_n_frames = max(1, int(sample_every_n_frames))
        self.max_width = max_width

    def __iter__(self) -> Generator[Tuple[int, float, Any], None, None]:
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {self.video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % self.sample_every_n_frames == 0:
                timestamp = frame_idx / fps
                if self.max_width is not None and frame.shape[1] > self.max_width:
                    scale = self.max_width / frame.shape[1]
                    new_h = int(frame.shape[0] * scale)
                    frame = cv2.resize(frame, (self.max_width, new_h))
                yield frame_idx, timestamp, frame
            frame_idx += 1
        cap.release()