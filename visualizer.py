import cv2
from typing import Dict
import numpy as np
from .utils import MatchResult


def save_overlay(frame_bgr, template_bgr, match: MatchResult, out_path: str):
    vis = frame_bgr.copy()
    meta = match.metadata or {}
    if "polygon" in meta:
        pts = np.int32(meta["polygon"])
        cv2.polylines(vis, [pts], True, (0, 255, 0), 3)
    elif "rect" in meta:
        x, y, w, h = meta["rect"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
    try:
        small_h = 120
        th = template_bgr.shape[0]
        tw = template_bgr.shape[1]
        scale = small_h / th
        small = cv2.resize(template_bgr, (int(tw * scale), small_h))
        vis[0:small.shape[0], 0:small.shape[1]] = small
    except Exception:
        pass
    cv2.imwrite(out_path, vis)