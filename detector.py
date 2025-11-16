from typing import List, Optional, Tuple

import cv2
import numpy as np

from utils import MatchResult


class TemplateMatcher:
    def __init__(self, template_path: str, threshold: float = 0.5):
        self.template_color = cv2.imread(template_path, cv2.IMREAD_COLOR)
        if self.template_color is None:
            raise ValueError(f"Template image not found at {template_path}")
        
        self.template_gray = cv2.cvtColor(self.template_color, cv2.COLOR_BGR2GRAY)
        self.threshold = float(threshold)
        self.template_h, self.template_w = self.template_gray.shape
        
        print(f"[TemplateMatcher] Template loaded. Shape: {self.template_color.shape}")
        print(f"[TemplateMatcher] Threshold: {self.threshold}")

    def detect(self, frame_bgr, frame_idx: int, timestamp: float) -> Optional[MatchResult]:
        if frame_bgr is None:
            return None

        frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        frame_h, frame_w = frame_gray.shape
        best_score = 0
        best_loc = None
        best_scale = 1.0
        best_w, best_h = 0, 0
        scales = np.linspace(0.2, 1.5, 20)
        
        for scale in scales:
            new_w = int(self.template_w * scale)
            new_h = int(self.template_h * scale)
            
            if new_h > frame_h or new_w > frame_w:
                continue
            
            if new_h < 10 or new_w < 10:
                continue
            
            resized_template = cv2.resize(self.template_gray, (new_w, new_h))

            try:
                res = cv2.matchTemplate(frame_gray, resized_template, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                
                if max_val > best_score:
                    best_score = max_val
                    best_loc = max_loc
                    best_scale = scale
                    best_w, best_h = new_w, new_h
            except cv2.error as e:
                continue

        if frame_idx % 60 == 0:
            print(f"Frame {frame_idx} | Timestamp: {timestamp:.2f}s | Best score: {best_score:.4f} | Scale: {best_scale:.3f}")

        if best_score < self.threshold:
            return None

        x, y = best_loc
        rect = (x, y, best_w, best_h)

        print(f"LOGO DETECTED! Frame: {frame_idx} | Time: {timestamp:.2f}s | Score: {best_score:.4f} | Location: ({x},{y}) | Scale: {best_scale:.2f}")

        metadata = {
            "rect": rect,
            "score": float(best_score),
            "scale": best_scale,
            "location": (x, y),
            "size": (best_w, best_h)
        }

        return MatchResult(
            frame_idx=frame_idx,
            timestamp=timestamp,
            method="template",
            score=float(best_score),
            metadata=metadata,
        )


class ORBMatcher:

    def __init__(self, template_path: str, threshold: float = 0.25):
        self.template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
        if self.template is None:
            raise ValueError(f"Template image not found at {template_path}")

        self.orb = cv2.ORB_create(
            nfeatures=3000,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=10,
            patchSize=31
        )
        
        self.template_kp, self.template_des = self.orb.detectAndCompute(self.template, None)

        if self.template_kp is None or len(self.template_kp) < 4:
            print(f"WARNING: Template has only {len(self.template_kp) if self.template_kp else 0} keypoints")
            print("ORBMatcher is NOT suitable for this logo. Use TemplateMatcher instead!")
            raise ValueError("Template has too few keypoints for ORB detection.")

        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self.threshold = float(threshold)

        self.min_good_matches = max(4, int(0.1 * len(self.template_kp)))
        self.min_inliers = max(3, int(0.08 * len(self.template_kp)))

        print(f"[ORBMatcher] Template keypoints: {len(self.template_kp)}")
        print(f"[ORBMatcher] min_good_matches: {self.min_good_matches}, min_inliers: {self.min_inliers}")
        print("Note: ORB works poorly on solid-color logos. Consider using TemplateMatcher.")

    def detect(self, frame_bgr, frame_idx: int, timestamp: float) -> Optional[MatchResult]:
        if frame_bgr is None:
            return None

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)

        if des is None or len(des) == 0:
            return None

        try:
            matches = self.matcher.knnMatch(self.template_des, des, k=2)
        except cv2.error:
            return None
        
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.8 * n.distance:
                    good_matches.append(m)

        if len(good_matches) < self.min_good_matches:
            return None

        src_pts = np.float32([self.template_kp[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        
        try:
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            inliers = mask.sum() if mask is not None else 0
        except cv2.error:
            return None

        if inliers < self.min_inliers:
            return None

        score = inliers / len(good_matches)

        if score < self.threshold:
            return None

        print(f"ORB MATCH | Frame: {frame_idx} | Matches: {len(good_matches)} | Inliers: {inliers} | Score: {score:.3f}")

        metadata = {"matches": len(good_matches), "inliers": int(inliers)}

        return MatchResult(
            frame_idx=frame_idx,
            timestamp=timestamp,
            method="orb",
            score=float(score),
            metadata=metadata,
        )


class ColorTemplateMatcher:
    """Enhanced matcher that considers color information"""
    def __init__(self, template_path: str, threshold: float = 0.5):
        self.template_color = cv2.imread(template_path, cv2.IMREAD_COLOR)
        if self.template_color is None:
            raise ValueError(f"Template image not found at {template_path}")
        
        self.threshold = float(threshold)
        self.template_h, self.template_w = self.template_color.shape[:2]
        
        print(f"[ColorTemplateMatcher] Template loaded. Shape: {self.template_color.shape}")

    def detect(self, frame_bgr, frame_idx: int, timestamp: float) -> Optional[MatchResult]:
        if frame_bgr is None:
            return None

        frame_h, frame_w = frame_bgr.shape[:2]
        
        best_score = 0
        best_loc = None
        best_scale = 1.0
        best_w, best_h = 0, 0
        
        scales = np.linspace(0.2, 1.5, 15)
        
        for scale in scales:
            new_w = int(self.template_w * scale)
            new_h = int(self.template_h * scale)
            
            if new_h > frame_h or new_w > frame_w or new_h < 10 or new_w < 10:
                continue
            
            resized_template = cv2.resize(self.template_color, (new_w, new_h))
            
            try:
                res = cv2.matchTemplate(frame_bgr, resized_template, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                
                if max_val > best_score:
                    best_score = max_val
                    best_loc = max_loc
                    best_scale = scale
                    best_w, best_h = new_w, new_h
            except cv2.error:
                continue

        if frame_idx % 60 == 0:
            print(f"Frame {frame_idx} | Color match score: {best_score:.4f}")

        if best_score < self.threshold:
            return None

        x, y = best_loc
        rect = (x, y, best_w, best_h)

        print(f"COLOR MATCH! Frame: {frame_idx} | Score: {best_score:.4f} | Scale: {best_scale:.2f}")

        metadata = {"rect": rect, "score": float(best_score), "scale": best_scale}

        return MatchResult(
            frame_idx=frame_idx,
            timestamp=timestamp,
            method="color_template",
            score=float(best_score),
            metadata=metadata,
        )


if __name__ == "__main__":
    print("\n" + "="*60)
    print("LOGO DETECTION TEST")
    print("="*60 + "\n")
    
    times_now_img = cv2.imread("Times_now_logo.png", cv2.IMREAD_COLOR)
    if times_now_img is None:
        print("Could not load 'Times_now_logo.png'")
        print("Make sure the file exists in the current directory!")
    else:
        print(f"Logo loaded successfully")
        print(f"  Shape: {times_now_img.shape}")
        print(f"  Size: {times_now_img.shape[1]}x{times_now_img.shape[0]} pixels")
        print("\nRECOMMENDATION: Use TemplateMatcher or ColorTemplateMatcher")
        print("ORBMatcher NOT suitable for this logo type\n")