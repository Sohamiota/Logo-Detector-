import argparse
import json
import os
from pathlib import Path
from typing import List

import cv2
import yt_dlp

from detector import ColorTemplateMatcher, ORBMatcher, TemplateMatcher
from utils import MatchResult

DETECTOR_MAP = {
    "template": TemplateMatcher,
    "orb": ORBMatcher,
    "color": ColorTemplateMatcher,
}


def download_video(url: str, out_dir: str) -> str:
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    ydl_opts = {
        "outtmpl": os.path.join(out_dir, "%(title)s.%(ext)s"),
        "format": "mp4/bestvideo+bestaudio",
        "merge_output_format": "mp4",
        "quiet": False,
        "no_warnings": False,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info).replace(".webm", ".mp4")
        return filename


def process_video(video_path: str, detector, skip_frames: int = 1, max_frames: int = None) -> List[MatchResult]:
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return []
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    detections = []
    frame_idx = 0
    processed_count = 0
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            if max_frames and processed_count >= max_frames:
                break
            
            if frame_idx % skip_frames == 0:
                timestamp = frame_idx / fps if fps > 0 else 0
                result = detector.detect(frame, frame_idx=frame_idx, timestamp=timestamp)
                
                if result is not None:
                    detections.append(result)
                
                processed_count += 1
            
            frame_idx += 1
            
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
    
    return detections


def save_results(detections: List[MatchResult], output_file: str):
    results = []
    for det in detections:
        results.append({
            "frame_idx": det.frame_idx,
            "timestamp": det.timestamp,
            "method": det.method,
            "score": det.score,
            "metadata": det.metadata
        })
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)


def print_summary(detections: List[MatchResult], video_path: str):
    print(f"\nVideo: {os.path.basename(video_path)}")
    
    if not detections:
        print("No detections found")
        return
    
    print(f"Total detections: {len(detections)}")
    print(f"First detection: {detections[0].timestamp:.2f}s (frame {detections[0].frame_idx})")
    print(f"Last detection: {detections[-1].timestamp:.2f}s (frame {detections[-1].frame_idx})")
    
    avg_score = sum(d.score for d in detections) / len(detections)
    print(f"Average confidence: {avg_score:.4f}")
    
    print(f"\nFirst 5 detections:")
    for i, det in enumerate(detections[:5], 1):
        print(f"  {i}. Time: {det.timestamp:6.2f}s | Frame: {det.frame_idx:5d} | Score: {det.score:.4f}")
    
    if len(detections) > 5:
        print(f"  ... and {len(detections) - 5} more")


def main():
    parser = argparse.ArgumentParser(description="Detect logo occurrences in YouTube videos")
    parser.add_argument("--urls", required=True, help="Path to text file containing YouTube links")
    parser.add_argument("--template", required=True, help="Template image path")
    parser.add_argument("--mode", choices=DETECTOR_MAP.keys(), default="template", help="Detection mode")
    parser.add_argument("--threshold", type=float, default=0.5, help="Detection threshold 0-1")
    parser.add_argument("--out_dir", default="results", help="Output directory")
    parser.add_argument("--skip_frames", type=int, default=1, help="Process every Nth frame")
    parser.add_argument("--max_frames", type=int, default=None, help="Maxim um frames to process")
    parser.add_argument("--save_json", action="store_true", help="Save results to JSON")
    
    args = parser.parse_args()

    if not os.path.exists(args.urls):
        print(f"URLs file not found: {args.urls}")
        return
    
    with open(args.urls, "r") as f:
        urls = [line.strip() for line in f if line.strip() and not line.startswith('#')]

    if not urls:
        print(f"No URLs found in {args.urls}")
        return
    
    if not os.path.exists(args.template):
        print(f"Template image not found: {args.template}")
        return

    DetectorClass = DETECTOR_MAP[args.mode]
    try:
        detector = DetectorClass(args.template, threshold=args.threshold)
    except Exception as e:
        print(f"Error initializing detector: {e}")
        return

    for idx, url in enumerate(urls, 1):
        print(f"\nProcessing video {idx}/{len(urls)}: {url}")
        
        try:
            video_path = download_video(url, args.out_dir)
            
            if not os.path.exists(video_path):
                print(f"Downloaded video not found at {video_path}")
                continue
            
            detections = process_video(
                video_path,
                detector,
                skip_frames=args.skip_frames,
                max_frames=args.max_frames
            )
            
            print_summary(detections, video_path)
            
            if args.save_json:
                json_path = video_path.replace('.mp4', '_detections.json')
                save_results(detections, json_path)
            
        except Exception as e:
            print(f"Error processing {url}: {e}")
            continue


if __name__ == "__main__":
    main()