from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import os
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import List, Optional

import cv2
from yt_dlp import YoutubeDL

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("batch-screencap")

CSV_HEADER = [
    "timestamp",
    "url",
    "status",
    "video_id_or_hash",
    "downloaded_file",
    "duration_seconds",
    "saved_screenshots",
    "error"
]

csv_lock = Lock()


def safe_name_from_url(url: str) -> str:
    """Create a short, filesystem-safe identifier from URL (use yt-dlp id when available)."""
    # Use sha1 of url for uniqueness and brevity
    return hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]


def download_video(url: str, download_dir: str, cookies: Optional[str] = None, timeout: int = 300) -> dict:

    out_template = os.path.join(download_dir, "%(id)s.%(ext)s")
    ydl_opts = {
        "outtmpl": out_template,
        "format": "bestvideo+bestaudio/best",
        "merge_output_format": "mp4",
        "quiet": True,
        "noplaylist": True,
        "nocheckcertificate": True,
        "retries": 3,
        "http_chunk_size": 1048576,
    }
    if cookies:
        ydl_opts["cookiefile"] = cookies

    logger.info("Downloading: %s", url)
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
    filepath = None
    if info:
        filepath = info.get("filepath") or info.get("_filename")
    if not filepath:
        files = sorted(Path(download_dir).glob("*"), key=os.path.getmtime, reverse=True)
        if files:
            filepath = str(files[0])
    info["filepath"] = filepath
    return info


def capture_frames(video_path: str, out_dir: str, base_name: str) -> List[str]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video file: {video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    duration = None
    if frame_count > 0 and fps > 0:
        duration = frame_count / fps
    else:
        try:
            cap.set(cv2.CAP_PROP_POS_AVI_RATIO, 1.0)
            duration = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        except Exception:
            duration = None

    if not duration or duration <= 0:
        logger.warning("Couldn't determine duration reliably for %s; using frame-based fallback", video_path)
        duration = max(1.0, frame_count / (fps if fps > 0 else 25.0))

    timestamps = [0.25 * duration, 0.5 * duration, 0.75 * duration]
    saved = []
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    for idx, ts in enumerate(timestamps, start=1):
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
    
            for _ in range(5):
                ok, frame = cap.read()
                if ok and frame is not None:
                    break
        if not ok or frame is None:
            logger.warning("Could not capture frame at %.2f seconds for %s", ts, video_path)
            continue
        out_path = os.path.join(out_dir, f"{base_name}_screenshot_{idx}.jpg")
        success = cv2.imwrite(out_path, frame)
        if success:
            saved.append(out_path)
        else:
            logger.error("Failed to write image to %s", out_path)

    cap.release()
    return saved


def process_url(url: str, out_root: str, cookies: Optional[str] = None, keep_video: bool = False) -> dict:
    """
    Process a single URL: download and capture frames.
    Returns a dict ready to be written to CSV.
    """
    ts_now = datetime.utcnow().isoformat() + "Z"
    tmpdir = tempfile.mkdtemp(prefix="video_dl_")
    result = {
        "timestamp": ts_now,
        "url": url,
        "status": "FAILED",
        "video_id_or_hash": "",
        "downloaded_file": "",
        "duration_seconds": "",
        "saved_screenshots": "",
        "error": ""
    }

    try:
        info = download_video(url, tmpdir, cookies=cookies)
        filepath = info.get("filepath")
        video_id = info.get("id") or safe_name_from_url(url)
        result["video_id_or_hash"] = video_id
        if not filepath or not os.path.exists(filepath):
            raise RuntimeError("Downloaded file not found")

        result["downloaded_file"] = filepath
        per_out = os.path.join(out_root, f"{video_id}")
        basename = Path(filepath).stem
        saved = capture_frames(filepath, per_out, basename)
        result["saved_screenshots"] = ";".join(saved)
        duration = info.get("duration")
        if duration:
            result["duration_seconds"] = str(duration)
        else:
            cap = cv2.VideoCapture(filepath)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.release()
            if fps > 0 and frames > 0:
                result["duration_seconds"] = str(round(frames / fps, 2))

        result["status"] = "SUCCESS" if saved else "FAILED"
        if keep_video:
            
            target = os.path.join(per_out, Path(filepath).name)
            shutil.move(filepath, target)
            result["downloaded_file"] = target
        else:
            # remove the downloaded file (tmpdir will be removed)
            try:
                if os.path.exists(filepath):
                    os.remove(filepath)
            except Exception:
                pass

    except Exception as exc:
        logger.exception("Error processing %s", url)
        result["error"] = str(exc)
        result["status"] = "FAILED"
    finally:
        # cleanup tmpdir
        try:
            shutil.rmtree(tmpdir)
        except Exception:
            pass
    return result


def append_csv_row(csv_path: str, row: dict):
    """Thread-safe CSV append."""
    with csv_lock:
        write_header = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_HEADER)
            if write_header:
                writer.writeheader()
            writer.writerow(row)


def load_urls(file_path: str) -> List[str]:
    urls = []
    with open(file_path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            urls.append(s)
    return urls


def main():
    parser = argparse.ArgumentParser(description="Batch download videos and capture 3 screenshots each.")
    parser.add_argument("--urls-file", "-u", required=True, help="Path to urls.txt (one url per line)")
    parser.add_argument("--out-dir", "-o", default="./screenshots", help="Output root directory")
    parser.add_argument("--cookies", "-c", default=None, help="Optional yt-dlp cookies.txt (for Facebook login-required videos)")
    parser.add_argument("--workers", "-w", type=int, default=2, help="Number of parallel workers (default 2)")
    parser.add_argument("--keep-video", action="store_true", help="Keep downloaded video files in per-video folder")
    args = parser.parse_args()

    urls = load_urls(args.urls_file)
    if not urls:
        logger.error("No URLs found in %s", args.urls_file)
        sys.exit(1)

    out_root = os.path.abspath(args.out_dir)
    os.makedirs(out_root, exist_ok=True)
    csv_path = os.path.join(out_root, "results.csv")
    logger.info("Starting processing %d URLs with %d workers", len(urls), args.workers)

    # Process in parallel with ThreadPoolExecutor (yt-dlp and CV operations are I/O heavy)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as exe:
        future_to_url = {
            exe.submit(process_url, url, out_root, args.cookies, args.keep_video): url for url in urls
        }
        for fut in as_completed(future_to_url):
            url = future_to_url[fut]
            try:
                res = fut.result()
            except Exception as e:
                logger.exception("Unhandled error for %s", url)
                res = {
                    "timestamp": datetime.utcnow().isoformat() + "Z",
                    "url": url,
                    "status": "FAILED",
                    "video_id_or_hash": safe_name_from_url(url),
                    "downloaded_file": "",
                    "duration_seconds": "",
                    "saved_screenshots": "",
                    "error": str(e),
                }
            append_csv_row(csv_path, res)
            logger.info("Finished %s -> %s (%s)", url, res.get("saved_screenshots") or "no screenshots", res["status"])

    logger.info("All done. Results CSV: %s", csv_path)


if __name__ == "__main__":
    main()
