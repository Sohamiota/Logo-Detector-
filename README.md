## Logo Detector

A small toolkit for:
- Downloading videos from the web and capturing 3 representative screenshots per video.
- Detecting a logo in frames using multiple OpenCV-based approaches (template matching, color-aware template matching, and ORB feature matching).

### Features
- Batch video processing using `yt-dlp` with parallel workers.
- Robust frame capture at 25%, 50%, and 75% of the video duration.
- Multiple logo matching strategies via reusable Python classes.
- CSV summary output of results.

### Repository layout
- `timestamp.py`: CLI tool to download videos and save screenshots. Produces `results.csv`.
- `downloader.py`: Minimal helper for downloading a single video with `yt-dlp`.
- `detector.py`: Reusable classes for logo detection in frames:
  - `TemplateMatcher`
  - `ColorTemplateMatcher`
  - `ORBMatcher` (requires a template with sufficient keypoints)

## Requirements
- Python 3.8+
- Windows/macOS/Linux
- ffmpeg available on PATH (required by `yt-dlp` to merge audio+video)

### Python packages
Install with pip:

```bash
pip install -U yt-dlp opencv-contrib-python numpy
```

Notes:
- `opencv-contrib-python` is recommended because `ORB` lives in contrib for some versions. If you do not need `ORBMatcher`, `opencv-python` is sufficient.
- If you see issues importing `cv2`, reinstall OpenCV wheels that match your Python version.

### ffmpeg (Windows)
- Download ffmpeg from the official site and add the `bin` folder to your PATH, or install via package managers (e.g., `choco install ffmpeg`).

## Quick start: Batch download + screenshots
`timestamp.py` downloads each URL and saves 3 screenshots per video. It writes a summary CSV at the output root.

```bash
python timestamp.py --urls-file urls.txt --out-dir ./screenshots --workers 4 --keep-video
```

Arguments:
- `--urls-file, -u`: Path to a text file, one URL per line (lines starting with `#` are ignored).
- `--out-dir, -o`: Root output directory (default `./screenshots`). Each video gets its own subfolder.
- `--cookies, -c`: Optional `cookies.txt` for sources that require login (e.g., Facebook).
- `--workers, -w`: Parallel workers (default 2).
- `--keep-video`: Keep downloaded files in each per-video folder (otherwise removed after processing).

Example `urls.txt`:

```text
# One URL per line
https://www.youtube.com/watch?v=VIDEO_ID_1
https://www.facebook.com/watch/?v=VIDEO_ID_2
```

Outputs:
- Per video:
  - `screenshots/<video_id>/..._screenshot_1.jpg`
  - `screenshots/<video_id>/..._screenshot_2.jpg`
  - `screenshots/<video_id>/..._screenshot_3.jpg`
- CSV summary: `screenshots/results.csv` with columns:
  - `timestamp,url,status,video_id_or_hash,downloaded_file,duration_seconds,saved_screenshots,error`

## Using the logo detectors in code
The classes in `detector.py` accept frames as BGR images (e.g., from `cv2.VideoCapture.read()`), plus the current frame index and timestamp. They return a `MatchResult` (from your `utils` module) or `None` if no match.

Basic example with `TemplateMatcher`:

```python
import cv2
from detector import TemplateMatcher

cap = cv2.VideoCapture("input.mp4")
matcher = TemplateMatcher(template_path="logo.png", threshold=0.6)
frame_idx = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    timestamp_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    result = matcher.detect(frame, frame_idx, timestamp_s)
    if result:
        print("Detected:", result)
    frame_idx += 1

cap.release()
```

Color-aware template matching:

```python
from detector import ColorTemplateMatcher
matcher = ColorTemplateMatcher(template_path="logo.png", threshold=0.6)
```

Feature-based matching (requires a template with enough keypoints; not ideal for flat/solid-color logos):

```python
from detector import ORBMatcher
matcher = ORBMatcher(template_path="logo.png", threshold=0.25)
```

Tips:
- Adjust `threshold` upward for stricter matches, downward for more sensitive detection.
- Ensure your template image has similar scale/aspect to the expected logo appearance in frames. The matchers will search across scales, but starting close helps.

## Troubleshooting
- `yt-dlp` complains about merging/ffmpeg: Install ffmpeg and ensure it’s on PATH.
- `ORBMatcher` raises “too few keypoints”: Use `TemplateMatcher`/`ColorTemplateMatcher` or choose a template with more texture/features.
- Screenshots are empty or missing: Some videos have tricky codecs/seek; try increasing workers modestly and ensure OpenCV can decode the format. The script includes retries per timestamp.
- SSL/cert errors on Windows: Try `pip install certifi`, update `yt-dlp`, or pass a valid `cookies.txt` when required.

## License
This project is provided as-is; see your repository’s chosen license (add one if missing).


