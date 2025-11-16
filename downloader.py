import os
import subprocess
from typing import Optional


class VideoDownloader:

    def __init__(self, out_template: str = "%(id)s.%(ext)s"):
        self.out_template = out_template

    def download(self, url: str, out_dir: str) -> str:
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, self.out_template)
        cmd = [
            "yt-dlp",
            "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best",
            "-o", out_path,
            url,
        ]
        print("Running:", " ".join(cmd))
        subprocess.check_call(cmd)
        files = [f for f in os.listdir(out_dir) if not f.startswith('.')]
        files = sorted(files, key=lambda x: os.path.getmtime(os.path.join(out_dir, x)), reverse=True)
        for fname in files:
            if fname.lower().endswith(('.mp4', '.mkv', '.webm', '.mov')):
                return os.path.join(out_dir, fname)
        raise FileNotFoundError("Downloaded video file not found in out_dir")