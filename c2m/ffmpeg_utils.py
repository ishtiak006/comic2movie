"""Small helpers around the ffmpeg / ffprobe command-line tools."""
from __future__ import annotations

import json
import shutil
import subprocess


def ffmpeg_bin() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:
        raise RuntimeError("ffmpeg not found. Install it (Kaggle/Colab already have it).") from e


def run(args: list[str]) -> None:
    cmd = [ffmpeg_bin(), "-y", "-hide_banner", "-loglevel", "error"] + args
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + " ".join(cmd) + "\n" + p.stderr[-2000:])


def duration(path: str) -> float:
    probe = shutil.which("ffprobe")
    if probe:
        p = subprocess.run([probe, "-v", "error", "-show_entries", "format=duration", "-of", "json", path],
                           capture_output=True, text=True)
        try:
            return float(json.loads(p.stdout)["format"]["duration"])
        except Exception:
            pass
    # fallback: parse ffmpeg output
    p = subprocess.run([ffmpeg_bin(), "-i", path], capture_output=True, text=True)
    for line in p.stderr.splitlines():
        if "Duration:" in line:
            t = line.split("Duration:")[1].split(",")[0].strip()
            h, m, s = t.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    return 0.0


def has_filter(name: str) -> bool:
    p = subprocess.run([ffmpeg_bin(), "-hide_banner", "-filters"], capture_output=True, text=True)
    return any(f" {name} " in line for line in p.stdout.splitlines())


class FrameWriter:
    """Write raw BGR frames into an H.264 mp4 through an ffmpeg pipe."""

    def __init__(self, path: str, w: int, h: int, fps: int):
        self.p = subprocess.Popen(
            [ffmpeg_bin(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
             "-crf", "18", "-pix_fmt", "yuv420p", path],
            stdin=subprocess.PIPE)

    def write(self, frame) -> None:
        self.p.stdin.write(frame.tobytes())

    def close(self) -> None:
        self.p.stdin.close()
        self.p.wait()
        if self.p.returncode != 0:
            raise RuntimeError("ffmpeg frame writer failed")
