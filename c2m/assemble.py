"""Step 8: put everything together into the final MP4 (1080p by default)."""
from __future__ import annotations

import logging
from pathlib import Path

import cv2

from .audio import shot_audio_track, write_srt
from .ffmpeg_utils import FrameWriter, duration, has_filter, run

log = logging.getLogger("c2m")


def out_size(cfg) -> tuple[int, int]:
    h = int(cfg["video"]["output_height"])
    w = int(round(h * 16 / 9 / 2)) * 2
    return w, h


def finish_shot(clip: str, shot: dict, out_path: str, cfg: dict) -> str:
    """Retime clip to the shot duration, upscale, add fades and voice audio."""
    D = float(shot["duration"])
    fps = int(cfg["video"]["fps"])
    W, H = out_size(cfg)
    fade = float(cfg["video"]["fade_seconds"])
    src_d = max(0.05, duration(clip))
    vf = []
    if src_d < D:
        f = min(D / src_d, 2.0)  # slow down up to 2x, then hold the last frame
        vf.append(f"setpts={f:.4f}*PTS")
    vf.append(f"fps={fps}")
    vf.append(f"tpad=stop_mode=clone:stop_duration={D:.3f}")
    vf.append(f"trim=0:{D:.3f},setpts=PTS-STARTPTS")
    vf.append(f"scale={W}:{H}:flags=lanczos,unsharp=5:5:0.4")
    if fade > 0:
        vf.append(f"fade=t=in:st=0:d={fade}")
        vf.append(f"fade=t=out:st={max(0, D - fade):.3f}:d={fade}")
    vf.append("format=yuv420p")
    audio = str(Path(out_path).with_suffix(".m4a"))
    shot_audio_track(shot, audio)
    run(["-i", clip, "-i", audio, "-vf", ",".join(vf), "-map", "0:v", "-map", "1:a",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-r", str(fps),
         "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2", "-t", f"{D:.3f}", out_path])
    return out_path


def bridge_clip(prev_frame: str, first_keyframe: str, out_path: str, cfg: dict, seconds: float = 1.5) -> str:
    """Cross-fade from the last frame of the previous movie into this one (continuity)."""
    a = cv2.imread(prev_frame)
    b = cv2.imread(first_keyframe)
    H, W = b.shape[:2]
    a = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA)
    fps = cfg["video"]["fps"]
    n = int(seconds * fps)
    wr = FrameWriter(out_path, W, H, fps)
    try:
        for i in range(n):
            t = i / max(1, n - 1)
            wr.write(cv2.addWeighted(a, 1 - t, b, t, 0))
    finally:
        wr.close()
    return out_path


def concat(parts: list[str], out_path: str) -> str:
    lst = Path(out_path).with_suffix(".txt")
    lst.write_text("".join(f"file '{Path(p).resolve().as_posix()}'\n" for p in parts), encoding="utf-8")
    run(["-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", out_path])
    return out_path


def add_music_and_subs(video: str, out_path: str, music: str | None, srt: str | None, cfg: dict) -> str:
    if srt and (not Path(srt).exists() or not Path(srt).read_text(encoding="utf-8").strip()):
        srt = None  # no dialogue: nothing to burn
    burn = bool(srt) and cfg["audio"].get("subtitles") and has_filter("subtitles")
    args = ["-i", video]
    filt = []
    if music:
        vol = float(cfg["audio"]["music_volume"])
        args += ["-stream_loop", "-1", "-i", music]
        filt.append(f"[1:a]volume={vol},aresample=44100[m];[0:a][m]amix=inputs=2:duration=first:normalize=0[aout]")
    vmap = "0:v"
    if burn:
        path = Path(srt).resolve().as_posix().replace(":", r"\:")
        filt.append(f"[0:v]subtitles='{path}':force_style='FontSize=20,Outline=2,MarginV=30'[vout]")
        vmap = "[vout]"
    if not filt:
        run(["-i", video, "-c", "copy", out_path])
        return out_path
    args += ["-filter_complex", ";".join(filt), "-map", vmap, "-map", "[aout]" if music else "0:a"]
    args += (["-c:v", "libx264", "-preset", "veryfast", "-crf", "18"] if burn else ["-c:v", "copy"])
    args += ["-c:a", "aac", "-b:a", "192k", out_path]
    run(args)
    return out_path


def extract_last_frame(video: str, out_png: str) -> str:
    run(["-sseof", "-0.2", "-i", video, "-frames:v", "1", "-update", "1", out_png])
    return out_png


def write_subtitles(shots, out_srt, offset=0.0):
    return write_srt(shots, out_srt, offset)
