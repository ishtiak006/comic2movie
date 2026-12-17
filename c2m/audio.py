"""Step 7: voices (free Edge TTS), optional AI music (MusicGen) and subtitles."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from .characters import voice_for
from .ffmpeg_utils import duration, run

log = logging.getLogger("c2m")
LEAD_IN = 0.4   # seconds of silence before the first line in a shot
GAP = 0.35      # pause between lines
TAIL = 0.6      # pause after the last line


def tts_available() -> bool:
    try:
        import edge_tts  # noqa: F401

        return True
    except Exception:
        return False


async def _edge(text: str, voice: str, path: str) -> None:
    import edge_tts

    await edge_tts.Communicate(text, voice).save(path)


def speak(text: str, voice: str, out_path: str) -> str:
    asyncio.run(_edge(text, voice, out_path))
    return out_path


def make_shot_audio(project, shot: dict, cfg: dict) -> dict:
    """Create voice files for one shot. Returns timing info and updates shot duration."""
    lines = []
    t = LEAD_IN
    adir = Path(project.path("audio"))
    use_tts = cfg["audio"]["tts"] == "edge" and tts_available()
    for j, d in enumerate(shot.get("dialogue", [])):
        text = d.get("text", "").strip()
        if not text:
            continue
        entry = {"speaker": d.get("speaker") or "Narrator", "text": text, "start": t, "file": None}
        if use_tts:
            p = str(adir / f"{shot['id']}_{j:02d}.mp3")
            try:
                speak(text, voice_for(project, entry["speaker"], cfg), p)
                dur = duration(p)
                entry["file"] = p
            except Exception as e:
                log.warning("TTS failed for %s (%s); using silent timing", shot["id"], e)
                dur = len(text.split()) / 2.6
        else:
            dur = len(text.split()) / 2.6
        entry["end"] = t + dur
        lines.append(entry)
        t = entry["end"] + GAP
    needed = (lines[-1]["end"] + TAIL) if lines else 0
    shot["duration"] = round(max(float(shot.get("duration", 3)), needed), 2)
    shot["audio_lines"] = lines
    return shot


def make_music(prompt: str, seconds: float, out_path: str) -> str | None:
    """Generate background music with MusicGen-small (GPU recommended). Returns None on failure."""
    try:
        import scipy.io.wavfile
        import torch
        from transformers import pipeline

        dev = 0 if torch.cuda.is_available() else -1
        synth = pipeline("text-to-audio", "facebook/musicgen-small", device=dev)
        tokens = int(min(30, max(8, seconds)) * 50)
        music = synth(prompt, forward_params={"do_sample": True, "max_new_tokens": tokens})
        scipy.io.wavfile.write(out_path, rate=music["sampling_rate"], data=music["audio"][0].T)
        del synth
        if dev == 0:
            torch.cuda.empty_cache()
        return out_path
    except Exception as e:
        log.warning("Music generation skipped: %s", e)
        return None


def _ts(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(shots: list[dict], out_path: str, offset: float = 0.0) -> str:
    n, t0, rows = 1, offset, []
    for s in shots:
        for ln in s.get("audio_lines", []):
            label = "" if ln["speaker"].lower() == "narrator" else f"{ln['speaker']}: "
            rows.append(f"{n}\n{_ts(t0 + ln['start'])} --> {_ts(t0 + ln['end'])}\n{label}{ln['text']}\n")
            n += 1
        t0 += s["duration"]
    Path(out_path).write_text("\n".join(rows), encoding="utf-8")
    return out_path


def shot_audio_track(shot: dict, out_path: str) -> str:
    """Mix a shot's voice lines into one audio file exactly `duration` seconds long."""
    D = shot["duration"]
    files = [ln for ln in shot.get("audio_lines", []) if ln.get("file")]
    if not files:
        run(["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-t", f"{D:.3f}", "-c:a", "aac", out_path])
        return out_path
    args, filt = [], []
    for i, ln in enumerate(files):
        args += ["-i", ln["file"]]
        ms = int(ln["start"] * 1000)
        filt.append(f"[{i}:a]aresample=44100,aformat=channel_layouts=stereo,adelay={ms}|{ms}[a{i}]")
    mix = "".join(f"[a{i}]" for i in range(len(files)))
    filt.append(f"{mix}amix=inputs={len(files)}:normalize=0,apad,atrim=0:{D:.3f}[out]")
    run(args + ["-filter_complex", ";".join(filt), "-map", "[out]", "-c:a", "aac", "-b:a", "160k", out_path])
    return out_path
