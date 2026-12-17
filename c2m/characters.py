"""Character bank: names, reference images and voices, so characters stay consistent
across shots and across movies (sequels reuse the same bank)."""
from __future__ import annotations

import shutil
from pathlib import Path

from .project import Project, slugify

# Free Microsoft Edge voices (edge-tts). Bangla voices included.
VOICES = [
    "en-US-GuyNeural", "en-US-AriaNeural", "en-US-JennyNeural", "en-US-ChristopherNeural",
    "en-US-EricNeural", "en-US-MichelleNeural", "en-US-AnaNeural", "en-GB-RyanNeural",
    "en-GB-SoniaNeural", "en-IN-PrabhatNeural", "en-IN-NeerjaNeural",
    "bn-BD-PradeepNeural", "bn-BD-NabanitaNeural", "bn-IN-BashkarNeural", "bn-IN-TanishaaNeural",
    "hi-IN-MadhurNeural", "hi-IN-SwaraNeural",
]


def add_character(project: Project, name: str, images: list[str], voice: str | None = None,
                  description: str = "") -> dict:
    name = name.strip()
    if not name:
        raise ValueError("Character name is empty")
    cdir = project.path("characters", slugify(name))
    cdir.mkdir(parents=True, exist_ok=True)
    saved = []
    for i, src in enumerate(images or []):
        dst = cdir / f"ref_{len(list(cdir.glob('ref_*')))+i:02d}{Path(src).suffix.lower() or '.png'}"
        shutil.copy(src, dst)
        saved.append(str(dst))
    chars = project.state["characters"]
    existing = next((c for c in chars if c["name"].lower() == name.lower()), None)
    if existing:
        existing["images"] += saved
        if voice:
            existing["voice"] = voice
        if description:
            existing["description"] = description
        entry = existing
    else:
        entry = {"name": name, "images": saved, "voice": voice or VOICES[len(chars) % 4],
                 "description": description}
        chars.append(entry)
    project.save()
    return entry


def remove_character(project: Project, name: str) -> None:
    project.state["characters"] = [c for c in project.state["characters"] if c["name"].lower() != name.lower()]
    shutil.rmtree(project.path("characters", slugify(name)), ignore_errors=True)
    project.save()


def copy_bank(src: Project, dst: Project) -> None:
    """Bring characters from a previous movie into a new one (for sequels)."""
    for c in src.state.get("characters", []):
        add_character(dst, c["name"], c.get("images", []), c.get("voice"), c.get("description", ""))


def voice_for(project: Project, speaker: str, cfg: dict) -> str:
    if not speaker or speaker.lower() in {"narrator", "caption", "narration"}:
        return cfg["audio"]["narrator_voice"]
    for c in project.state.get("characters", []):
        if c["name"].lower() == speaker.lower():
            return c.get("voice") or cfg["audio"]["default_voice"]
    # unknown speaker: pick a stable voice (in the comic's language) from the name
    pool = cfg["audio"].get("voices") or VOICES[:6]
    return pool[sum(map(ord, speaker)) % len(pool)]
