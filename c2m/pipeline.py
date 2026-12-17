"""Runs all steps in order. Every step saves its output, so a stopped run resumes
where it left off (important on free Kaggle sessions)."""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from pathlib import Path

from . import assemble, audio, keyframes, ocr, panels, story
from .animate import get_backend, resolve, unload_all
from .characters import copy_bank
from .config import has_gpu
from .ingest import load_comic
from .project import Project

log = logging.getLogger("c2m")


def _p(progress, frac, msg):
    log.info(msg)
    if progress:
        try:
            progress(frac, desc=msg)
        except TypeError:
            progress(frac, msg)


# ------------------------------------------------------------------ project
def new_project(cfg: dict, name: str, continue_from: str | None = None) -> Project:
    proj = Project.create(cfg["projects_dir"], name)
    if continue_from and continue_from != proj.root.name:
        prev = Project(Path(cfg["projects_dir"]) / continue_from)
        proj.state["continue_from"] = continue_from
        if not proj.state["characters"]:
            copy_bank(prev, proj)
        proj.save()
    return proj


# ------------------------------------------------------------------ reading
def read_comic(proj: Project, files: list[str], cfg: dict, progress=None) -> list[dict]:
    rtl = cfg["comic"]["reading_order"] == "rtl"
    _p(progress, 0.02, "Reading comic pages")
    proj.reset_dir("pages")
    proj.reset_dir("panels")
    pages = load_comic(files, proj.path("pages"), cfg["comic"]["pdf_dpi"], cfg["comic"].get("pages"))
    proj.state["pages"] = pages

    all_panels, previews = [], []
    for i, pg in enumerate(pages):
        _p(progress, 0.05 + 0.35 * i / len(pages), f"Finding panels on page {i+1}/{len(pages)}")
        boxes = panels.detect_panels(pg, rtl=rtl, min_panel_area=cfg["comic"]["min_panel_area"],
                                     detector=cfg["comic"].get("panel_detector", "auto"))
        all_panels += panels.crop_panels(pg, boxes, proj.path("panels"), i)
        previews.append(panels.draw_panels(pg, boxes, proj.path("panels", f"preview_{i:03d}.jpg")))

    mode = cfg["text"]["ocr"]
    use_ocr = mode == "easyocr" or (mode == "auto" and ocr.ocr_available())
    for j, p in enumerate(all_panels):
        p["text_boxes"] = []
        if use_ocr:
            _p(progress, 0.4 + 0.5 * j / max(1, len(all_panels)), f"Reading text {j+1}/{len(all_panels)}")
            try:
                p["text_boxes"] = ocr.read_text(p["image"], cfg["text"]["ocr_languages"])
            except Exception as e:
                log.warning("OCR failed on %s: %s", p["id"], e)
    proj.state["panels"] = all_panels
    proj.state["previews"] = previews
    proj.state["shots"] = story.build_shots(all_panels, cfg)
    proj.state["steps_done"] = ["read"]
    proj.save()
    _p(progress, 1.0, f"Found {len(all_panels)} panels on {len(pages)} pages")
    return proj.state["shots"]


def ai_enhance(proj: Project, cfg: dict, progress=None) -> list[dict]:
    if not story.gemini_available():
        raise RuntimeError("Add a free Gemini API key first (GEMINI_API_KEY).")
    proj.state["shots"] = story.enhance_with_gemini(proj.state["shots"], proj.state["characters"], cfg, progress)
    proj.save()
    return proj.state["shots"]


# ------------------------------------------------------------------ rendering
def _sig(shot: dict, backend: str, cfg: dict) -> str:
    keys = {k: shot.get(k) for k in ("image", "camera", "motion_prompt", "description")}
    keys["text_boxes"] = [tb["bbox"] for tb in shot.get("text_boxes", [])]
    keys["backend"] = backend
    keys["remove"] = cfg["text"]["remove"]
    keys["size"] = (cfg["video"]["width"], cfg["video"]["height"])
    if backend == "kenburns":
        keys["duration"] = shot.get("duration")
    return hashlib.md5(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:12]


def render(proj: Project, cfg: dict, progress=None, music_file: str | None = None,
           ai_music: bool = False, only: list[str] | None = None) -> str:
    shots = proj.state["shots"]
    if not shots:
        raise RuntimeError("No shots yet. Read a comic first.")
    W, H = int(cfg["video"]["width"]), int(cfg["video"]["height"])
    backend_name = resolve(cfg["animate"]["backend"])
    fallback = cfg["animate"]["fallback"]
    t_start = time.time()
    log.info("Rendering %d shots with %s (GPU: %s)", len(shots), backend_name, has_gpu())

    # 1) voices first: they decide how long each shot is
    for i, s in enumerate(shots):
        _p(progress, 0.02 + 0.08 * i / len(shots), f"Voices {i+1}/{len(shots)}")
        audio.make_shot_audio(proj, s, cfg)
    proj.save()

    # 2) keyframes + animation (resumable per shot)
    for i, s in enumerate(shots):
        if only and s["id"] not in only:
            continue
        kf = str(proj.path("keyframes", f"{s['id']}.png"))
        sig = _sig(s, backend_name, cfg)
        clip = str(proj.path("clips", f"{s['id']}.mp4"))
        if s.get("clip_sig") == sig and Path(clip).exists():
            continue
        frac = 0.1 + 0.75 * i / len(shots)
        _p(progress, frac, f"Animating shot {i+1}/{len(shots)} ({backend_name})")
        keyframes.make_keyframe(s["image"], s.get("text_boxes", []), kf, W, H, cfg["text"]["remove"])
        s["keyframe"] = kf
        try:
            get_backend(backend_name).generate(kf, clip, s, cfg)
            s["clip_backend"] = backend_name
        except Exception as e:
            log.exception("Shot %s failed with %s: %s; using %s", s["id"], backend_name, e, fallback)
            s["clip_error"] = str(e)[:300]
            get_backend(fallback).generate(kf, clip, s, cfg)
            s["clip_backend"] = fallback
        if cfg["upscale"].get("ai") and has_gpu():
            try:
                from .post import ai_upscale_clip

                up = clip.replace(".mp4", "_up.mp4")
                ai_upscale_clip(clip, up, cfg)
                shutil.move(up, clip)
            except Exception as e:
                log.warning("AI upscale skipped: %s", e)
        s["clip_sig"] = sig
        proj.save()  # progress survives a Kaggle timeout
    unload_all()

    # 3) final shots with audio, fades, upscale
    parts = []
    prev = proj.state.get("continue_from")
    offset = 0.0
    if prev:
        prev_frame = Path(cfg["projects_dir"]) / prev / "output" / "last_frame.png"
        if prev_frame.exists() and shots[0].get("keyframe"):
            br = str(proj.path("shots", "bridge_raw.mp4"))
            assemble.bridge_clip(str(prev_frame), shots[0]["keyframe"], br, cfg)
            bshot = {"id": "bridge", "duration": 1.5, "audio_lines": []}
            parts.append(assemble.finish_shot(br, bshot, str(proj.path("shots", "bridge.mp4")), {**cfg, "video": {**cfg["video"], "fade_seconds": 0}}))
            offset = 1.5
    for i, s in enumerate(shots):
        _p(progress, 0.85 + 0.1 * i / len(shots), f"Finishing shot {i+1}/{len(shots)}")
        parts.append(assemble.finish_shot(str(proj.path("clips", f"{s['id']}.mp4")), s,
                                          str(proj.path("shots", f"{s['id']}.mp4")), cfg))

    _p(progress, 0.96, "Joining shots")
    joined = str(proj.path("output", "joined.mp4"))
    assemble.concat(parts, joined)
    assemble.extract_last_frame(joined, str(proj.last_frame))

    srt = str(proj.path("output", "movie.srt"))
    assemble.write_subtitles(shots, srt, offset)
    music = music_file
    if not music and ai_music:
        _p(progress, 0.97, "Composing music")
        moods = ", ".join(sorted({s.get("mood") for s in shots if s.get("mood")})) or "adventurous"
        music = audio.make_music(f"cinematic animated film score, {moods}", 30, str(proj.path("audio", "music.wav")))
    assemble.add_music_and_subs(joined, str(proj.final_video), music,
                                srt if cfg["audio"].get("subtitles") else None, cfg)
    proj.mark_done("render")
    _p(progress, 1.0, f"Movie ready in {int(time.time() - t_start)} s")
    return str(proj.final_video)
