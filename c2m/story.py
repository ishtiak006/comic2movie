"""Step 4: turn panels (+ text) into a shot list. Optionally ask Gemini (free tier)
to describe each panel, attribute dialogue to characters and write motion prompts."""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import time

from PIL import Image

log = logging.getLogger("c2m")

CAMERAS = ["static", "zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down"]


# ---------------- dialogue helpers ----------------
def dialogue_to_text(dialogue: list[dict]) -> str:
    return " | ".join(f"{d.get('speaker') or 'Narrator'}: {d['text']}" for d in dialogue if d.get("text"))


def text_to_dialogue(s: str) -> list[dict]:
    out = []
    for part in (s or "").split("|"):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            spk, txt = part.split(":", 1)
            out.append({"speaker": spk.strip(), "text": txt.strip()})
        else:
            out.append({"speaker": "Narrator", "text": part})
    return out


def estimate_duration(dialogue: list[dict], cfg: dict) -> float:
    words = sum(len(d["text"].split()) for d in dialogue)
    secs = words / 2.6 + 0.6 * len(dialogue) + 1.0
    return round(min(cfg["story"]["max_shot_seconds"], max(cfg["story"]["min_shot_seconds"], secs)), 1)


def pick_camera(panel: dict, idx: int) -> str:
    x0, y0, x1, y1 = panel["bbox"]
    ar = (x1 - x0) / max(1, (y1 - y0))
    if ar < 0.75:
        return "pan_down"
    if ar > 2.2:
        return "pan_right"
    return ["zoom_in", "zoom_out", "pan_right", "zoom_in", "pan_left"][idx % 5]


# ---------------- basic shot list ----------------
def build_shots(panels: list[dict], cfg: dict) -> list[dict]:
    shots = []
    for i, p in enumerate(panels):
        dialogue = [{"speaker": "", "text": b["text"]} for b in p.get("text_boxes", [])]
        shots.append({
            "id": f"s{i:03d}",
            "panel_id": p["id"],
            "image": p["image"],
            "page": p["page"],
            "dialogue": dialogue,
            "camera": pick_camera(p, i),
            "description": "",
            "motion_prompt": "subtle natural movement, characters breathe and blink, gentle camera motion",
            "mood": "",
            "duration": estimate_duration(dialogue, cfg),
            "text_boxes": p.get("text_boxes", []),
        })
    return shots


# ---------------- Gemini enhancement (optional, free tier) ----------------
def _img_b64(path: str, max_side: int = 1024) -> str:
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()


PROMPT = """You are a storyboard artist turning a comic panel into one short animated shot.
Known characters: {chars}
Text found by OCR (may contain mistakes): {ocr}
Previous shot: {prev}

Return ONLY JSON with these keys:
"description": one sentence describing the scene,
"dialogue": list of {{"speaker": name or "Narrator", "text": exact corrected words}} in reading order (empty list if no text),
"motion_prompt": 1-2 sentences describing how things MOVE in this shot (characters, objects, effects, camera), present tense,
"camera": one of {cams},
"mood": one or two words.
Use the known character names when you recognise them.
The comic is in {language}: copy the dialogue in {language} using its original script exactly as printed.
Write description and motion_prompt in English."""


def gemini_available() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY"))


def _gemini_call(parts: list, cfg: dict) -> dict:
    import requests

    key = os.environ["GEMINI_API_KEY"]
    model = cfg["story"]["gemini_model"]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.4}}
    for attempt in range(5):
        r = requests.post(url, json=body, headers={"x-goog-api-key": key}, timeout=120)
        if r.status_code in (429, 500, 503):
            wait = 15 * (attempt + 1)
            log.warning("Gemini busy (%s), waiting %ss", r.status_code, wait)
            time.sleep(wait)
            continue
        r.raise_for_status()
        txt = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        txt = txt.strip().removeprefix("```json").removesuffix("```").strip()
        return json.loads(txt)
    raise RuntimeError("Gemini kept refusing (rate limit). Try again later.")


def enhance_with_gemini(shots: list[dict], characters: list[dict], cfg: dict, progress=None) -> list[dict]:
    char_names = ", ".join(c["name"] + (f" ({c['description']})" if c.get("description") else "")
                           for c in characters) or "unknown"
    ref_parts = []
    for c in characters[:4]:
        if c.get("images"):
            ref_parts += [{"text": f"Reference image of {c['name']}:"},
                          {"inline_data": {"mime_type": "image/jpeg", "data": _img_b64(c["images"][0], 512)}}]
    prev = "none"
    for i, s in enumerate(shots):
        if progress:
            progress(i / max(1, len(shots)), f"AI reading panel {i+1}/{len(shots)}")
        ocr = dialogue_to_text(s["dialogue"]) or "none"
        parts = ref_parts + [
            {"text": PROMPT.format(chars=char_names, ocr=ocr, prev=prev, cams=", ".join(CAMERAS),
                                  language=cfg.get("language_name", "English"))},
            {"inline_data": {"mime_type": "image/jpeg", "data": _img_b64(s["image"])}},
        ]
        try:
            res = _gemini_call(parts, cfg)
        except Exception as e:  # keep going with the basic shot
            log.warning("Gemini failed on %s: %s", s["id"], e)
            continue
        if isinstance(res.get("dialogue"), list):
            s["dialogue"] = [{"speaker": str(d.get("speaker", "")), "text": str(d.get("text", ""))}
                             for d in res["dialogue"] if d.get("text")]
        s["description"] = res.get("description", s["description"])
        s["motion_prompt"] = res.get("motion_prompt", s["motion_prompt"])
        if res.get("camera") in CAMERAS:
            s["camera"] = res["camera"]
        s["mood"] = res.get("mood", "")
        s["duration"] = estimate_duration(s["dialogue"], cfg)
        prev = s["description"]
        time.sleep(4)  # stay under free-tier rate limits
    return shots
