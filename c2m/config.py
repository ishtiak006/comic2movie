"""Load settings from config.yaml, with safe defaults."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "config.yaml"


def deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    with open(DEFAULT_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if path and Path(path).exists() and Path(path) != DEFAULT_PATH:
        with open(path, "r", encoding="utf-8") as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    if overrides:
        cfg = deep_merge(cfg, overrides)
    apply_language(cfg)
    pdir = Path(cfg["projects_dir"])
    if not pdir.is_absolute():
        pdir = ROOT / pdir
    cfg["projects_dir"] = str(pdir)
    return cfg


def has_gpu() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


LANGUAGES = {
    "en": {"name": "English", "ocr": ["en"], "voices": ["en-US-GuyNeural", "en-US-JennyNeural", "en-US-ChristopherNeural",
                                                         "en-US-MichelleNeural", "en-US-EricNeural", "en-US-AnaNeural"],
           "narrator": "en-US-AriaNeural"},
    "hi": {"name": "Hindi", "ocr": ["hi", "en"], "voices": ["hi-IN-MadhurNeural", "hi-IN-SwaraNeural"],
           "narrator": "hi-IN-SwaraNeural"},
    "bn": {"name": "Bengali", "ocr": ["bn", "en"], "voices": ["bn-BD-PradeepNeural", "bn-BD-NabanitaNeural",
                                                              "bn-IN-BashkarNeural", "bn-IN-TanishaaNeural"],
           "narrator": "bn-BD-NabanitaNeural"},
}


def apply_language(cfg: dict) -> dict:
    """Set text-reading languages and voices from cfg['language']."""
    lang = LANGUAGES.get(cfg.get("language", "en"), LANGUAGES["en"])
    cfg.setdefault("text", {})["ocr_languages"] = lang["ocr"]
    cfg.setdefault("audio", {})["default_voice"] = lang["voices"][0]
    cfg["audio"]["narrator_voice"] = lang["narrator"]
    cfg["audio"]["voices"] = lang["voices"]
    cfg["language_name"] = lang["name"]
    return cfg
