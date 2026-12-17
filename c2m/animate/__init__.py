"""Step 6: turn each keyframe into a moving clip.

Backends:
  kenburns  - CPU, always works: smooth camera moves (zoom / pan) over the keyframe
  ltx       - GPU, LTX-Video image-to-video (fast-ish, default on GPU)
  wan       - GPU, Wan 2.2 TI2V-5B (better quality, slower)
  cogvideox - GPU, CogVideoX-5B image-to-video (slow, low memory)
"""
from __future__ import annotations

import logging

from ..config import has_gpu

log = logging.getLogger("c2m")
BACKENDS = ["auto", "kenburns", "ltx", "wan", "cogvideox"]
_CACHE: dict = {}


def resolve(name: str) -> str:
    if name == "auto":
        return "ltx" if has_gpu() else "kenburns"
    if name in ("ltx", "wan", "cogvideox") and not has_gpu():
        log.warning("No GPU found: using kenburns instead of %s", name)
        return "kenburns"
    return name


def get_backend(name: str):
    name = resolve(name)
    if name not in _CACHE:
        if name == "kenburns":
            from .kenburns import KenBurns as B
        elif name == "ltx":
            from .diffusion import LTX as B
        elif name == "wan":
            from .diffusion import Wan as B
        elif name == "cogvideox":
            from .diffusion import CogVideoX as B
        else:
            raise ValueError(f"Unknown backend {name}")
        _CACHE.clear()  # free GPU memory from any previous model
        _CACHE[name] = B()
    return _CACHE[name]


def unload_all() -> None:
    _CACHE.clear()
    try:
        import gc

        import torch

        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass
