"""Optional AI upscaling of clips with Real-ESRGAN (GPU). The default path uses a fast
Lanczos upscale inside ffmpeg instead (see assemble.py)."""
from __future__ import annotations

import logging

import cv2
import numpy as np

from .ffmpeg_utils import FrameWriter

log = logging.getLogger("c2m")
_MODEL = None


def _load(cfg):
    global _MODEL
    if _MODEL is None:
        import torch
        from huggingface_hub import hf_hub_download
        from spandrel import ModelLoader

        path = hf_hub_download(cfg["upscale"]["model_repo"], cfg["upscale"]["model_file"])
        _MODEL = ModelLoader().load_from_file(path).eval().to("cuda").half()
        torch.backends.cudnn.benchmark = True
    return _MODEL


def ai_upscale_clip(src: str, dst: str, cfg: dict) -> str:
    import torch

    model = _load(cfg)
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or cfg["video"]["fps"]
    writer = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = torch.from_numpy(frame[:, :, ::-1].copy()).permute(2, 0, 1).unsqueeze(0)
            t = t.to("cuda").half() / 255.0
            with torch.no_grad():
                out = model(t).clamp(0, 1)
            arr = (out[0].permute(1, 2, 0).float().cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1]
            if writer is None:
                writer = FrameWriter(dst, arr.shape[1], arr.shape[0], int(round(fps)))
            writer.write(np.ascontiguousarray(arr))
    finally:
        cap.release()
        if writer:
            writer.close()
    return dst
