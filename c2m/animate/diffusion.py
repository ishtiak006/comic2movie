"""GPU animation backends using Hugging Face diffusers (free, open models).

All models download automatically the first time (several GB, cached afterwards).
Settings chosen to fit a free Kaggle T4 (16 GB) using CPU offload.
"""
from __future__ import annotations

import logging

import numpy as np
from PIL import Image

from ..ffmpeg_utils import FrameWriter

log = logging.getLogger("c2m")
NEGATIVE = ("worst quality, blurry, jittery, distorted, deformed face, extra limbs, "
            "morphing, flickering, text, watermark, static image, extra person, new character appearing, "
            "duplicate character, ghosting")


def _torch():
    import torch

    return torch


def _dtype():
    torch = _torch()
    return torch.bfloat16  # fp16 can produce black frames with these models


def _prompt(shot: dict, cfg: dict) -> str:
    parts = [shot.get("motion_prompt", ""), shot.get("description", ""), cfg["story"]["style_prompt"]]
    return ". ".join(p.strip().rstrip(".") for p in parts if p and p.strip())


def _write(frames, out_path: str, fps: int) -> str:
    first = np.asarray(frames[0])
    h, w = first.shape[:2]
    wr = FrameWriter(out_path, w, h, fps)
    try:
        for f in frames:
            arr = np.asarray(f.convert("RGB") if isinstance(f, Image.Image) else f)
            if arr.dtype != np.uint8:
                arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
            wr.write(arr[:, :, ::-1])  # RGB -> BGR
    finally:
        wr.close()
    return out_path


def _check(frames) -> None:
    m = float(np.asarray(frames[len(frames) // 2]).mean())
    if m < 2:
        raise RuntimeError("Model produced black frames (numeric overflow)")


class _Base:
    name = "base"
    fps = 24
    width, height = 768, 448

    def __init__(self):
        self.pipe = None

    def _gen(self, cfg):
        torch = _torch()
        return torch.Generator(device="cpu").manual_seed(int(cfg["animate"]["seed"]))

    def _frames_for(self, seconds: float, step: int, cap: int) -> int:
        n = int(round(seconds * self.fps / step)) * step + 1
        return max(step + 1, min(cap, n))


class LTX(_Base):
    name = "ltx"
    fps = 24
    width, height = 768, 448  # both divisible by 32

    def load(self, cfg):
        if self.pipe is None:
            from diffusers import LTXImageToVideoPipeline

            log.info("Loading LTX-Video (first time downloads ~20 GB)...")
            self.pipe = LTXImageToVideoPipeline.from_pretrained(cfg["animate"]["ltx_model"], torch_dtype=_dtype())
            self.pipe.enable_model_cpu_offload()
            self.pipe.vae.enable_tiling()

    def generate(self, keyframe, out_path, shot, cfg):
        self.load(cfg)
        img = Image.open(keyframe).convert("RGB").resize((self.width, self.height), Image.LANCZOS)
        n = self._frames_for(min(shot.get("duration", 4), 4.0), 8, 97)
        out = self.pipe(image=img, prompt=_prompt(shot, cfg), negative_prompt=NEGATIVE,
                        width=self.width, height=self.height, num_frames=n,
                        num_inference_steps=int(cfg["animate"]["steps"]), generator=self._gen(cfg))
        frames = out.frames[0]
        _check(frames)
        return _write(frames, out_path, self.fps)


class Wan(_Base):
    name = "wan"
    fps = 24
    width, height = 832, 480  # divisible by 32

    def load(self, cfg):
        if self.pipe is None:
            torch = _torch()
            from diffusers import AutoencoderKLWan, WanImageToVideoPipeline

            mid = cfg["animate"]["wan_model"]
            log.info("Loading Wan 2.2 TI2V-5B (first time downloads ~30 GB)...")
            vae = AutoencoderKLWan.from_pretrained(mid, subfolder="vae", torch_dtype=torch.float32)
            self.pipe = WanImageToVideoPipeline.from_pretrained(mid, vae=vae, torch_dtype=_dtype())
            self.pipe.enable_model_cpu_offload()
            try:
                self.pipe.vae.enable_tiling()
            except Exception:
                pass

    def generate(self, keyframe, out_path, shot, cfg):
        self.load(cfg)
        img = Image.open(keyframe).convert("RGB").resize((self.width, self.height), Image.LANCZOS)
        n = self._frames_for(min(shot.get("duration", 4), 3.0), 4, 73)
        out = self.pipe(image=img, prompt=_prompt(shot, cfg), negative_prompt=NEGATIVE,
                        height=self.height, width=self.width, num_frames=n, guidance_scale=5.0,
                        num_inference_steps=int(cfg["animate"]["steps"]), generator=self._gen(cfg))
        frames = out.frames[0]
        _check(frames)
        return _write(frames, out_path, self.fps)


class CogVideoX(_Base):
    name = "cogvideox"
    fps = 8
    width, height = 720, 480  # fixed by the model

    def load(self, cfg):
        if self.pipe is None:
            from diffusers import CogVideoXImageToVideoPipeline

            log.info("Loading CogVideoX-5B I2V (first time downloads ~20 GB)...")
            self.pipe = CogVideoXImageToVideoPipeline.from_pretrained(cfg["animate"]["cogvideox_model"],
                                                                      torch_dtype=_dtype())
            self.pipe.enable_sequential_cpu_offload()
            self.pipe.vae.enable_tiling()
            self.pipe.vae.enable_slicing()

    def generate(self, keyframe, out_path, shot, cfg):
        self.load(cfg)
        img = Image.open(keyframe).convert("RGB").resize((self.width, self.height), Image.LANCZOS)
        out = self.pipe(image=img, prompt=_prompt(shot, cfg), negative_prompt=NEGATIVE, num_frames=49,
                        num_inference_steps=int(cfg["animate"]["steps"]), guidance_scale=6.0,
                        use_dynamic_cfg=True, generator=self._gen(cfg))
        frames = out.frames[0]
        _check(frames)
        return _write(frames, out_path, self.fps)
