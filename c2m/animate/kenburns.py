"""CPU animation: smooth, eased camera moves over the still keyframe ("motion comic" style)."""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..ffmpeg_utils import FrameWriter


def _ease(t: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * t)


class KenBurns:
    name = "kenburns"
    native_fps = 24

    def generate(self, keyframe: str, out_path: str, shot: dict, cfg: dict) -> str:
        img = cv2.imread(keyframe)
        H, W = img.shape[:2]
        fps = cfg["video"]["fps"]
        n = max(2, int(round(shot.get("duration", 4.0) * fps)))
        cam = shot.get("camera", "zoom_in")
        z = 1.12  # how far to zoom
        writer = FrameWriter(out_path, W, H, fps)
        try:
            for i in range(n):
                t = _ease(i / (n - 1))
                if cam == "zoom_in":
                    s, dx, dy = 1 + (z - 1) * t, 0.0, 0.0
                elif cam == "zoom_out":
                    s, dx, dy = z - (z - 1) * t, 0.0, 0.0
                elif cam in ("pan_left", "pan_right", "pan_up", "pan_down"):
                    s = z
                    off = (t - 0.5) * 2  # -1 .. 1
                    mx, my = (W * (s - 1)) / 2, (H * (s - 1)) / 2
                    dx = {"pan_left": off * mx, "pan_right": -off * mx}.get(cam, 0.0)
                    dy = {"pan_up": off * my, "pan_down": -off * my}.get(cam, 0.0)
                else:  # static: tiny drift so it still feels alive
                    s, dx, dy = 1.02 + 0.01 * math.sin(2 * math.pi * i / n), 0.0, 0.0
                M = np.float32([[s, 0, (1 - s) * W / 2 + dx], [0, s, (1 - s) * H / 2 + dy]])
                frame = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                writer.write(frame)
        finally:
            writer.close()
        return out_path
