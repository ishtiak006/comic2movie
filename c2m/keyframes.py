"""Step 5: make a clean 16:9 keyframe from each panel.

- removes speech bubbles / text (so words don't wobble when animated)
- fits the panel into a 16:9 frame (crop if close, otherwise blurred background fill)
"""
from __future__ import annotations

import cv2
import numpy as np


def _bubble_mask(img: np.ndarray, box, mode: str) -> np.ndarray:
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    x0, y0, x1, y1 = [int(v) for v in box]
    pad = max(3, (y1 - y0) // 6)
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    if mode == "text":
        mask[y0:y1, x0:x1] = 255
        return mask
    # bubble: flood-fill the light area that surrounds the text
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    light = (gray > 190).astype(np.uint8)
    ff = np.zeros((h + 2, w + 2), np.uint8)
    filled = light.copy()
    for sx in np.linspace(x0, x1 - 1, 7).astype(int):
        for sy in (y0, (y0 + y1) // 2, y1 - 1):
            if light[sy, sx]:
                cv2.floodFill(filled, ff, (int(sx), int(sy)), 2)
    region = (filled == 2).astype(np.uint8) * 255
    if region.sum() / 255 > 0.35 * h * w:  # flooded the whole background: fall back to text box
        region[:] = 0
    region[y0:y1, x0:x1] = 255
    region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    region = cv2.dilate(region, np.ones((11, 11), np.uint8))  # cover the bubble outline
    return region


def remove_text(img: np.ndarray, text_boxes: list[dict], mode: str = "bubble") -> np.ndarray:
    if mode == "none" or not text_boxes:
        return img
    mask = np.zeros(img.shape[:2], np.uint8)
    for tb in text_boxes:
        mask |= _bubble_mask(img, tb["bbox"], mode)
    if not mask.any():
        return img
    lama = _lama()
    if lama is not None:
        from PIL import Image

        out = lama(Image.fromarray(img[:, :, ::-1]), Image.fromarray(mask))
        out = np.asarray(out)[:, :, ::-1]
        return np.ascontiguousarray(out[: img.shape[0], : img.shape[1]])
    return _soft_inpaint(img, mask)


_LAMA = "unset"


def _lama():
    """LaMa inpainting (much cleaner) when installed and a GPU is present."""
    global _LAMA
    if _LAMA == "unset":
        _LAMA = None
        try:
            from .config import has_gpu

            if has_gpu():
                from simple_lama_inpainting import SimpleLama

                _LAMA = SimpleLama()
        except Exception:
            _LAMA = None
    return _LAMA


def _soft_inpaint(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """CPU fallback: inpaint at quarter size (smoother on big areas) and blend back softly."""
    h, w = img.shape[:2]
    s = 4
    small = cv2.resize(img, (max(1, w // s), max(1, h // s)), interpolation=cv2.INTER_AREA)
    msmall = cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    msmall = cv2.dilate(msmall, np.ones((3, 3), np.uint8))
    filled = cv2.inpaint(small, msmall, 9, cv2.INPAINT_TELEA)
    filled = cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC)
    alpha = cv2.GaussianBlur(mask, (0, 0), 3).astype(np.float32)[:, :, None] / 255.0
    return (img * (1 - alpha) + filled * alpha).astype(np.uint8)


def fit_16x9(img: np.ndarray, W: int, H: int) -> np.ndarray:
    h, w = img.shape[:2]
    target = W / H
    ar = w / h
    if 0.8 * target <= ar <= 1.25 * target:  # close enough: cover-crop
        s = max(W / w, H / h)
        r = cv2.resize(img, (int(w * s + 0.5), int(h * s + 0.5)), interpolation=cv2.INTER_LANCZOS4)
        y = (r.shape[0] - H) // 2
        x = (r.shape[1] - W) // 2
        return r[y:y + H, x:x + W]
    # blurred, darkened background (computed at quarter size for speed)
    s_bg = max(W / w, H / h)
    small = cv2.resize(img, (max(1, int(w * s_bg / 4)), max(1, int(h * s_bg / 4))), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 6)
    bg = cv2.resize(small, (int(w * s_bg + 0.5), int(h * s_bg + 0.5)), interpolation=cv2.INTER_LINEAR)
    y = (bg.shape[0] - H) // 2
    x = (bg.shape[1] - W) // 2
    bg = cv2.convertScaleAbs(bg[y:y + H, x:x + W], alpha=0.55)
    s = min(W / w, H / h)
    fg = cv2.resize(img, (int(w * s + 0.5), int(h * s + 0.5)), interpolation=cv2.INTER_LANCZOS4)
    fy = (H - fg.shape[0]) // 2
    fx = (W - fg.shape[1]) // 2
    bg[fy:fy + fg.shape[0], fx:fx + fg.shape[1]] = fg
    return bg


def make_keyframe(panel_image: str, text_boxes: list[dict], out_path: str, W: int, H: int,
                  remove_mode: str = "bubble") -> str:
    img = cv2.imread(panel_image)
    img = remove_text(img, text_boxes, remove_mode)
    frame = fit_16x9(img, W, H)
    cv2.imwrite(out_path, frame)
    return out_path
