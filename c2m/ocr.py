"""Step 3: read speech-bubble text inside each panel (EasyOCR, optional)."""
from __future__ import annotations

import logging

log = logging.getLogger("c2m")
_READER = None


def get_reader(languages=("en",)):
    global _READER
    if _READER is None:
        import easyocr

        from .config import has_gpu

        _READER = easyocr.Reader(list(languages), gpu=has_gpu(), verbose=False)
    return _READER


def ocr_available() -> bool:
    try:
        import easyocr  # noqa: F401

        return True
    except Exception:
        return False


def _group_lines(items, gap_factor=1.6):
    """Merge nearby OCR line boxes into bubbles."""
    groups: list[dict] = []
    for box, text, conf in sorted(items, key=lambda t: (t[0][1], t[0][0])):
        x0, y0, x1, y1 = box
        lh = y1 - y0
        for g in groups:
            gx0, gy0, gx1, gy1 = g["bbox"]
            near_v = y0 - gy1 < gap_factor * lh and y1 > gy0 - lh
            near_h = x0 < gx1 + lh and x1 > gx0 - lh
            if near_v and near_h:
                g["bbox"] = [min(gx0, x0), min(gy0, y0), max(gx1, x1), max(gy1, y1)]
                g["text"] += " " + text
                g["lines"].append(box)
                break
        else:
            groups.append({"bbox": [x0, y0, x1, y1], "text": text, "lines": [box], "conf": conf})
    return groups


def read_text(panel_image: str, languages=("en",), min_conf: float = 0.3) -> list[dict]:
    """Return a list of {bbox, text, lines} bubbles for one panel."""
    reader = get_reader(languages)
    res = reader.readtext(panel_image, paragraph=False)
    items = []
    for pts, text, conf in res:
        if conf < min_conf or not text.strip():
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        items.append(([int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))], text.strip(), float(conf)))
    groups = _group_lines(items)
    for g in groups:
        g["text"] = " ".join(g["text"].split())
    return groups
