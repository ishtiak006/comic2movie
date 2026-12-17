"""Step 2: find panels on each page and put them in reading order.

Works on CPU. Method: recursive "XY-cut" along gutters (the empty strips between
panels), with a contour-based fallback for irregular layouts.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _gutter_mask(gray: np.ndarray) -> np.ndarray:
    """True where a pixel looks like gutter/background colour."""
    h, w = gray.shape
    b = max(2, min(h, w) // 100)
    border = np.concatenate([gray[:b].ravel(), gray[-b:].ravel(), gray[:, :b].ravel(), gray[:, -b:].ravel()])
    bg = float(np.median(border))
    return np.abs(gray.astype(np.int16) - bg) < 28


def _runs(flags: np.ndarray, min_len: int):
    """Start/end of runs of True values at least min_len long."""
    runs, start = [], None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        elif not f and start is not None:
            if i - start >= min_len:
                runs.append((start, i))
            start = None
    if start is not None and len(flags) - start >= min_len:
        runs.append((start, len(flags)))
    return runs


def _trim(mask: np.ndarray, x0, y0, x1, y1):
    sub = ~mask[y0:y1, x0:x1]
    if sub.size == 0 or not sub.any():
        return None
    ys = np.where(sub.any(axis=1))[0]
    xs = np.where(sub.any(axis=0))[0]
    return x0 + xs[0], y0 + ys[0], x0 + xs[-1] + 1, y0 + ys[-1] + 1


def _xy_cut(mask, box, depth, min_gap, rtl, out):
    t = _trim(mask, *box)
    if t is None:
        return
    x0, y0, x1, y1 = t
    region = mask[y0:y1, x0:x1]
    if depth > 6 or region.shape[0] < 2 * min_gap or region.shape[1] < 2 * min_gap:
        out.append((x0, y0, x1, y1))
        return
    for axis in ("h", "v"):
        frac = region.mean(axis=1) if axis == "h" else region.mean(axis=0)
        gaps = _runs(frac > 0.985, min_gap)
        size = region.shape[0] if axis == "h" else region.shape[1]
        gaps = [g for g in gaps if g[0] > 0 and g[1] < size]
        if not gaps:
            continue
        cuts = [0] + [(a + b) // 2 for a, b in gaps] + [size]
        parts = list(zip(cuts[:-1], cuts[1:]))
        if axis == "v" and rtl:
            parts = parts[::-1]
        for a, b in parts:
            sub = (x0, y0 + a, x1, y0 + b) if axis == "h" else (x0 + a, y0, x0 + b, y1)
            _xy_cut(mask, sub, depth + 1, min_gap, rtl, out)
        return
    out.append((x0, y0, x1, y1))


def _contour_panels(mask, min_area, rtl):
    content = (~mask).astype(np.uint8) * 255
    content = cv2.morphologyEx(content, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(content, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w * h >= min_area:
            boxes.append((x, y, x + w, y + h))
    return _reading_order(boxes, rtl)


def _reading_order(boxes, rtl):
    """Group boxes into rows by vertical overlap, then sort each row left→right (or right→left)."""
    boxes = sorted(boxes, key=lambda b: b[1])
    rows: list[list] = []
    for b in boxes:
        for row in rows:
            ry0 = min(r[1] for r in row)
            ry1 = max(r[3] for r in row)
            overlap = min(ry1, b[3]) - max(ry0, b[1])
            if overlap > 0.5 * min(b[3] - b[1], ry1 - ry0):
                row.append(b)
                break
        else:
            rows.append([b])
    ordered = []
    for row in rows:
        ordered += sorted(row, key=lambda b: -b[0] if rtl else b[0])
    return ordered


_YOLO = "unset"


def _yolo_model():
    """YOLOv12 comic-panel detector (mosesb/best-comic-panel-detection). Handles photographed,
    curved or colourful pages far better than the gutter method. None if unavailable."""
    global _YOLO
    if _YOLO == "unset":
        _YOLO = None
        try:
            from huggingface_hub import hf_hub_download
            from ultralytics import YOLO

            path = hf_hub_download("mosesb/best-comic-panel-detection", "best.pt")
            _YOLO = YOLO(path)
        except Exception as e:  # no internet / not installed
            import logging

            logging.getLogger("c2m").warning("YOLO panel detector unavailable (%s); using basic detector", e)
    return _YOLO


def _yolo_panels(page_path, min_area, rtl, conf=0.25):
    model = _yolo_model()
    if model is None:
        return None
    res = model.predict(str(page_path), conf=conf, iou=0.5, imgsz=1024, verbose=False)[0]
    boxes = [tuple(int(v) for v in b) for b in res.boxes.xyxy.cpu().numpy().tolist()]
    boxes = [b for b in boxes if (b[2] - b[0]) * (b[3] - b[1]) >= min_area]
    # drop boxes mostly inside a bigger one (duplicates / nested detections)
    boxes.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    keep = []
    for b in boxes:
        area = (b[2] - b[0]) * (b[3] - b[1])
        if any(max(0, min(b[2], k[2]) - max(b[0], k[0])) * max(0, min(b[3], k[3]) - max(b[1], k[1])) > 0.7 * area
               for k in keep):
            continue
        keep.append(b)
    return _reading_order(keep, rtl)


def _drop_containers(boxes):
    """Remove boxes that wrap two or more other boxes (e.g. a whole-page box)."""
    def inside(a, b):  # a mostly inside b
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return ix > 0.8 * (a[2] - a[0]) * (a[3] - a[1])
    return [b for b in boxes if sum(1 for o in boxes if o is not b and inside(o, b)) < 2]


def detect_panels(page_path: str | Path, rtl: bool = False, min_panel_area: float = 0.02,
                  detector: str = "auto") -> list[tuple[int, int, int, int]]:
    boxes = None
    if detector in ("auto", "yolo"):
        img0 = cv2.imread(str(page_path))
        if img0 is not None:
            boxes = _yolo_panels(page_path, min_panel_area * img0.shape[0] * img0.shape[1], rtl)
    if not boxes:
        boxes = _cv_panels(page_path, rtl, min_panel_area)
    kept = _drop_containers(boxes)
    return kept or boxes


def _cv_panels(page_path, rtl=False, min_panel_area=0.02):
    img = cv2.imread(str(page_path))
    if img is None:
        raise ValueError(f"Cannot read image {page_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    mask = _gutter_mask(gray)
    min_gap = max(4, int(min(h, w) * 0.006))
    min_area = min_panel_area * h * w

    boxes: list = []
    _xy_cut(mask, (0, 0, w, h), 0, min_gap, rtl, boxes)
    boxes = [b for b in boxes if (b[2] - b[0]) * (b[3] - b[1]) >= min_area]

    if len(boxes) <= 1:
        alt = _contour_panels(mask, min_area, rtl)
        if len(alt) > 1:
            boxes = alt
    if not boxes:
        boxes = [(0, 0, w, h)]
    return [tuple(int(v) for v in b) for b in boxes]


def crop_panels(page_path: str | Path, boxes, out_dir: str | Path, page_idx: int, pad: int = 2) -> list[dict]:
    img = cv2.imread(str(page_path))
    h, w = img.shape[:2]
    out_dir = Path(out_dir)
    panels = []
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
        p = out_dir / f"p{page_idx:03d}_{i:02d}.png"
        cv2.imwrite(str(p), img[y0:y1, x0:x1])
        panels.append({"id": f"p{page_idx:03d}_{i:02d}", "page": page_idx, "order": i,
                       "bbox": [x0, y0, x1, y1], "image": str(p)})
    return panels


def draw_panels(page_path: str | Path, boxes, out_path: str | Path) -> str:
    """Preview image with numbered panel boxes."""
    img = cv2.imread(str(page_path))
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255), 4)
        cv2.putText(img, str(i + 1), (x0 + 10, y0 + 45), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)
    cv2.imwrite(str(out_path), img)
    return str(out_path)
