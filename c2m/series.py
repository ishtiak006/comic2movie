"""Series mode: make several episodes from one comic, one after another.

Each episode is its own project (<series>_ep<N>). Finished episodes are skipped,
and a half-finished one resumes where it stopped.
"""
from __future__ import annotations

import glob
import logging
import os
import shutil
from pathlib import Path

import yaml

from . import pipeline, story
from .characters import add_character
from .config import apply_language, deep_merge
from .ingest import parse_pages
from .project import slugify

log = logging.getLogger("c2m")


def load_series(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_comic(series: dict, given: str | None = None) -> str:
    if given and Path(given).exists():
        return given
    name = series.get("source", "")
    roots = ["/kaggle/input", str(Path.cwd()), str(Path.cwd() / "comics")]
    hits = []
    for r in roots:
        hits += glob.glob(os.path.join(r, "**", name), recursive=True) if name else []
    if not hits:
        for r in roots[:1]:
            hits += glob.glob(os.path.join(r, "**", "*.pdf"), recursive=True)
    if not hits:
        raise FileNotFoundError(f"Comic '{name}' not found. Add it to the notebook (Add Input) or pass --comic.")
    return hits[0]


def _crop_refs(pdf: str, chars: list[dict], out_dir: Path, dpi: int = 200) -> dict:
    import pymupdf
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf)
    paths = {}
    for c in chars:
        if "page" not in c or "box" not in c:
            continue
        page = doc[int(c["page"]) - 1]
        pix = page.get_pixmap(matrix=pymupdf.Matrix(dpi / 72, dpi / 72), alpha=False)
        im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        x0, y0, x1, y1 = c["box"]
        W, H = im.size
        p = out_dir / f"{slugify(c['name'])}.png"
        im.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H))).save(p)
        paths[c["name"]] = str(p)
    return paths


def _drop_skipped(proj, ep: dict, page_numbers: list[int]) -> None:
    regions = ep.get("skip_regions") or []
    if not regions:
        return
    import cv2

    keep_ids = set()
    for p in proj.state["panels"]:
        pno = page_numbers[p["page"]]
        img = cv2.imread(proj.state["pages"][p["page"]])
        H, W = img.shape[:2]
        x0, y0, x1, y1 = p["bbox"]
        cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
        hit = any(r["page"] == pno and r["box"][0] <= cx <= r["box"][2] and r["box"][1] <= cy <= r["box"][3]
                  for r in regions)
        if not hit:
            keep_ids.add(p["id"])
    before = len(proj.state["shots"])
    proj.state["shots"] = [s for s in proj.state["shots"] if s["panel_id"] in keep_ids]
    proj.save()
    log.info("Skipped %d panel(s) by skip_regions", before - len(proj.state["shots"]))


def make_episode(series: dict, ep: dict, comic: str, cfg: dict, out_dir: Path, force: bool = False) -> str:
    base = slugify(series.get("title", "series"))[:40]
    name = f"{base}_ep{ep['id']}"
    final = out_dir / f"{base}_ep{ep['id']}.mp4"
    if final.exists() and not force:
        log.info("Episode %s already done: %s", ep["id"], final)
        return str(final)
    cfg = apply_language(deep_merge(cfg, {"language": series.get("language", "en"),
                                          "comic": {"pages": ep.get("pages", "")}}))
    proj = pipeline.new_project(cfg, name)
    proj.state["language"] = series.get("language", "en")

    if not proj.done("read"):
        log.info("=== Episode %s: %s (pages %s) ===", ep["id"], ep.get("title", ""), ep.get("pages"))
        pipeline.read_comic(proj, [comic], cfg)
        wanted = sorted(parse_pages(ep.get("pages")) or range(1, len(proj.state["pages"]) + 1))
        _drop_skipped(proj, ep, wanted)
        refs = _crop_refs(comic, series.get("characters", []), proj.path("characters", "_src"))
        for c in series.get("characters", []):
            add_character(proj, c["name"], [refs[c["name"]]] if c["name"] in refs else [],
                          c.get("voice"), c.get("description", ""))
        if story.gemini_available():
            pipeline.ai_enhance(proj, cfg)
        else:
            log.info("No GEMINI_API_KEY: dialogue will be read by OCR and spoken by the narrator voice")
        proj.mark_done("read")

    movie = pipeline.render(proj, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(movie, final)
    srt = Path(movie).with_suffix(".srt")
    if srt.exists():
        shutil.copy(srt, final.with_suffix(".srt"))
    log.info("Episode %s saved: %s", ep["id"], final)
    return str(final)


def run_series(path: str, cfg: dict, episodes: str | None = None, comic: str | None = None,
               out_dir: str = "movies", force: bool = False) -> list[str]:
    series = load_series(path)
    comic_path = find_comic(series, comic)
    wanted = parse_pages(episodes)  # same "1-3,5" syntax
    eps = [e for e in series["episodes"] if not wanted or int(e["id"]) in wanted]
    done = []
    for ep in eps:
        try:
            done.append(make_episode(series, ep, comic_path, cfg, Path(out_dir), force))
        except Exception:
            log.exception("Episode %s failed; continuing with the next one", ep["id"])
    return done
