"""Command-line use (no browser needed).

Examples:
  python cli.py make my_comic.pdf --name episode1
  python cli.py make page1.png page2.png --name episode2 --continue-from episode1 --backend ltx
"""
from __future__ import annotations

import argparse
import logging

from c2m import pipeline
from c2m.config import load_config


def main():
    ap = argparse.ArgumentParser(description="Comic2Movie")
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make", help="comic -> movie in one go")
    mk.add_argument("files", nargs="+")
    mk.add_argument("--name", default="my_movie")
    mk.add_argument("--continue-from", default=None, help="name of a previous project (sequel)")
    mk.add_argument("--backend", default=None, help="auto | kenburns | ltx | wan | cogvideox")
    mk.add_argument("--language", default=None, help="en | hi | bn")
    mk.add_argument("--pages", default=None, help='pages to use, e.g. "2-7"')
    mk.add_argument("--rtl", action="store_true", help="manga reading order (right to left)")
    mk.add_argument("--music", default=None, help="background music file")
    mk.add_argument("--ai-music", action="store_true")
    mk.add_argument("--gemini", action="store_true", help="use Gemini to write the shot list")
    mk.add_argument("--height", type=int, default=None, help="output height: 720 or 1080")
    mk.add_argument("--config", default=None)
    se = sub.add_parser("series", help="make the episodes of a series, one by one")
    se.add_argument("series_file")
    se.add_argument("--episodes", default=None, help='which episodes, e.g. "1" or "1-3" (default: all)')
    se.add_argument("--comic", default=None, help="path to the comic file")
    se.add_argument("--out", default="movies")
    se.add_argument("--steps", type=int, default=None)
    se.add_argument("--backend", default=None)
    se.add_argument("--height", type=int, default=None)
    se.add_argument("--force", action="store_true")
    se.add_argument("--config", default=None)
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for _n in ("httpx", "httpcore", "urllib3", "huggingface_hub", "filelock"):
        logging.getLogger(_n).setLevel(logging.WARNING)
    ov: dict = {}
    if a.cmd == "series":
        from c2m.series import run_series

        if a.backend:
            ov.setdefault("animate", {})["backend"] = a.backend
        if a.steps:
            ov.setdefault("animate", {})["steps"] = a.steps
        if a.height:
            ov.setdefault("video", {})["output_height"] = a.height
        done = run_series(a.series_file, load_config(a.config, ov), a.episodes, a.comic, a.out, a.force)
        print("\nFinished episodes:\n" + "\n".join(done))
        return
    if a.backend:
        ov.setdefault("animate", {})["backend"] = a.backend
    if a.rtl:
        ov.setdefault("comic", {})["reading_order"] = "rtl"
    if a.height:
        ov.setdefault("video", {})["output_height"] = a.height
    if a.language:
        ov["language"] = a.language
    if a.pages:
        ov.setdefault("comic", {})["pages"] = a.pages
    cfg = load_config(a.config, ov)

    proj = pipeline.new_project(cfg, a.name, a.continue_from)
    pipeline.read_comic(proj, a.files, cfg)
    if a.gemini:
        pipeline.ai_enhance(proj, cfg)
    out = pipeline.render(proj, cfg, music_file=a.music, ai_music=a.ai_music)
    print("\nMovie saved to:", out)


if __name__ == "__main__":
    main()
