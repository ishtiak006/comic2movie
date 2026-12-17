"""Draw a tiny 2-page sample comic (for testing without a real comic)."""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def font(size):
    for f in ["DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "arial.ttf"]:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def bubble(d, x, y, text, f):
    w = int(d.textlength(text, font=f)) + 40
    d.ellipse([x, y, x + w, y + 80], fill="white", outline="black", width=4)
    d.polygon([(x + 40, y + 70), (x + 70, y + 75), (x + 30, y + 120)], fill="white", outline="black")
    d.text((x + 20, y + 25), text, fill="black", font=f)


def scene(d, box, sky, hero_x, text, f):
    x0, y0, x1, y1 = box
    d.rectangle(box, fill=sky, outline="black", width=6)
    d.rectangle([x0 + 6, y1 - (y1 - y0) // 4, x1 - 6, y1 - 6], fill=(90, 160, 80))
    cx = x0 + int((x1 - x0) * hero_x)
    gy = y1 - (y1 - y0) // 4
    d.ellipse([cx - 40, gy - 230, cx + 40, gy - 150], fill=(250, 210, 170), outline="black", width=3)
    d.rectangle([cx - 45, gy - 150, cx + 45, gy - 40], fill=(200, 40, 40), outline="black", width=3)
    d.rectangle([cx - 40, gy - 40, cx - 8, gy], fill=(40, 40, 120))
    d.rectangle([cx + 8, gy - 40, cx + 40, gy], fill=(40, 40, 120))
    d.ellipse([x1 - 180, y0 + 30, x1 - 90, y0 + 120], fill=(255, 230, 80))
    if text:
        bubble(d, x0 + 30, y0 + 30, text, f)


def make(out_dir: str):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    f = font(30)
    W, H, g = 1200, 1700, 30
    pages = [
        [((g, g, W - g, 560), (140, 190, 255), 0.3, "What a morning!"),
         ((g, 560 + g, W // 2 - g // 2, 1100), (255, 200, 150), 0.5, "Let's go!"),
         ((W // 2 + g // 2, 560 + g, W - g, 1100), (255, 170, 120), 0.6, ""),
         ((g, 1100 + g, W - g, H - g), (60, 60, 120), 0.7, "The city awaits...")],
        [((g, g, W // 2 - g // 2, 800), (180, 220, 255), 0.4, "Hello?"),
         ((W // 2 + g // 2, g, W - g, 800), (200, 255, 200), 0.5, ""),
         ((g, 800 + g, W - g, H - g), (255, 220, 120), 0.5, "See you next time!")],
    ]
    paths = []
    for i, panels in enumerate(pages):
        img = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(img)
        for box, sky, hx, txt in panels:
            scene(d, box, sky, hx, txt, f)
        p = out / f"sample_page_{i+1}.png"
        img.save(p)
        paths.append(str(p))
    return paths


if __name__ == "__main__":
    print(make(sys.argv[1] if len(sys.argv) > 1 else "tests/sample_comic"))
