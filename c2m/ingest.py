"""Step 1: read a comic (PDF, CBZ/ZIP, CBR, images or a folder) into page images."""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

from PIL import Image

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def _save_page(img: Image.Image, out_dir: Path, idx: int) -> str:
    img = img.convert("RGB")
    p = out_dir / f"page_{idx:03d}.png"
    img.save(p)
    return str(p)


def load_comic(inputs: list[str | Path], out_dir: str | Path, pdf_dpi: int = 150) -> list[str]:
    """Return a list of page image paths, in order."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pages: list[str] = []

    files: list[Path] = []
    for item in inputs:
        item = Path(item)
        if item.is_dir():
            files += sorted((f for f in item.rglob("*") if f.is_file()), key=lambda f: _natural_key(str(f)))
        else:
            files.append(item)
    if len(files) > 1 and all(f.suffix.lower() in IMAGE_EXT for f in files):
        files = sorted(files, key=lambda f: _natural_key(f.name))

    for f in files:
        ext = f.suffix.lower()
        if ext == ".pdf":
            import pymupdf

            doc = pymupdf.open(str(f))
            zoom = pdf_dpi / 72.0
            for page in doc:
                pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                pages.append(_save_page(img, out_dir, len(pages)))
        elif ext in {".cbz", ".zip"}:
            with zipfile.ZipFile(f) as z:
                names = sorted((n for n in z.namelist()
                                if Path(n).suffix.lower() in IMAGE_EXT and not n.startswith("__MACOSX")),
                               key=_natural_key)
                for n in names:
                    with z.open(n) as fh:
                        pages.append(_save_page(Image.open(fh), out_dir, len(pages)))
        elif ext == ".cbr":
            try:
                import rarfile
            except ImportError as e:
                raise RuntimeError("CBR files need 'pip install rarfile' and unrar. Convert to CBZ or PDF instead.") from e
            with rarfile.RarFile(f) as r:
                names = sorted((n for n in r.namelist() if Path(n).suffix.lower() in IMAGE_EXT), key=_natural_key)
                for n in names:
                    with r.open(n) as fh:
                        pages.append(_save_page(Image.open(fh), out_dir, len(pages)))
        elif ext in IMAGE_EXT:
            pages.append(_save_page(Image.open(f), out_dir, len(pages)))
    if not pages:
        raise ValueError("No comic pages found. Upload a PDF, CBZ, ZIP or image files.")
    return pages
