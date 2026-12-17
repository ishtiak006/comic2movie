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


def parse_pages(spec: str | None) -> set[int] | None:
    """'2-7,9' -> {2,3,4,5,6,7,9} (1-based page numbers). Empty -> None (all pages)."""
    if not spec or not str(spec).strip():
        return None
    out: set[int] = set()
    for part in str(spec).replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def load_comic(inputs: list[str | Path], out_dir: str | Path, pdf_dpi: int = 150,
               pages_spec: str | None = None) -> list[str]:
    """Return a list of page image paths, in order. pages_spec like '2-7' keeps only those pages."""
    wanted = parse_pages(pages_spec)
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
            for pno, page in enumerate(doc):
                if wanted and (pno + 1) not in wanted:
                    continue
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
    if wanted and not any(f.suffix.lower() == ".pdf" for f in files):
        pages = [p for i, p in enumerate(pages) if (i + 1) in wanted]
    if not pages:
        raise ValueError("No comic pages found. Upload a PDF, CBZ, ZIP or image files.")
    return pages
