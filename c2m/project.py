"""A project = one comic -> one movie. All work is saved on disk so runs can resume."""
from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path


def slugify(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return s or f"project_{int(time.time())}"


class Project:
    SUBDIRS = ["pages", "panels", "keyframes", "clips", "audio", "shots", "characters", "output"]

    def __init__(self, root: str | Path):
        self.root = Path(root)
        for d in self.SUBDIRS:
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "state.json"
        self.state = self._load()

    # ---------- creation ----------
    @classmethod
    def create(cls, projects_dir: str | Path, name: str) -> "Project":
        return cls(Path(projects_dir) / slugify(name))

    @staticmethod
    def list_all(projects_dir: str | Path) -> list[str]:
        p = Path(projects_dir)
        if not p.exists():
            return []
        return sorted(d.name for d in p.iterdir() if (d / "state.json").exists())

    # ---------- state ----------
    def _load(self) -> dict:
        if self.state_path.exists():
            with open(self.state_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"name": self.root.name, "pages": [], "panels": [], "shots": [],
                "characters": [], "continue_from": None, "steps_done": []}

    def save(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2, ensure_ascii=False)
        tmp.replace(self.state_path)

    def mark_done(self, step: str) -> None:
        if step not in self.state["steps_done"]:
            self.state["steps_done"].append(step)
        self.save()

    def clear_from(self, step: str, order: list[str]) -> None:
        """Forget a step and every step after it (used when the user edits something)."""
        if step in order:
            later = set(order[order.index(step):])
            self.state["steps_done"] = [s for s in self.state["steps_done"] if s not in later]
            self.save()

    def done(self, step: str) -> bool:
        return step in self.state["steps_done"]

    # ---------- paths ----------
    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    @property
    def final_video(self) -> Path:
        return self.root / "output" / "movie.mp4"

    @property
    def last_frame(self) -> Path:
        return self.root / "output" / "last_frame.png"

    def reset_dir(self, sub: str) -> Path:
        d = self.root / sub
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
        return d
