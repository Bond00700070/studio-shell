"""Gallery: scans the outputs dir, records per-file metadata in sidecar
JSON files (`<file>.studio.json`), and serves an index.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, List, Optional


SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".webm"}


@dataclass
class GalleryEntry:
    path: Path
    size_bytes: int
    mtime: float
    workflow: Optional[str] = None
    prompt: Optional[str] = None
    params: dict = field(default_factory=dict)
    sidecar_path: Optional[Path] = None


def _sidecar_for(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".studio.json")


def write_sidecar(path: Path, *, workflow: str, prompt: str,
                  params: dict) -> Path:
    s = _sidecar_for(path)
    payload = {"workflow": workflow, "prompt": prompt, "params": params}
    s.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return s


def read_sidecar(path: Path) -> dict:
    s = _sidecar_for(path)
    if not s.exists():
        return {}
    try:
        return json.loads(s.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


class Gallery:
    def __init__(self, root: Path):
        self.root = Path(root)

    def list(self, *, limit: int = 200) -> List[GalleryEntry]:
        if not self.root.exists():
            return []
        entries: list[GalleryEntry] = []
        for p in self.root.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix.lower() not in SUPPORTED_EXTS:
                continue
            if p.name.endswith(".studio.json"):
                continue
            stat = p.stat()
            meta = read_sidecar(p)
            entries.append(GalleryEntry(
                path=p,
                size_bytes=stat.st_size,
                mtime=stat.st_mtime,
                workflow=meta.get("workflow"),
                prompt=meta.get("prompt"),
                params=meta.get("params", {}),
                sidecar_path=_sidecar_for(p) if meta else None,
            ))
        entries.sort(key=lambda e: e.mtime, reverse=True)
        return entries[:limit]

    def by_workflow(self, workflow: str) -> List[GalleryEntry]:
        return [e for e in self.list() if e.workflow == workflow]
