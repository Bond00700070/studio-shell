"""Studio configuration — paths, ComfyUI host, default backend, etc.

Reads ~/.config/lowvram-studio/config.toml on top of built-in defaults. All
fields are optional; the constructor fills sensible values.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    import tomllib  # py3.11+
except ImportError:  # pragma: no cover - py3.10
    import tomli as tomllib  # type: ignore


def default_root() -> Path:
    """Where the studio keeps its on-disk state by default."""
    env = os.environ.get("LOWVRAM_STUDIO_HOME")
    if env:
        return Path(env)
    return Path.home() / ".lowvram-studio"


@dataclass
class StudioConfig:
    root: Path = field(default_factory=default_root)
    comfy_host: str = "127.0.0.1"
    comfy_port: int = 8188
    comfy_install_dir: Path | None = None
    civitai_token: str | None = None
    huggingface_token: str | None = None
    allow_mature: bool = False
    agent_backend: str = "echo"
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    openai_base_url: str | None = None

    @property
    def outputs_dir(self) -> Path:
        return self.root / "outputs"

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def db_path(self) -> Path:
        return self.root / "queue.sqlite3"

    @property
    def comfy_url(self) -> str:
        return f"http://{self.comfy_host}:{self.comfy_port}"

    @property
    def comfy_ws_url(self) -> str:
        return f"ws://{self.comfy_host}:{self.comfy_port}/ws"

    def ensure_dirs(self) -> None:
        for p in (self.root, self.outputs_dir, self.models_dir):
            p.mkdir(parents=True, exist_ok=True)


def load(path: Path | None = None) -> StudioConfig:
    """Load config, layering a TOML file (if present) on top of defaults."""
    cfg = StudioConfig()
    if path is None:
        path = cfg.root / "config.toml"
    if path.exists():
        data = tomllib.loads(path.read_text())
        _apply(cfg, data)
    return cfg


def _apply(cfg: StudioConfig, data: dict) -> None:
    if "studio" in data:
        s = data["studio"]
        if "root" in s:
            cfg.root = Path(s["root"]).expanduser()
        if "allow_mature" in s:
            cfg.allow_mature = bool(s["allow_mature"])
    if "comfy" in data:
        c = data["comfy"]
        cfg.comfy_host = c.get("host", cfg.comfy_host)
        cfg.comfy_port = int(c.get("port", cfg.comfy_port))
        if "install_dir" in c:
            cfg.comfy_install_dir = Path(c["install_dir"]).expanduser()
    if "civitai" in data:
        cfg.civitai_token = data["civitai"].get("token")
    if "huggingface" in data:
        cfg.huggingface_token = data["huggingface"].get("token")
    if "agent" in data:
        a = data["agent"]
        cfg.agent_backend = a.get("backend", cfg.agent_backend)
        cfg.anthropic_api_key = a.get("anthropic_api_key", cfg.anthropic_api_key)
        cfg.openai_api_key = a.get("openai_api_key", cfg.openai_api_key)
        cfg.openai_base_url = a.get("openai_base_url", cfg.openai_base_url)
