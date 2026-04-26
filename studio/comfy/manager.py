"""ComfyUI subprocess manager.

This is a thin wrapper around `python main.py --port <p>` against a
ComfyUI install on disk. It launches the process, waits for `/system_stats`
to come up, and shuts it down cleanly on stop().
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .client import ComfyClient


@dataclass
class ComfyManagerConfig:
    install_dir: Path
    host: str = "127.0.0.1"
    port: int = 8188
    python: str = sys.executable
    extra_args: tuple[str, ...] = ()


class ComfyManager:
    """Owns a ComfyUI subprocess. start()/stop() are idempotent."""

    def __init__(self, cfg: ComfyManagerConfig):
        self.cfg = cfg
        self._proc: Optional[subprocess.Popen[bytes]] = None

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def base_url(self) -> str:
        return f"http://{self.cfg.host}:{self.cfg.port}"

    def start(self, *, wait_seconds: float = 60.0) -> None:
        if self.running:
            return
        main_py = self.cfg.install_dir / "main.py"
        if not main_py.exists():
            raise FileNotFoundError(
                f"ComfyUI not installed at {self.cfg.install_dir} "
                "(no main.py). Run `studio install` first."
            )
        cmd = [
            self.cfg.python, str(main_py),
            "--listen", self.cfg.host,
            "--port", str(self.cfg.port),
            *self.cfg.extra_args,
        ]
        self._proc = subprocess.Popen(
            cmd, cwd=str(self.cfg.install_dir),
            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        )
        self._wait_until_alive(wait_seconds)

    def stop(self, *, timeout: float = 30.0) -> None:
        if not self.running:
            self._proc = None
            return
        proc = self._proc
        assert proc is not None
        try:
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
        finally:
            self._proc = None

    def _wait_until_alive(self, wait_seconds: float) -> None:
        client = ComfyClient(self.base_url)
        try:
            deadline = time.time() + wait_seconds
            while time.time() < deadline:
                if not self.running:
                    raise RuntimeError("ComfyUI exited before becoming ready")
                if client.is_alive():
                    return
                time.sleep(1.0)
            raise TimeoutError(
                f"ComfyUI did not become ready within {wait_seconds}s"
            )
        finally:
            client.close()
