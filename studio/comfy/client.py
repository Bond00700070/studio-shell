"""HTTP client for a running ComfyUI instance.

ComfyUI exposes:
  POST /prompt        — submit a workflow graph; returns {"prompt_id": ...}
  GET  /history/<id>  — full record once execution finishes
  GET  /system_stats  — health / GPU info
  GET  /view?filename=...&type=output  — download an output file

The client does HTTP only — WebSocket progress streaming is left to a
small `wait` helper that polls history. The polling fallback works fine
for our queue worker (we already have a job-level state machine) and
keeps tests synchronous.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional

import httpx


class ComfyError(RuntimeError):
    pass


@dataclass
class PromptResult:
    prompt_id: str
    outputs: list[dict]
    raw_history: dict


class ComfyClient:
    def __init__(self, base_url: str, client: httpx.Client | None = None):
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=httpx.Timeout(120))

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    # --- health ------------------------------------------------------------

    def is_alive(self) -> bool:
        try:
            r = self._client.get(self.base_url + "/system_stats", timeout=2.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    # --- workflow submission ----------------------------------------------

    def submit(self, graph: dict, *, client_id: str = "studio") -> str:
        body = {"prompt": graph, "client_id": client_id}
        r = self._client.post(self.base_url + "/prompt", json=body)
        if r.status_code != 200:
            raise ComfyError(f"submit failed: {r.status_code}: {r.text}")
        data = r.json()
        prompt_id = data.get("prompt_id")
        if not prompt_id:
            raise ComfyError(f"submit missing prompt_id: {data}")
        return prompt_id

    def history(self, prompt_id: str) -> dict | None:
        r = self._client.get(self.base_url + f"/history/{prompt_id}")
        if r.status_code != 200:
            raise ComfyError(f"history failed: {r.status_code}: {r.text}")
        data = r.json()
        return data.get(prompt_id)

    def wait(self, prompt_id: str, *, poll_s: float = 1.0,
             timeout_s: float = 1800.0,
             clock: Optional[Any] = None) -> PromptResult:
        """Poll /history until the prompt completes.

        ``clock`` is an injectable {time, sleep} pair for tests; the default
        uses ``time``."""
        clock = clock or time
        deadline = clock.time() + timeout_s
        while clock.time() < deadline:
            hist = self.history(prompt_id)
            if hist is None:
                clock.sleep(poll_s)
                continue
            status = hist.get("status", {}) or {}
            completed = bool(status.get("completed"))
            if completed:
                outputs = self._gather_outputs(hist)
                return PromptResult(prompt_id=prompt_id, outputs=outputs,
                                    raw_history=hist)
            error = status.get("status_str")
            if error == "error":
                raise ComfyError(f"prompt {prompt_id} failed: {hist}")
            clock.sleep(poll_s)
        raise ComfyError(f"prompt {prompt_id} timed out after {timeout_s}s")

    @staticmethod
    def _gather_outputs(hist: dict) -> list[dict]:
        outputs = hist.get("outputs", {}) or {}
        files: list[dict] = []
        for node_id, payload in outputs.items():
            for kind in ("images", "gifs", "videos"):
                for f in payload.get(kind, []) or []:
                    files.append({
                        "node": node_id,
                        "kind": kind,
                        "filename": f.get("filename"),
                        "subfolder": f.get("subfolder", ""),
                        "type": f.get("type", "output"),
                    })
        return files

    # --- file download -----------------------------------------------------

    def view_url(self, filename: str, *, subfolder: str = "",
                 type_: str = "output") -> str:
        from urllib.parse import urlencode
        qs = urlencode({"filename": filename, "subfolder": subfolder,
                        "type": type_})
        return f"{self.base_url}/view?{qs}"

    def download(self, filename: str, *, subfolder: str = "",
                 type_: str = "output") -> bytes:
        url = self.view_url(filename, subfolder=subfolder, type_=type_)
        r = self._client.get(url)
        if r.status_code != 200:
            raise ComfyError(f"download failed: {r.status_code}")
        return r.content
