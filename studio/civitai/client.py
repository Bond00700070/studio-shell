"""Minimal CivitAI HTTP client — model lookup + signed download.

Keeps surface area tiny: get model metadata, get version metadata, stream
download. The content-policy gate runs *before* the download starts.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import httpx

from .gate import ContentPolicy, PolicyDecision, classify, enforce


CIVITAI_BASE = "https://civitai.com/api/v1"


@dataclass
class ModelVersion:
    model_id: int
    version_id: int
    file_url: str
    file_name: str
    size_kb: float


class CivitAIClient:
    """Reads metadata and downloads model files with content-policy enforcement."""

    def __init__(
        self,
        token: str | None = None,
        base_url: str = CIVITAI_BASE,
        client: httpx.Client | None = None,
    ):
        self.token = token
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=httpx.Timeout(60))

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    # --- metadata ----------------------------------------------------------

    def get_model(self, model_id: int) -> dict:
        return self._json(f"/models/{model_id}")

    def get_version(self, version_id: int) -> dict:
        return self._json(f"/model-versions/{version_id}")

    # --- policy + download -------------------------------------------------

    def classify(self, model_id: int, version_id: int | None = None) -> PolicyDecision:
        model = self.get_model(model_id)
        version = self.get_version(version_id) if version_id else None
        return classify(model, version)

    def download(
        self,
        model_id: int,
        version_id: int,
        dest_dir: Path,
        *,
        allow_mature: bool,
    ) -> Path:
        """Download a model version to dest_dir. Raises PolicyError if the
        gate refuses the model or it requires mature opt-in."""
        model = self.get_model(model_id)
        version = self.get_version(version_id)
        enforce(model, version, allow_mature=allow_mature)

        version_obj = self._extract_version(model, version_id, version)
        dest_dir.mkdir(parents=True, exist_ok=True)
        out_path = dest_dir / version_obj.file_name
        self._stream_to(version_obj.file_url, out_path)
        return out_path

    # --- internals ---------------------------------------------------------

    def _json(self, path: str) -> dict:
        r = self._client.get(self.base_url + path, headers=self._headers())
        r.raise_for_status()
        return r.json()

    def _headers(self) -> dict:
        h: dict[str, str] = {"User-Agent": "lowvram-studio/0.1"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        return h

    def _stream_to(self, url: str, dest: Path) -> None:
        # Use a temp filename and rename atomically.
        tmp = dest.with_suffix(dest.suffix + ".part")
        with self._client.stream("GET", url, headers=self._headers(), follow_redirects=True) as resp:
            resp.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in resp.iter_bytes():
                    if chunk:
                        f.write(chunk)
        os.replace(tmp, dest)

    @staticmethod
    def _extract_version(model: dict, version_id: int, version: dict) -> ModelVersion:
        files = version.get("files") or []
        if not files:
            raise ValueError(f"version {version_id} has no files")
        primary = next((f for f in files if f.get("primary")), files[0])
        return ModelVersion(
            model_id=int(model.get("id", 0)),
            version_id=version_id,
            file_url=primary["downloadUrl"],
            file_name=primary["name"],
            size_kb=float(primary.get("sizeKB", 0.0)),
        )


__all__ = ["CivitAIClient", "ModelVersion", "ContentPolicy", "PolicyDecision"]
