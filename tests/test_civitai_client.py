"""CivitAI HTTP client tests via httpx.MockTransport.

We are testing the *plumbing*: that the policy gate runs before any
download bytes flow, that auth headers go on the wire, and that the
client refuses things it should.
"""
from __future__ import annotations

import httpx
import pytest

from studio.civitai.client import CivitAIClient
from studio.civitai.gate import PolicyError


def _make_client(handler, token=None):
    transport = httpx.MockTransport(handler)
    return CivitAIClient(token=token, base_url="https://civitai.com/api/v1",
                         client=httpx.Client(transport=transport))


def test_get_model_sends_user_agent_and_optional_auth():
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.url.path, dict(req.headers)))
        return httpx.Response(200, json={"id": 7, "name": "x", "type": "Checkpoint"})

    c = _make_client(handler, token="ct_abc")
    c.get_model(7)
    path, headers = seen[0]
    assert path == "/api/v1/models/7"
    assert headers["authorization"] == "Bearer ct_abc"
    assert "lowvram-studio" in headers["user-agent"]


def test_get_model_no_token_skips_auth_header():
    def handler(req):
        assert "authorization" not in [k.lower() for k in req.headers.keys()]
        return httpx.Response(200, json={"id": 1, "name": "x", "type": "Checkpoint"})
    c = _make_client(handler)
    c.get_model(1)


def test_classify_routes_through_metadata():
    def handler(req):
        if req.url.path == "/api/v1/models/9":
            return httpx.Response(200, json={
                "id": 9, "name": "schoolgirl", "type": "Checkpoint",
                "tags": [], "nsfw": False,
            })
        if req.url.path == "/api/v1/model-versions/3":
            return httpx.Response(200, json={"id": 3, "name": "v"})
        return httpx.Response(404)

    c = _make_client(handler)
    decision = c.classify(9, version_id=3)
    assert decision.policy.value == "refused"


def test_download_refuses_real_person_lora_without_fetching_bytes(tmp_path):
    """The policy gate must run before any binary download."""
    download_url_called = []

    def handler(req):
        if req.url.path == "/api/v1/models/9":
            return httpx.Response(200, json={
                "id": 9, "name": "Margot Robbie LoRA",
                "type": "LORA",
                "tags": [{"name": "celebrity"}, {"name": "actress"}],
            })
        if req.url.path == "/api/v1/model-versions/3":
            return httpx.Response(200, json={
                "id": 3, "name": "v1",
                "files": [{"name": "x.safetensors", "primary": True,
                           "downloadUrl": "https://files.civitai.com/x.safetensors"}],
            })
        if "files.civitai.com" in str(req.url):
            download_url_called.append(str(req.url))
            return httpx.Response(200, content=b"WEIGHTS")
        return httpx.Response(404)

    c = _make_client(handler)
    with pytest.raises(PolicyError):
        c.download(9, 3, tmp_path, allow_mature=True)

    assert download_url_called == []


def test_download_streams_bytes_when_allowed(tmp_path):
    def handler(req):
        if req.url.path == "/api/v1/models/9":
            return httpx.Response(200, json={
                "id": 9, "name": "Studio Ghibli Style",
                "type": "LORA",
                "tags": [{"name": "style"}],
            })
        if req.url.path == "/api/v1/model-versions/3":
            return httpx.Response(200, json={
                "id": 3,
                "files": [{"name": "ghibli.safetensors", "primary": True,
                           "downloadUrl": "https://files.civitai.com/g.safetensors"}],
            })
        if str(req.url).startswith("https://files.civitai.com/"):
            return httpx.Response(200, content=b"WEIGHTBYTES")
        return httpx.Response(404)

    c = _make_client(handler)
    out = c.download(9, 3, tmp_path, allow_mature=False)
    assert out.read_bytes() == b"WEIGHTBYTES"
    assert out.name == "ghibli.safetensors"


def test_download_mature_requires_opt_in(tmp_path):
    def handler(req):
        if req.url.path == "/api/v1/models/9":
            return httpx.Response(200, json={
                "id": 9, "name": "Style", "type": "Checkpoint",
                "nsfwLevel": "X", "tags": [],
            })
        if req.url.path == "/api/v1/model-versions/3":
            return httpx.Response(200, json={"id": 3,
                "files": [{"name": "f", "primary": True,
                           "downloadUrl": "http://f"}]})
        return httpx.Response(404)
    c = _make_client(handler)
    with pytest.raises(PolicyError):
        c.download(9, 3, tmp_path, allow_mature=False)


def test_download_uses_atomic_rename(tmp_path):
    """Bytes land via .part rename so a failure doesn't leave half-files."""
    def handler(req):
        if req.url.path == "/api/v1/models/9":
            return httpx.Response(200, json={
                "id": 9, "name": "Clean Style", "type": "LORA",
                "tags": [{"name": "style"}],
            })
        if req.url.path == "/api/v1/model-versions/3":
            return httpx.Response(200, json={"id": 3,
                "files": [{"name": "clean.safetensors", "primary": True,
                           "downloadUrl": "http://x"}]})
        return httpx.Response(200, content=b"OK")
    c = _make_client(handler)
    out = c.download(9, 3, tmp_path, allow_mature=False)
    assert out.exists()
    # No leftover .part files.
    leftovers = list(tmp_path.glob("*.part"))
    assert leftovers == []
