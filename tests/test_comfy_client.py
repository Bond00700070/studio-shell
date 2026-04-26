"""ComfyUI client tests with httpx.MockTransport."""
from __future__ import annotations

import json

import httpx
import pytest

from studio.comfy.client import ComfyClient, ComfyError


def _client(handler):
    transport = httpx.MockTransport(handler)
    return ComfyClient("http://comfy:8188", client=httpx.Client(transport=transport))


def test_submit_returns_prompt_id():
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.method == "POST" and req.url.path == "/prompt"
        body = json.loads(req.content.decode())
        assert body["client_id"] == "studio"
        assert body["prompt"] == {"1": {"class_type": "X", "inputs": {}}}
        return httpx.Response(200, json={"prompt_id": "abc-123"})
    c = _client(handler)
    pid = c.submit({"1": {"class_type": "X", "inputs": {}}})
    assert pid == "abc-123"


def test_submit_error_raises():
    def handler(req):
        return httpx.Response(400, text="bad node")
    c = _client(handler)
    with pytest.raises(ComfyError):
        c.submit({})


def test_submit_missing_prompt_id_raises():
    def handler(req):
        return httpx.Response(200, json={})
    c = _client(handler)
    with pytest.raises(ComfyError):
        c.submit({})


def test_history_round_trip():
    def handler(req):
        assert req.url.path == "/history/abc"
        return httpx.Response(200, json={"abc": {"status": {"completed": True},
                                                  "outputs": {}}})
    c = _client(handler)
    hist = c.history("abc")
    assert hist is not None and hist["status"]["completed"] is True


def test_wait_polls_until_completed():
    """The fake /history first returns nothing, then returns a completed run."""
    sequence = [
        {},  # first call: history is empty (still running)
        {"abc": {"status": {"completed": True},
                 "outputs": {"7": {"images": [{"filename": "a.png",
                                                "subfolder": "studio",
                                                "type": "output"}]}}}},
    ]

    def handler(req):
        return httpx.Response(200, json=sequence.pop(0))

    c = _client(handler)

    # Fake clock: counts up, no real sleep.
    class FakeClock:
        def __init__(self):
            self.t = 0.0
        def time(self):
            return self.t
        def sleep(self, s):
            self.t += s

    res = c.wait("abc", poll_s=0.01, timeout_s=10.0, clock=FakeClock())
    assert res.prompt_id == "abc"
    assert len(res.outputs) == 1
    assert res.outputs[0]["filename"] == "a.png"


def test_wait_timeout_raises():
    def handler(req):
        return httpx.Response(200, json={})  # never completes

    c = _client(handler)

    class FakeClock:
        def __init__(self):
            self.t = 0.0
        def time(self):
            return self.t
        def sleep(self, s):
            self.t += s

    with pytest.raises(ComfyError):
        c.wait("abc", poll_s=1.0, timeout_s=0.5, clock=FakeClock())


def test_wait_status_error_raises():
    def handler(req):
        return httpx.Response(200, json={"abc": {"status": {"status_str": "error"}}})
    c = _client(handler)

    class FakeClock:
        def __init__(self): self.t = 0.0
        def time(self): return self.t
        def sleep(self, s): self.t += s

    with pytest.raises(ComfyError):
        c.wait("abc", poll_s=0.01, timeout_s=10.0, clock=FakeClock())


def test_view_url_and_download():
    def handler(req):
        assert req.url.path == "/view"
        assert req.url.params["filename"] == "a.png"
        assert req.url.params["subfolder"] == "studio"
        return httpx.Response(200, content=b"PNGBYTES")
    c = _client(handler)
    url = c.view_url("a.png", subfolder="studio")
    assert "filename=a.png" in url
    assert "subfolder=studio" in url
    assert c.download("a.png", subfolder="studio") == b"PNGBYTES"


def test_is_alive_returns_true_on_200():
    def handler(req):
        return httpx.Response(200, json={"ok": True})
    c = _client(handler)
    assert c.is_alive() is True


def test_is_alive_returns_false_on_error():
    def handler(req):
        raise httpx.ConnectError("boom")
    c = _client(handler)
    assert c.is_alive() is False
