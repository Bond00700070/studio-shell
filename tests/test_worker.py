"""Worker tests: stub a ComfyClient and verify success / failure paths."""
from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from studio.comfy.client import ComfyClient
from studio.queue import JobQueue, JobStatus
from studio.worker import Worker


def _comfy_client(handler):
    transport = httpx.MockTransport(handler)
    return ComfyClient("http://comfy", client=httpx.Client(transport=transport))


@pytest.fixture
def queue(tmp_path):
    q = JobQueue(tmp_path / "q.sqlite3")
    yield q
    q.close()


def test_worker_runs_job_to_success(tmp_path, queue):
    state = {"submitted": False}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/prompt":
            state["submitted"] = True
            return httpx.Response(200, json={"prompt_id": "P1"})
        if req.url.path == "/history/P1":
            return httpx.Response(200, json={"P1": {
                "status": {"completed": True},
                "outputs": {"7": {"images": [
                    {"filename": "out.png", "subfolder": "studio",
                     "type": "output"}
                ]}},
            }})
        if req.url.path == "/view":
            return httpx.Response(200, content=b"PNGBYTES")
        return httpx.Response(404)

    comfy = _comfy_client(handler)
    out_dir = tmp_path / "outputs"
    w = Worker(queue, comfy, out_dir)
    queue.enqueue("flux-schnell-fp8", {"prompt": "fox", "width": 512,
                                        "height": 512, "steps": 4, "cfg": 1.0,
                                        "seed": 0})
    job = w.run_once()
    assert job is not None
    assert state["submitted"] is True
    assert job.status is JobStatus.SUCCESS
    assert len(job.outputs) == 1
    out_path = Path(job.outputs[0])
    assert out_path.read_bytes() == b"PNGBYTES"
    sidecar = out_path.with_suffix(out_path.suffix + ".studio.json")
    assert sidecar.exists()


def test_worker_marks_failed_on_submit_error(tmp_path, queue):
    def handler(req):
        return httpx.Response(400, text="bad")
    comfy = _comfy_client(handler)
    w = Worker(queue, comfy, tmp_path / "outputs")
    queue.enqueue("flux-schnell-fp8", {"prompt": "x"}, max_retries=0)
    job = w.run_once()
    assert job is not None and job.status is JobStatus.FAILED
    assert "submit failed" in (job.error or "")


def test_worker_returns_none_when_queue_empty(tmp_path, queue):
    def handler(req):
        return httpx.Response(404)
    comfy = _comfy_client(handler)
    w = Worker(queue, comfy, tmp_path / "outputs")
    assert w.run_once() is None
