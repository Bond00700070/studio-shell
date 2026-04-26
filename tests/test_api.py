"""HTTP API tests via FastAPI's TestClient."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from studio.api import create_app
from studio.config import StudioConfig
from studio.gallery import Gallery, write_sidecar
from studio.queue import JobQueue


@pytest.fixture
def app_and_queue(tmp_path):
    cfg = StudioConfig(root=tmp_path)
    cfg.ensure_dirs()
    q = JobQueue(cfg.db_path)
    app = create_app(cfg, queue=q, gallery=Gallery(cfg.outputs_dir))
    yield TestClient(app), q, cfg
    q.close()


def test_health(app_and_queue):
    client, _, _ = app_and_queue
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["ok"] is True


def test_list_workflows(app_and_queue):
    client, _, _ = app_and_queue
    r = client.get("/api/workflows")
    assert r.status_code == 200
    names = {w["name"] for w in r.json()}
    assert "flux-schnell-fp8" in names
    assert "ltx-video" in names


def test_enqueue_validates_workflow(app_and_queue):
    client, _, _ = app_and_queue
    r = client.post("/api/jobs", json={"workflow": "no-such",
                                        "params": {"prompt": "x"}})
    assert r.status_code == 400


def test_enqueue_creates_job(app_and_queue):
    client, q, _ = app_and_queue
    r = client.post("/api/jobs", json={
        "workflow": "flux-schnell-fp8",
        "params": {"prompt": "fox", "width": 512, "height": 512,
                   "steps": 4, "cfg": 1.0, "seed": 0},
    })
    assert r.status_code == 201
    body = r.json()
    assert body["status"] == "pending"
    assert q.get(body["id"]) is not None


def test_jobs_list(app_and_queue):
    client, q, _ = app_and_queue
    q.enqueue("flux-schnell-fp8", {"prompt": "x"})
    q.enqueue("flux-schnell-fp8", {"prompt": "y"})
    r = client.get("/api/jobs")
    assert r.status_code == 200
    body = r.json()
    assert len(body) == 2


def test_get_unknown_job(app_and_queue):
    client, _, _ = app_and_queue
    r = client.get("/api/jobs/999")
    assert r.status_code == 404


def test_cancel_pending(app_and_queue):
    client, q, _ = app_and_queue
    j = q.enqueue("flux-schnell-fp8", {"prompt": "x"})
    r = client.post(f"/api/jobs/{j.id}/cancel")
    assert r.status_code == 200
    assert r.json()["status"] == "cancelled"


def test_chat_round_trip_queues_a_job(app_and_queue):
    client, q, _ = app_and_queue
    r = client.post("/api/chat", json={"message": "render an image of a fox"})
    assert r.status_code == 200
    body = r.json()
    assert len(body["queued_ids"]) == 1
    assert q.get(body["queued_ids"][0]) is not None


def test_gallery_lists_files(app_and_queue):
    client, _, cfg = app_and_queue
    p = cfg.outputs_dir / "img.png"
    p.write_bytes(b"PNG")
    write_sidecar(p, workflow="flux-schnell-fp8", prompt="fox", params={})
    r = client.get("/api/gallery")
    assert r.status_code == 200
    items = r.json()
    assert len(items) == 1
    assert items[0]["workflow"] == "flux-schnell-fp8"


def test_gallery_file_blocks_traversal(app_and_queue):
    client, _, _ = app_and_queue
    r = client.get("/api/gallery/file", params={"rel": "../etc/passwd"})
    assert r.status_code == 400


def test_gallery_file_serves_existing(app_and_queue):
    client, _, cfg = app_and_queue
    p = cfg.outputs_dir / "served.png"
    p.write_bytes(b"PNG")
    r = client.get("/api/gallery/file", params={"rel": "served.png"})
    assert r.status_code == 200
    assert r.content == b"PNG"
