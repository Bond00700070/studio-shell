"""Gallery tests."""
from __future__ import annotations

import time

from studio.gallery import Gallery, read_sidecar, write_sidecar


def test_list_empty(tmp_path):
    g = Gallery(tmp_path)
    assert g.list() == []


def test_list_picks_up_supported_files(tmp_path):
    (tmp_path / "a.png").write_bytes(b"PNG")
    (tmp_path / "b.webp").write_bytes(b"WEBP")
    (tmp_path / "c.txt").write_text("ignored")  # unsupported
    g = Gallery(tmp_path)
    names = sorted(e.path.name for e in g.list())
    assert names == ["a.png", "b.webp"]


def test_sidecar_round_trip(tmp_path):
    p = tmp_path / "x.png"
    p.write_bytes(b"PNG")
    written = write_sidecar(p, workflow="flux-schnell-fp8",
                            prompt="a fox in snow",
                            params={"seed": 42})
    assert written.name == "x.png.studio.json"
    data = read_sidecar(p)
    assert data["workflow"] == "flux-schnell-fp8"
    assert data["prompt"] == "a fox in snow"
    assert data["params"] == {"seed": 42}


def test_list_includes_sidecar_metadata(tmp_path):
    p = tmp_path / "y.png"
    p.write_bytes(b"PNG")
    write_sidecar(p, workflow="sdxl-turbo-fp8",
                  prompt="tree", params={"steps": 4})

    g = Gallery(tmp_path)
    [e] = g.list()
    assert e.workflow == "sdxl-turbo-fp8"
    assert e.prompt == "tree"
    assert e.params == {"steps": 4}


def test_list_sorted_by_mtime_desc(tmp_path):
    a = tmp_path / "old.png"
    b = tmp_path / "new.png"
    a.write_bytes(b"x")
    time.sleep(0.01)
    b.write_bytes(b"y")
    g = Gallery(tmp_path)
    entries = g.list()
    assert [e.path.name for e in entries[:2]] == ["new.png", "old.png"]


def test_by_workflow_filters(tmp_path):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    a.write_bytes(b"x")
    b.write_bytes(b"y")
    write_sidecar(a, workflow="flux", prompt="x", params={})
    write_sidecar(b, workflow="sdxl", prompt="x", params={})
    g = Gallery(tmp_path)
    assert {e.path.name for e in g.by_workflow("flux")} == {"a.png"}


def test_skips_sidecar_files_themselves(tmp_path):
    p = tmp_path / "z.png"
    p.write_bytes(b"x")
    write_sidecar(p, workflow="x", prompt="y", params={})
    g = Gallery(tmp_path)
    [e] = g.list()
    assert e.path.name == "z.png"
