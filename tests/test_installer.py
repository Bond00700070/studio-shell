"""Installer planner tests (no real install — that needs network + GPU)."""
from __future__ import annotations

from pathlib import Path

from studio.installer import detect_torch_index, plan_install


def test_detect_torch_index_cpu():
    assert detect_torch_index(cuda=None) == "https://download.pytorch.org/whl/cpu"


def test_detect_torch_index_cuda_variants():
    assert detect_torch_index(cuda="12.1").endswith("/cu121")
    assert detect_torch_index(cuda="11.8").endswith("/cu118")
    assert detect_torch_index(cuda="12.4").endswith("/cu124")


def test_plan_install_emits_clone_and_pip_steps(tmp_path):
    plan = plan_install(tmp_path / "comfy", cuda="12.1")
    cmd_starts = [s[0] for s in plan.steps]
    assert cmd_starts[0] == "git"
    assert cmd_starts.count("python3") >= 1  # venv create
    # venv python should appear at least 3 more times: pip upgrade,
    # torch install, requirements install.
    venv_uses = sum(1 for s in plan.steps if "venv" in s[0])
    assert venv_uses >= 3


def test_plan_clones_pinned_branch(tmp_path):
    plan = plan_install(tmp_path / "comfy", cuda=None)
    git_cmd = plan.steps[0]
    assert "--branch" in git_cmd
    branch = git_cmd[git_cmd.index("--branch") + 1]
    assert branch.startswith("v")


def test_plan_threads_torch_index_into_pip_install(tmp_path):
    plan = plan_install(tmp_path / "comfy", cuda="12.1")
    torch_step = next(s for s in plan.steps if "torch" in s)
    assert plan.torch_index in torch_step
