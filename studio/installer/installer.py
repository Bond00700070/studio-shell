"""Plan + execute a ComfyUI install.

The studio does not ship ComfyUI. The installer:
  1. Detects the user's torch wheel choice (CUDA 11.8 / 12.1 / 12.4 / CPU).
  2. Clones ComfyUI to <root>/comfy at a pinned commit.
  3. Creates a venv inside it.
  4. Installs torch + ComfyUI's requirements.

For tests we expose `plan_install()` which returns the steps as data;
`run_install()` executes them. The pure planner is fully testable.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


# Pinned to a commit known to support Flux / LTX-Video / Hunyuan / Wan natively.
COMFY_REPO = "https://github.com/comfyanonymous/ComfyUI.git"
COMFY_PIN = "v0.3.7"


@dataclass
class InstallPlan:
    install_dir: Path
    torch_index: str
    steps: List[List[str]] = field(default_factory=list)


def detect_torch_index(*, cuda: Optional[str] = None) -> str:
    """Pick the torch wheel index URL based on CUDA version.

    `cuda` may be one of '11.8', '12.1', '12.4', or None for CPU.
    """
    if cuda is None:
        return "https://download.pytorch.org/whl/cpu"
    short = cuda.replace(".", "")
    return f"https://download.pytorch.org/whl/cu{short}"


def plan_install(install_dir: Path, *,
                 cuda: Optional[str] = None,
                 python: str = "python3") -> InstallPlan:
    install_dir = Path(install_dir)
    venv_python = install_dir / "venv" / ("Scripts" if os.name == "nt" else "bin") / "python"
    torch_index = detect_torch_index(cuda=cuda)

    steps: list[list[str]] = [
        ["git", "clone", "--depth", "1", "--branch", COMFY_PIN,
         COMFY_REPO, str(install_dir)],
        [python, "-m", "venv", str(install_dir / "venv")],
        [str(venv_python), "-m", "pip", "install", "--upgrade", "pip"],
        [str(venv_python), "-m", "pip", "install",
         "torch", "torchvision", "torchaudio",
         "--index-url", torch_index],
        [str(venv_python), "-m", "pip", "install", "-r",
         str(install_dir / "requirements.txt")],
    ]
    return InstallPlan(install_dir=install_dir, torch_index=torch_index,
                       steps=steps)


def run_install(plan: InstallPlan) -> None:
    plan.install_dir.parent.mkdir(parents=True, exist_ok=True)
    if plan.install_dir.exists() and not (plan.install_dir / ".git").exists():
        # Refuse to clobber a non-git directory.
        raise FileExistsError(
            f"{plan.install_dir} exists and is not a git checkout"
        )
    if plan.install_dir.exists():
        # Skip the clone step.
        steps = [s for s in plan.steps if s[0] != "git"]
    else:
        steps = plan.steps
    for cmd in steps:
        subprocess.check_call(cmd)
