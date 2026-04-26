"""Installer — clones ComfyUI on first run and pins a known-good commit."""
from .installer import (
    InstallPlan,
    plan_install,
    detect_torch_index,
)

__all__ = ["InstallPlan", "plan_install", "detect_torch_index"]
