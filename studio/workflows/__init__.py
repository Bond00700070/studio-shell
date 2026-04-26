"""Workflow builders — pure functions that turn user inputs into ComfyUI
graph JSON. The studio submits the result to ComfyUI's `/prompt` endpoint.

Every builder returns a dict shaped like:

    {
      "<node_id>": {
        "class_type": "...",
        "inputs": {...},
        "_meta": {"title": "..."}
      },
      ...
    }

Each preset documents its expected VRAM footprint, the model files it
expects in `models/`, and any sampler/scheduler defaults.
"""
from __future__ import annotations

from .registry import (
    WorkflowSpec,
    WorkflowParams,
    list_workflows,
    get_workflow,
    build,
)

__all__ = [
    "WorkflowSpec",
    "WorkflowParams",
    "list_workflows",
    "get_workflow",
    "build",
]
