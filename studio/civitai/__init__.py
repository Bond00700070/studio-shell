"""CivitAI client + content-policy gate.

The studio refuses to download:
  - Anything CivitAI tags as involving minors / underage (non-negotiable).
  - LoRAs and embeddings keyed to a named real person — these are deepfake
    tooling. Heuristic combines tag-set scan with model-name patterns.

NSFW (mature, X, XXX) downloads require explicit `allow_mature=True`.
"""
from .gate import (
    ContentPolicy,
    PolicyDecision,
    PolicyError,
    classify,
)
from .client import CivitAIClient, ModelVersion

__all__ = [
    "ContentPolicy",
    "PolicyDecision",
    "PolicyError",
    "classify",
    "CivitAIClient",
    "ModelVersion",
]
