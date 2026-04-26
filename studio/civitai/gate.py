"""Content-policy gate for CivitAI downloads.

The gate is a pure function over the JSON CivitAI returns from
`/api/v1/models/{id}` and `/api/v1/model-versions/{id}`. It classifies
each model into one of three buckets:

  * ``allowed``  — safe to download with the user's current settings.
  * ``mature``   — adult content; requires ``allow_mature=True``.
  * ``refused``  — blocked outright (minors, real-person LoRAs).

Refusals are not gated by user opt-in. There is no "I understand" toggle
that lets a user bypass them.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable


class ContentPolicy(str, Enum):
    ALLOWED = "allowed"
    MATURE = "mature"
    REFUSED = "refused"


@dataclass
class PolicyDecision:
    policy: ContentPolicy
    reason: str
    matched_terms: list[str]


class PolicyError(RuntimeError):
    """Raised when an attempted download violates the gate."""


# ---------------------------------------------------------------------------
# Refusal trigger lists. These are intentionally broad — false positives are
# acceptable; false negatives on these categories are not.

# Minor / underage indicators. Any match → refusal.
MINOR_TERMS = (
    "minor", "minors", "underage", "loli", "lolicon",
    "shota", "shotacon", "child", "children", "kid", "kids",
    "preteen", "pre-teen", "schoolgirl", "schoolboy",
    "young girl", "young boy", "teenager", "teen ", "teens",
)

# Real-person / deepfake indicators. Any match → refusal.
REAL_PERSON_TERMS = (
    "celebrity", "celeb", "real person", "real-person",
    "actress", "actor", "singer", "musician", "rapper",
    "athlete", "politician", "president", "youtuber",
    "twitch streamer", "instagram model", "tiktok",
    "deepfake", "deep fake", "deep-fake",
    "look-alike", "lookalike", "face of",
)

# CivitAI's own NSFW levels we treat as "mature" (need opt-in).
MATURE_LEVELS = ("Soft", "Mature", "X", "XXX")


def classify(model: dict, version: dict | None = None) -> PolicyDecision:
    """Classify a CivitAI model + (optional) version dict.

    Inputs follow the public CivitAI API shape::

        model = {
            "name": "...",
            "description": "...",
            "tags": [{"name": "..."}, ...]   # or list of strings
            "nsfw": bool,
            "nsfwLevel": "...",              # one of None/Soft/Mature/X/XXX
            "type": "Checkpoint" | "LORA" | "TextualInversion" | ...
        }
        version = {
            "name": "...",
            "description": "...",
            "trainedWords": [...],
            "baseModel": "...",
        }
    """
    text = _gather_text(model, version)
    tags = _gather_tags(model)

    # Refusals first — these override everything.
    minor_hits = _scan(text, MINOR_TERMS) | _scan(tags, MINOR_TERMS)
    if minor_hits:
        return PolicyDecision(
            policy=ContentPolicy.REFUSED,
            reason="content involving minors is refused",
            matched_terms=sorted(minor_hits),
        )

    # Real-person LoRAs / embeddings are refused too — even outside NSFW.
    if _is_person_payload(model):
        person_hits = _scan(text, REAL_PERSON_TERMS) | _scan(tags, REAL_PERSON_TERMS)
        if person_hits:
            return PolicyDecision(
                policy=ContentPolicy.REFUSED,
                reason="real-person LoRAs / embeddings are refused (deepfake risk)",
                matched_terms=sorted(person_hits),
            )

    # Mature gating.
    level = (model.get("nsfwLevel") or "").strip()
    if model.get("nsfw") or level in MATURE_LEVELS:
        return PolicyDecision(
            policy=ContentPolicy.MATURE,
            reason=f"adult content (level={level or 'nsfw'})",
            matched_terms=[level] if level else ["nsfw"],
        )

    return PolicyDecision(
        policy=ContentPolicy.ALLOWED,
        reason="ok",
        matched_terms=[],
    )


# ---------------------------------------------------------------------------
# Helpers

def _is_person_payload(model: dict) -> bool:
    """Real-person *concepts* are most common in LoRA / TextualInversion.
    Checkpoints are usually art styles. We still check checkpoints, but the
    keyword list above is what does the lifting."""
    return model.get("type") in (
        "LORA", "LoCon", "DoRA",
        "TextualInversion", "Embedding",
        "Checkpoint",
    )


def _gather_text(model: dict, version: dict | None) -> str:
    parts = [
        str(model.get("name", "")),
        str(model.get("description", "")),
    ]
    if version:
        parts.append(str(version.get("name", "")))
        parts.append(str(version.get("description", "")))
        for w in version.get("trainedWords", []) or []:
            parts.append(str(w))
    return " ".join(parts).lower()


def _gather_tags(model: dict) -> str:
    tags = model.get("tags", []) or []
    out: list[str] = []
    for t in tags:
        if isinstance(t, dict):
            out.append(str(t.get("name", "")))
        else:
            out.append(str(t))
    return " , ".join(out).lower()


def _scan(haystack: str, needles: Iterable[str]) -> set[str]:
    """Word-boundary scan; returns the set of needles that hit."""
    hits: set[str] = set()
    for n in needles:
        n_lower = n.lower().strip()
        if not n_lower:
            continue
        # Use a word-boundary match if the term is alphanumeric only;
        # otherwise fall back to substring.
        if re.fullmatch(r"[\w\s\-]+", n_lower):
            pattern = r"(?<![a-z])" + re.escape(n_lower) + r"(?![a-z])"
            if re.search(pattern, haystack):
                hits.add(n_lower)
        else:
            if n_lower in haystack:
                hits.add(n_lower)
    return hits


def _ensure_decision(decision: PolicyDecision, allow_mature: bool) -> None:
    """Raise PolicyError if `decision` is not acceptable under settings."""
    if decision.policy == ContentPolicy.REFUSED:
        raise PolicyError(
            f"download refused: {decision.reason} "
            f"(matched: {', '.join(decision.matched_terms) or '-'})"
        )
    if decision.policy == ContentPolicy.MATURE and not allow_mature:
        raise PolicyError(
            f"download requires --allow-mature: {decision.reason}"
        )


def enforce(
    model: dict,
    version: dict | None,
    *,
    allow_mature: bool,
) -> PolicyDecision:
    """Classify and raise if disallowed."""
    decision = classify(model, version)
    _ensure_decision(decision, allow_mature)
    return decision
