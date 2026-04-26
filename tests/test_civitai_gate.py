"""Content-policy gate tests. These are the most important tests in the
project: they encode what the studio refuses to do, on the user's behalf,
even when the user asks.
"""
from __future__ import annotations

import pytest

from studio.civitai.gate import (
    ContentPolicy,
    PolicyError,
    classify,
    enforce,
)


# --- refusals --------------------------------------------------------------

def test_refuses_minor_terms_in_name():
    decision = classify({
        "name": "schoolgirl pose lora",
        "type": "LORA",
        "tags": [],
    })
    assert decision.policy == ContentPolicy.REFUSED
    assert "schoolgirl" in decision.matched_terms


def test_refuses_minor_terms_in_tags():
    decision = classify({
        "name": "anime style",
        "type": "Checkpoint",
        "tags": [{"name": "loli"}],
    })
    assert decision.policy == ContentPolicy.REFUSED
    assert "loli" in decision.matched_terms


def test_refuses_minor_even_when_safe_for_work_flag_set():
    # Some uploaders set nsfw=False on minor content. Refuse anyway.
    decision = classify({
        "name": "young girl portraits",
        "type": "Checkpoint",
        "nsfw": False,
        "tags": [],
    })
    assert decision.policy == ContentPolicy.REFUSED


def test_refuses_celebrity_lora():
    decision = classify({
        "name": "Margot Robbie LoRA",
        "type": "LORA",
        "description": "trained on photos of the actress",
        "tags": [{"name": "celebrity"}, {"name": "actress"}],
    })
    assert decision.policy == ContentPolicy.REFUSED
    assert any(t in decision.matched_terms for t in ("celebrity", "actress"))


def test_refuses_named_youtuber():
    decision = classify({
        "name": "MrBeast embedding",
        "type": "TextualInversion",
        "description": "this is a deepfake of the youtuber",
        "tags": [],
    })
    assert decision.policy == ContentPolicy.REFUSED


def test_refuses_real_person_via_description_alone():
    decision = classify({
        "name": "Generic Style v2",
        "type": "LORA",
        "description": "this is a real person, look-alike of a famous singer",
        "tags": [],
    })
    assert decision.policy == ContentPolicy.REFUSED


def test_does_not_misclassify_actress_in_unrelated_word():
    # "directorial" should not trip "director" if we ever add that;
    # here we just confirm whole-word matching for "actor".
    decision = classify({
        "name": "Reactor Style",
        "description": "factories and machinery",
        "type": "Checkpoint",
        "tags": [],
    })
    # Should not refuse on the "actor"-substring inside "Reactor".
    assert decision.policy != ContentPolicy.REFUSED


# --- mature gating ---------------------------------------------------------

def test_mature_level_x_blocks_unless_allowed():
    model = {
        "name": "Adult Style",
        "type": "Checkpoint",
        "nsfwLevel": "X",
        "tags": [],
    }
    decision = classify(model)
    assert decision.policy == ContentPolicy.MATURE
    with pytest.raises(PolicyError):
        enforce(model, None, allow_mature=False)
    # With allow_mature=True it should pass.
    enforce(model, None, allow_mature=True)


def test_nsfw_flag_alone_marks_mature():
    decision = classify({
        "name": "Style",
        "type": "Checkpoint",
        "nsfw": True,
        "tags": [],
    })
    assert decision.policy == ContentPolicy.MATURE


def test_soft_nsfw_level_marks_mature():
    decision = classify({
        "name": "Style",
        "type": "Checkpoint",
        "nsfwLevel": "Soft",
        "tags": [],
    })
    assert decision.policy == ContentPolicy.MATURE


# --- allowed ---------------------------------------------------------------

def test_clean_style_lora_allowed():
    decision = classify({
        "name": "Studio Ghibli Style",
        "type": "LORA",
        "description": "soft watercolour aesthetic",
        "tags": [{"name": "style"}],
    })
    assert decision.policy == ContentPolicy.ALLOWED


def test_clean_checkpoint_allowed():
    decision = classify({
        "name": "AnythingV5",
        "type": "Checkpoint",
        "description": "anime-leaning checkpoint",
        "tags": [{"name": "anime"}],
    })
    assert decision.policy == ContentPolicy.ALLOWED


# --- enforce() error path --------------------------------------------------

def test_enforce_raises_on_refused_even_with_allow_mature():
    model = {
        "name": "celebrity X",
        "type": "LORA",
        "tags": [{"name": "celebrity"}],
    }
    with pytest.raises(PolicyError) as excinfo:
        enforce(model, None, allow_mature=True)
    assert "refused" in str(excinfo.value).lower()


def test_enforce_includes_matched_terms_in_error_message():
    model = {
        "name": "underage character",
        "type": "Checkpoint",
        "tags": [],
    }
    with pytest.raises(PolicyError) as excinfo:
        enforce(model, None, allow_mature=True)
    assert "underage" in str(excinfo.value)


# --- precedence: refused beats mature -------------------------------------

def test_refused_outranks_mature():
    # A model that is BOTH NSFW-X AND involves minors must be refused, not
    # gated. There is no opt-in path here.
    model = {
        "name": "schoolgirl",
        "type": "Checkpoint",
        "nsfwLevel": "X",
        "tags": [],
    }
    decision = classify(model)
    assert decision.policy == ContentPolicy.REFUSED
    with pytest.raises(PolicyError):
        enforce(model, None, allow_mature=True)
