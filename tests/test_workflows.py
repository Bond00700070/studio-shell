"""Workflow-builder tests. Each test exercises one preset and asserts the
shape of the emitted graph (class types, input wiring, key parameters).
We don't snapshot the entire JSON — that would be brittle across the
small builder edits a maintainer might make. Instead we assert the
important wiring is present.
"""
from __future__ import annotations

import pytest

from studio.workflows import build, list_workflows, get_workflow
from studio.workflows.registry import WorkflowParams


def _class_types(graph: dict) -> set[str]:
    return {n["class_type"] for n in graph.values()}


def test_registry_lists_all_six_presets():
    names = sorted(w.name for w in list_workflows())
    assert names == sorted([
        "flux-schnell-fp8",
        "hunyuan-video-fp8",
        "ltx-video",
        "sdxl-turbo-fp8",
        "upscale-4x",
        "wan-2-1",
    ])


def test_get_workflow_unknown_raises():
    with pytest.raises(KeyError):
        get_workflow("nope")


def test_flux_schnell_uses_unet_dualclip_vae_ksampler():
    g = build("flux-schnell-fp8", WorkflowParams(prompt="cat", steps=4, cfg=1.0))
    cts = _class_types(g)
    assert {"UNETLoader", "DualCLIPLoader", "VAELoader",
            "CLIPTextEncode", "EmptyLatentImage", "KSampler",
            "VAEDecode", "SaveImage"} <= cts
    # Schnell-specific: low CFG and low steps.
    sampler = next(n for n in g.values() if n["class_type"] == "KSampler")
    assert sampler["inputs"]["cfg"] == 1.0
    assert sampler["inputs"]["steps"] == 4


def test_flux_schnell_prompt_threads_into_text_encode():
    g = build("flux-schnell-fp8", WorkflowParams(prompt="a fox in snow"))
    encodes = [n for n in g.values() if n["class_type"] == "CLIPTextEncode"]
    assert any(n["inputs"]["text"] == "a fox in snow" for n in encodes)


def test_sdxl_turbo_has_negative_prompt_node():
    g = build("sdxl-turbo-fp8",
              WorkflowParams(prompt="cat", negative_prompt="blurry"))
    encodes = [n["inputs"]["text"] for n in g.values()
               if n["class_type"] == "CLIPTextEncode"]
    assert "cat" in encodes and "blurry" in encodes


def test_ltx_video_has_video_latent_and_save():
    g = build("ltx-video", WorkflowParams(prompt="rocket", frames=49, fps=24))
    cts = _class_types(g)
    assert "EmptyLTXVLatentVideo" in cts
    assert "SaveAnimatedWEBP" in cts
    save = next(n for n in g.values() if n["class_type"] == "SaveAnimatedWEBP")
    assert save["inputs"]["fps"] == 24


def test_hunyuan_video_uses_advanced_sampler():
    g = build("hunyuan-video-fp8", WorkflowParams(prompt="storm", frames=33))
    cts = _class_types(g)
    assert {"SamplerCustomAdvanced", "BasicScheduler", "BasicGuider",
            "RandomNoise", "EmptyHunyuanLatentVideo"} <= cts


def test_wan_2_1_default_sampler_is_uni_pc():
    g = build("wan-2-1", WorkflowParams(prompt="forest"))
    sampler = next(n for n in g.values() if n["class_type"] == "KSampler")
    assert sampler["inputs"]["sampler_name"] == "uni_pc"


def test_upscale_requires_input_image():
    with pytest.raises(ValueError):
        build("upscale-4x", WorkflowParams())


def test_upscale_threads_input_image_through():
    g = build("upscale-4x", WorkflowParams(input_image="cat.png"))
    load = next(n for n in g.values() if n["class_type"] == "LoadImage")
    assert load["inputs"]["image"] == "cat.png"


def test_seed_threads_through():
    g = build("flux-schnell-fp8", WorkflowParams(prompt="x", seed=42))
    sampler = next(n for n in g.values() if n["class_type"] == "KSampler")
    assert sampler["inputs"]["seed"] == 42


def test_resolution_threads_through():
    g = build("sdxl-turbo-fp8",
              WorkflowParams(prompt="x", width=512, height=768))
    el = next(n for n in g.values() if n["class_type"] == "EmptyLatentImage")
    assert el["inputs"]["width"] == 512 and el["inputs"]["height"] == 768
