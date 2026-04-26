"""Public registry of workflow presets."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from . import builders


@dataclass
class WorkflowParams:
    """Inputs supported by every workflow. Fields default to None when the
    workflow ignores them — e.g. images don't take `frames`, videos don't
    take `upscale_factor`."""

    prompt: str = ""
    negative_prompt: str = ""
    width: int = 1024
    height: int = 1024
    steps: int = 4
    cfg: float = 1.0
    seed: int = 0
    sampler: Optional[str] = None
    scheduler: Optional[str] = None
    frames: Optional[int] = None
    fps: Optional[int] = None
    upscale_factor: Optional[float] = None
    input_image: Optional[str] = None  # path on disk for upscale, etc.


@dataclass
class WorkflowSpec:
    name: str
    kind: str  # "image" | "video" | "upscale"
    description: str
    vram_gb: float
    builder: Callable[[WorkflowParams], dict]
    default_params: WorkflowParams = field(default_factory=WorkflowParams)
    notes: str = ""


_REGISTRY: Dict[str, WorkflowSpec] = {
    "flux-schnell-fp8": WorkflowSpec(
        name="flux-schnell-fp8",
        kind="image",
        description="Flux.1 Schnell, FP8 weights — fast 4-step text-to-image",
        vram_gb=6.0,
        builder=builders.flux_schnell,
        default_params=WorkflowParams(
            width=1024, height=1024, steps=4, cfg=1.0,
            sampler="euler", scheduler="simple",
        ),
        notes="Expects flux1-schnell-fp8.safetensors in models/unet, plus the "
              "Flux T5 + CLIP text encoders. Schnell is 4-step distilled — do "
              "not raise CFG above 1.",
    ),
    "sdxl-turbo-fp8": WorkflowSpec(
        name="sdxl-turbo-fp8",
        kind="image",
        description="SDXL Turbo, FP8 — 1-4 step text-to-image",
        vram_gb=6.0,
        builder=builders.sdxl_turbo,
        default_params=WorkflowParams(
            width=1024, height=1024, steps=4, cfg=1.0,
            sampler="euler_ancestral", scheduler="simple",
        ),
        notes="Expects sd_xl_turbo_1.0_fp16.safetensors in models/checkpoints.",
    ),
    "ltx-video": WorkflowSpec(
        name="ltx-video",
        kind="video",
        description="LTX-Video 2B — fast text-to-video at ~24fps",
        vram_gb=8.0,
        builder=builders.ltx_video,
        default_params=WorkflowParams(
            width=768, height=512, steps=20, cfg=3.0,
            frames=97, fps=24,
            sampler="euler", scheduler="normal",
        ),
        notes="Expects ltx-video-2b-v0.9.safetensors in models/checkpoints.",
    ),
    "hunyuan-video-fp8": WorkflowSpec(
        name="hunyuan-video-fp8",
        kind="video",
        description="Hunyuan Video, FP8 GGUF + sequential CPU offload",
        vram_gb=8.0,
        builder=builders.hunyuan_video,
        default_params=WorkflowParams(
            width=720, height=480, steps=30, cfg=6.0,
            frames=85, fps=24,
            sampler="euler", scheduler="simple",
        ),
        notes="Slow on 8GB cards — uses sequential CPU offload. Expects "
              "hunyuan_video_t2v_720p_fp8.safetensors in models/diffusion_models.",
    ),
    "wan-2-1": WorkflowSpec(
        name="wan-2-1",
        kind="video",
        description="Wan 2.1 1.3B — efficient text-to-video",
        vram_gb=6.0,
        builder=builders.wan_2_1,
        default_params=WorkflowParams(
            width=832, height=480, steps=30, cfg=6.0,
            frames=81, fps=16,
            sampler="uni_pc", scheduler="simple",
        ),
        notes="Expects wan2.1-t2v-1.3b.safetensors in models/diffusion_models.",
    ),
    "upscale-4x": WorkflowSpec(
        name="upscale-4x",
        kind="upscale",
        description="4x-UltraSharp upscale via Real-ESRGAN",
        vram_gb=4.0,
        builder=builders.upscale_4x,
        default_params=WorkflowParams(upscale_factor=4.0),
        notes="Expects 4x-UltraSharp.pth in models/upscale_models.",
    ),
}


def list_workflows() -> List[WorkflowSpec]:
    return list(_REGISTRY.values())


def get_workflow(name: str) -> WorkflowSpec:
    if name not in _REGISTRY:
        raise KeyError(f"unknown workflow {name!r}; "
                       f"known: {sorted(_REGISTRY.keys())}")
    return _REGISTRY[name]


def build(name: str, params: WorkflowParams) -> dict:
    spec = get_workflow(name)
    return spec.builder(params)
