"""Concrete ComfyUI workflow builders.

These produce ComfyUI "API format" graphs (not the editor format). The
graphs assume the corresponding model files are present under the
ComfyUI `models/` tree. The studio's installer & CivitAI downloader
help with that, but each builder is otherwise opinionated and minimal.

Every builder is a pure function: same params → same JSON.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .registry import WorkflowParams


def flux_schnell(p: "WorkflowParams") -> dict:
    """Flux Schnell FP8 text-to-image."""
    return {
        "1": _node("UNETLoader", {
            "unet_name": "flux1-schnell-fp8.safetensors",
            "weight_dtype": "fp8_e4m3fn",
        }, "Load Flux UNet"),
        "2": _node("DualCLIPLoader", {
            "clip_name1": "t5xxl_fp8_e4m3fn.safetensors",
            "clip_name2": "clip_l.safetensors",
            "type": "flux",
        }, "Load CLIPs"),
        "3": _node("VAELoader", {"vae_name": "ae.safetensors"}, "Load VAE"),
        "4": _node("CLIPTextEncode", {
            "text": p.prompt,
            "clip": ["2", 0],
        }, "Positive prompt"),
        "5": _node("EmptyLatentImage", {
            "width": p.width, "height": p.height, "batch_size": 1,
        }, "Empty latent"),
        "6": _node("KSampler", {
            "seed": p.seed, "steps": p.steps, "cfg": p.cfg,
            "sampler_name": p.sampler or "euler",
            "scheduler": p.scheduler or "simple",
            "denoise": 1.0,
            "model": ["1", 0],
            "positive": ["4", 0],
            "negative": ["4", 0],  # Schnell ignores negative; reuse positive
            "latent_image": ["5", 0],
        }, "Sample"),
        "7": _node("VAEDecode", {"samples": ["6", 0], "vae": ["3", 0]}, "Decode"),
        "8": _node("SaveImage", {
            "filename_prefix": "studio/flux-schnell",
            "images": ["7", 0],
        }, "Save"),
    }


def sdxl_turbo(p: "WorkflowParams") -> dict:
    """SDXL Turbo FP8 text-to-image."""
    return {
        "1": _node("CheckpointLoaderSimple", {
            "ckpt_name": "sd_xl_turbo_1.0_fp16.safetensors",
        }, "Load SDXL Turbo"),
        "2": _node("CLIPTextEncode", {
            "text": p.prompt, "clip": ["1", 1],
        }, "Positive prompt"),
        "3": _node("CLIPTextEncode", {
            "text": p.negative_prompt, "clip": ["1", 1],
        }, "Negative prompt"),
        "4": _node("EmptyLatentImage", {
            "width": p.width, "height": p.height, "batch_size": 1,
        }, "Empty latent"),
        "5": _node("KSampler", {
            "seed": p.seed, "steps": p.steps, "cfg": p.cfg,
            "sampler_name": p.sampler or "euler_ancestral",
            "scheduler": p.scheduler or "simple",
            "denoise": 1.0,
            "model": ["1", 0],
            "positive": ["2", 0],
            "negative": ["3", 0],
            "latent_image": ["4", 0],
        }, "Sample"),
        "6": _node("VAEDecode", {"samples": ["5", 0], "vae": ["1", 2]}, "Decode"),
        "7": _node("SaveImage", {
            "filename_prefix": "studio/sdxl-turbo",
            "images": ["6", 0],
        }, "Save"),
    }


def ltx_video(p: "WorkflowParams") -> dict:
    """LTX-Video 2B text-to-video."""
    return {
        "1": _node("CheckpointLoaderSimple", {
            "ckpt_name": "ltx-video-2b-v0.9.safetensors",
        }, "Load LTX-Video"),
        "2": _node("CLIPTextEncode", {
            "text": p.prompt, "clip": ["1", 1],
        }, "Positive prompt"),
        "3": _node("CLIPTextEncode", {
            "text": p.negative_prompt or "blurry, low quality, distorted",
            "clip": ["1", 1],
        }, "Negative prompt"),
        "4": _node("EmptyLTXVLatentVideo", {
            "width": p.width, "height": p.height,
            "length": p.frames or 97, "batch_size": 1,
        }, "Empty latent video"),
        "5": _node("KSampler", {
            "seed": p.seed, "steps": p.steps, "cfg": p.cfg,
            "sampler_name": p.sampler or "euler",
            "scheduler": p.scheduler or "normal",
            "denoise": 1.0,
            "model": ["1", 0],
            "positive": ["2", 0],
            "negative": ["3", 0],
            "latent_image": ["4", 0],
        }, "Sample"),
        "6": _node("VAEDecode", {"samples": ["5", 0], "vae": ["1", 2]}, "Decode"),
        "7": _node("SaveAnimatedWEBP", {
            "filename_prefix": "studio/ltx",
            "fps": p.fps or 24,
            "lossless": False,
            "quality": 85,
            "method": "default",
            "images": ["6", 0],
        }, "Save"),
    }


def hunyuan_video(p: "WorkflowParams") -> dict:
    """Hunyuan Video FP8 with sequential CPU offload."""
    return {
        "1": _node("UNETLoader", {
            "unet_name": "hunyuan_video_t2v_720p_fp8.safetensors",
            "weight_dtype": "fp8_e4m3fn",
        }, "Load Hunyuan UNet"),
        "2": _node("DualCLIPLoader", {
            "clip_name1": "llava_llama3_fp8_scaled.safetensors",
            "clip_name2": "clip_l.safetensors",
            "type": "hunyuan_video",
        }, "Load CLIPs"),
        "3": _node("VAELoader", {"vae_name": "hunyuan_video_vae_bf16.safetensors"},
                   "Load VAE"),
        "4": _node("CLIPTextEncode", {"text": p.prompt, "clip": ["2", 0]},
                   "Positive"),
        "5": _node("EmptyHunyuanLatentVideo", {
            "width": p.width, "height": p.height,
            "length": p.frames or 85, "batch_size": 1,
        }, "Empty latent video"),
        "6": _node("KSamplerSelect", {"sampler_name": p.sampler or "euler"},
                   "Sampler"),
        "7": _node("BasicScheduler", {
            "scheduler": p.scheduler or "simple",
            "steps": p.steps, "denoise": 1.0,
            "model": ["1", 0],
        }, "Scheduler"),
        "8": _node("BasicGuider", {
            "model": ["1", 0],
            "conditioning": ["4", 0],
        }, "Guider"),
        "9": _node("RandomNoise", {"noise_seed": p.seed}, "Noise"),
        "10": _node("SamplerCustomAdvanced", {
            "noise": ["9", 0],
            "guider": ["8", 0],
            "sampler": ["6", 0],
            "sigmas": ["7", 0],
            "latent_image": ["5", 0],
        }, "Sample"),
        "11": _node("VAEDecode", {"samples": ["10", 0], "vae": ["3", 0]},
                    "Decode"),
        "12": _node("SaveAnimatedWEBP", {
            "filename_prefix": "studio/hunyuan",
            "fps": p.fps or 24,
            "lossless": False,
            "quality": 85,
            "method": "default",
            "images": ["11", 0],
        }, "Save"),
    }


def wan_2_1(p: "WorkflowParams") -> dict:
    """Wan 2.1 1.3B text-to-video."""
    return {
        "1": _node("UNETLoader", {
            "unet_name": "wan2.1-t2v-1.3b.safetensors",
            "weight_dtype": "fp8_e4m3fn",
        }, "Load Wan UNet"),
        "2": _node("CLIPLoader", {
            "clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            "type": "wan",
        }, "Load CLIP"),
        "3": _node("VAELoader", {"vae_name": "wan_2.1_vae.safetensors"},
                   "Load VAE"),
        "4": _node("CLIPTextEncode", {"text": p.prompt, "clip": ["2", 0]},
                   "Positive"),
        "5": _node("CLIPTextEncode", {
            "text": p.negative_prompt or "low quality, blurry",
            "clip": ["2", 0],
        }, "Negative"),
        "6": _node("EmptyHunyuanLatentVideo", {
            "width": p.width, "height": p.height,
            "length": p.frames or 81, "batch_size": 1,
        }, "Empty latent video"),
        "7": _node("KSampler", {
            "seed": p.seed, "steps": p.steps, "cfg": p.cfg,
            "sampler_name": p.sampler or "uni_pc",
            "scheduler": p.scheduler or "simple",
            "denoise": 1.0,
            "model": ["1", 0],
            "positive": ["4", 0],
            "negative": ["5", 0],
            "latent_image": ["6", 0],
        }, "Sample"),
        "8": _node("VAEDecode", {"samples": ["7", 0], "vae": ["3", 0]},
                   "Decode"),
        "9": _node("SaveAnimatedWEBP", {
            "filename_prefix": "studio/wan",
            "fps": p.fps or 16,
            "lossless": False,
            "quality": 85,
            "method": "default",
            "images": ["8", 0],
        }, "Save"),
    }


def upscale_4x(p: "WorkflowParams") -> dict:
    """4x upscale of an existing image via Real-ESRGAN / 4x-UltraSharp."""
    if not p.input_image:
        raise ValueError("upscale workflow requires input_image")
    return {
        "1": _node("LoadImage", {"image": p.input_image}, "Load image"),
        "2": _node("UpscaleModelLoader", {
            "model_name": "4x-UltraSharp.pth",
        }, "Load upscaler"),
        "3": _node("ImageUpscaleWithModel", {
            "upscale_model": ["2", 0],
            "image": ["1", 0],
        }, "Upscale"),
        "4": _node("SaveImage", {
            "filename_prefix": "studio/upscaled",
            "images": ["3", 0],
        }, "Save"),
    }


def _node(class_type: str, inputs: dict, title: str) -> dict:
    return {
        "class_type": class_type,
        "inputs": inputs,
        "_meta": {"title": title},
    }
