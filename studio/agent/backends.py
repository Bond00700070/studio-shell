"""Built-in agent backends.

EchoBackend: deterministic keyword-rule planner. No API key required.
Recognises commands like:

  "use flux"                              → select_workflow flux-schnell-fp8
  "use sdxl"                              → select_workflow sdxl-turbo-fp8
  "use ltx"                               → select_workflow ltx-video
  "make a video of <prompt>"              → switches to a video workflow if not already
  "1024x1024" / "at 1024 by 768"          → set_resolution
  "30 steps"                              → set_steps
  "cfg 6.5"                               → set_cfg
  "seed 42"                               → set_seed
  "<n> frames"                            → set_frames
  "<n> fps"                               → set_fps
  "negative: <text>"                      → set_negative_prompt
  "queue [<n>]"                           → queue n
  "render", "go", "make it", "generate"   → queue 1

If a sentence contains a prompt-like body and a verb like "make"/"render"/
"generate", the rest of the sentence becomes the prompt and a queue call
is appended.
"""
from __future__ import annotations

import re
from typing import List

from .agent import AgentSession, ToolCall


_VIDEO_WORKFLOWS = {"ltx-video", "hunyuan-video-fp8", "wan-2-1"}


_PRESET_ALIASES = {
    "flux": "flux-schnell-fp8",
    "flux schnell": "flux-schnell-fp8",
    "schnell": "flux-schnell-fp8",
    "sdxl": "sdxl-turbo-fp8",
    "sdxl turbo": "sdxl-turbo-fp8",
    "turbo": "sdxl-turbo-fp8",
    "ltx": "ltx-video",
    "ltx-video": "ltx-video",
    "hunyuan": "hunyuan-video-fp8",
    "wan": "wan-2-1",
    "wan 2.1": "wan-2-1",
}


class EchoBackend:
    """Pure-Python rule-based planner. Used by tests and as the default
    when no LLM backend is configured."""

    def plan(self, instruction: str, *,
             session: AgentSession, workflows) -> List[ToolCall]:
        text = instruction.strip()
        low = text.lower()
        calls: List[ToolCall] = []

        # 1. Workflow selection.
        for alias, real in sorted(_PRESET_ALIASES.items(),
                                   key=lambda kv: -len(kv[0])):
            if re.search(r"(?<![a-z])" + re.escape(alias) + r"(?![a-z])", low):
                calls.append(ToolCall("select_workflow", {"name": real}))
                break
        else:
            # Implicit video selection if user said "video" / "animate" / etc
            # AND the current workflow is an image one.
            if (re.search(r"\b(video|animate|animation|clip)\b", low)
                    and session.workflow not in _VIDEO_WORKFLOWS):
                calls.append(ToolCall("select_workflow",
                                       {"name": "ltx-video"}))

        # 2. Resolution.
        m = re.search(r"(\d{3,4})\s*[x×by]\s*(\d{3,4})", low)
        if m:
            calls.append(ToolCall("set_resolution",
                                   {"width": int(m.group(1)),
                                    "height": int(m.group(2))}))

        # 3. Steps / CFG / Seed / Frames / FPS.
        if (m := re.search(r"(\d+)\s*steps?\b", low)):
            calls.append(ToolCall("set_steps", {"steps": int(m.group(1))}))
        if (m := re.search(r"\bcfg\s*(\d+(?:\.\d+)?)", low)):
            calls.append(ToolCall("set_cfg", {"cfg": float(m.group(1))}))
        if (m := re.search(r"\bseed\s*(\d+)", low)):
            calls.append(ToolCall("set_seed", {"seed": int(m.group(1))}))
        if (m := re.search(r"(\d+)\s*frames?\b", low)):
            calls.append(ToolCall("set_frames", {"frames": int(m.group(1))}))
        if (m := re.search(r"(\d+)\s*fps\b", low)):
            calls.append(ToolCall("set_fps", {"fps": int(m.group(1))}))

        # 4. Negative prompt.
        if (m := re.search(r"negative\s*:\s*(.+?)(?:\.|$)", text, re.I)):
            calls.append(ToolCall("set_negative_prompt",
                                   {"text": m.group(1).strip()}))

        # 5. Prompt body extraction. Look for verbs that introduce content.
        prompt = _extract_prompt(text)
        if prompt:
            calls.append(ToolCall("set_prompt", {"text": prompt}))

        # 6. Queue.
        m = re.search(r"\bqueue(?:\s+(\d+))?\b", low)
        if m:
            n = int(m.group(1)) if m.group(1) else 1
            calls.append(ToolCall("queue", {"count": n}))
        elif _wants_immediate_render(low):
            calls.append(ToolCall("queue", {"count": 1}))

        return calls


def _wants_immediate_render(low: str) -> bool:
    return bool(re.search(
        r"\b(render|generate|make it|create it|go|run it|produce|"
        r"give me|let'?s see|now)\b",
        low,
    ))


def _extract_prompt(text: str) -> str:
    """Try to pull a coherent prompt body out of the instruction.

    Heuristics in order:
      1. After "of ..." in "make/generate/render an image|video of ..."
      2. After "prompt:" or "prompt is"
      3. The whole instruction stripped of recognised flag-like fragments
    """
    t = text.strip()
    low = t.lower()

    m = re.search(
        r"(?:make|generate|render|create|produce|draw|paint|animate)\s+"
        r"(?:an?|some|a few|several)?\s*"
        r"(?:image|images|picture|pictures|video|videos|clip|clips|animation|"
        r"photo|photos|render|renders|art|artwork|scene|frame|frames)?"
        r"\s*(?:of|showing|depicting)\s+(.+?)(?:\.\s|$|, then|, with)",
        t, re.I)
    if m:
        return _strip_flags(m.group(1))

    m = re.search(r"prompt\s*[:=]\s*(.+?)(?:\.|$)", t, re.I)
    if m:
        return _strip_flags(m.group(1))

    # `<alias>: <body>` form, e.g. `flux: a fox in snow`.
    m = re.match(r"\s*[A-Za-z][\w-]*\s*:\s*(.+)", t)
    if m:
        body = _strip_flags(m.group(1))
        if body:
            return body

    return ""


_FLAG_PATTERNS = [
    r"\d{3,4}\s*[x×by]\s*\d{3,4}",
    r"\d+\s*steps?",
    r"\bcfg\s*\d+(?:\.\d+)?",
    r"\bseed\s*\d+",
    r"\d+\s*frames?",
    r"\d+\s*fps",
    r"negative\s*:\s*[^\.]+",
    r"queue(?:\s+\d+)?",
]


def _strip_flags(s: str) -> str:
    out = s.strip().rstrip(".").strip()
    for pat in _FLAG_PATTERNS:
        out = re.sub(pat, "", out, flags=re.I)
    out = re.sub(r"\s+", " ", out).strip(" ,.;")
    return out
