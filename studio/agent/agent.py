"""Agent state machine. The backend produces tool calls; the agent applies
them to a session, dispatches built-in tools (`list_workflows`,
`select_workflow`, `set_prompt`, ...), and finally calls `queue` to enqueue
the requested job.

The agent is a pure orchestrator — the heavy lifting (model selection,
parameter parsing) lives in the backend. We define a single fixed tool
schema so different backends can target it.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, List, Optional, Protocol

from studio.queue import JobQueue
from studio.workflows import WorkflowParams, build, list_workflows
from studio.workflows.registry import WorkflowSpec


# --- tool schema -----------------------------------------------------------

@dataclass
class ToolDef:
    name: str
    description: str
    inputs: dict


TOOLS: list[ToolDef] = [
    ToolDef("list_workflows",
            "List the available workflow presets.",
            {"type": "object", "properties": {}, "required": []}),
    ToolDef("select_workflow",
            "Choose which workflow preset to use for the next job.",
            {"type": "object",
             "properties": {"name": {"type": "string"}},
             "required": ["name"]}),
    ToolDef("set_prompt",
            "Set the positive prompt.",
            {"type": "object",
             "properties": {"text": {"type": "string"}},
             "required": ["text"]}),
    ToolDef("set_negative_prompt",
            "Set the negative prompt.",
            {"type": "object",
             "properties": {"text": {"type": "string"}},
             "required": ["text"]}),
    ToolDef("set_resolution",
            "Set output resolution.",
            {"type": "object",
             "properties": {"width": {"type": "integer"},
                            "height": {"type": "integer"}},
             "required": ["width", "height"]}),
    ToolDef("set_steps",
            "Set sampler step count.",
            {"type": "object",
             "properties": {"steps": {"type": "integer"}},
             "required": ["steps"]}),
    ToolDef("set_cfg",
            "Set classifier-free guidance scale.",
            {"type": "object",
             "properties": {"cfg": {"type": "number"}},
             "required": ["cfg"]}),
    ToolDef("set_seed",
            "Set the RNG seed.",
            {"type": "object",
             "properties": {"seed": {"type": "integer"}},
             "required": ["seed"]}),
    ToolDef("set_frames",
            "Set the number of video frames (video workflows only).",
            {"type": "object",
             "properties": {"frames": {"type": "integer"}},
             "required": ["frames"]}),
    ToolDef("set_fps",
            "Set output FPS (video workflows only).",
            {"type": "object",
             "properties": {"fps": {"type": "integer"}},
             "required": ["fps"]}),
    ToolDef("queue",
            "Queue the current configuration as a job.",
            {"type": "object",
             "properties": {"count": {"type": "integer", "default": 1}},
             "required": []}),
]


# --- session ---------------------------------------------------------------

@dataclass
class AgentSession:
    workflow: str = "flux-schnell-fp8"
    params: WorkflowParams = field(default_factory=WorkflowParams)

    def to_view(self) -> dict:
        return {"workflow": self.workflow, "params": asdict(self.params)}


@dataclass
class ToolCall:
    name: str
    arguments: dict


@dataclass
class ToolResult:
    name: str
    ok: bool
    content: str = ""
    queued_ids: list[int] = field(default_factory=list)


@dataclass
class AgentResult:
    session: AgentSession
    tool_results: list[ToolResult]
    queued_ids: list[int]


# --- backends --------------------------------------------------------------

class Backend(Protocol):
    """A backend produces a list of tool calls from an instruction. The
    agent then dispatches each call through the tool table."""

    def plan(self, instruction: str, *,
             session: AgentSession,
             workflows: list[WorkflowSpec]) -> list[ToolCall]: ...


# --- agent -----------------------------------------------------------------

class Agent:
    """Stateful agent: holds an AgentSession, dispatches tool calls, and
    queues jobs against a JobQueue."""

    def __init__(self, backend: Backend, queue: JobQueue,
                 *, session: AgentSession | None = None):
        self.backend = backend
        self.queue = queue
        self.session = session or AgentSession()
        self._max_steps = 32

    def chat(self, instruction: str) -> AgentResult:
        calls = self.backend.plan(
            instruction,
            session=self.session,
            workflows=list_workflows(),
        )
        results: list[ToolResult] = []
        queued: list[int] = []
        for i, call in enumerate(calls):
            if i >= self._max_steps:
                results.append(ToolResult(
                    name=call.name, ok=False,
                    content=f"max_steps={self._max_steps} reached",
                ))
                break
            res = self._dispatch(call)
            results.append(res)
            queued.extend(res.queued_ids)
        return AgentResult(session=self.session, tool_results=results,
                           queued_ids=queued)

    # --- tool dispatch -----------------------------------------------------

    def _dispatch(self, call: ToolCall) -> ToolResult:
        handler = _HANDLERS.get(call.name)
        if handler is None:
            return ToolResult(
                name=call.name, ok=False,
                content=f"unknown tool: {call.name}",
            )
        try:
            return handler(self, call.arguments)
        except (KeyError, ValueError, TypeError) as exc:
            return ToolResult(name=call.name, ok=False, content=str(exc))


# --- tool handlers ---------------------------------------------------------

def _h_list(agent: Agent, args: dict) -> ToolResult:
    names = ", ".join(w.name for w in list_workflows())
    return ToolResult(name="list_workflows", ok=True, content=names)


def _h_select(agent: Agent, args: dict) -> ToolResult:
    name = args["name"]
    spec = next((w for w in list_workflows() if w.name == name), None)
    if spec is None:
        return ToolResult(name="select_workflow", ok=False,
                          content=f"unknown workflow: {name}")
    agent.session.workflow = name
    # Reseed defaults from the spec (preserve user prompt).
    prompt = agent.session.params.prompt
    negative = agent.session.params.negative_prompt
    agent.session.params = WorkflowParams(**{
        **asdict(spec.default_params),
        "prompt": prompt,
        "negative_prompt": negative,
    })
    return ToolResult(name="select_workflow", ok=True,
                      content=f"workflow={name}")


def _h_set_prompt(agent, args):
    agent.session.params.prompt = str(args["text"])
    return ToolResult(name="set_prompt", ok=True, content="prompt set")


def _h_set_negative(agent, args):
    agent.session.params.negative_prompt = str(args["text"])
    return ToolResult(name="set_negative_prompt", ok=True,
                      content="negative prompt set")


def _h_set_resolution(agent, args):
    w = int(args["width"])
    h = int(args["height"])
    if w <= 0 or h <= 0 or w > 8192 or h > 8192:
        raise ValueError(f"invalid resolution {w}x{h}")
    agent.session.params.width = w
    agent.session.params.height = h
    return ToolResult(name="set_resolution", ok=True, content=f"{w}x{h}")


def _h_set_steps(agent, args):
    n = int(args["steps"])
    if not (1 <= n <= 200):
        raise ValueError(f"steps out of range: {n}")
    agent.session.params.steps = n
    return ToolResult(name="set_steps", ok=True, content=f"steps={n}")


def _h_set_cfg(agent, args):
    cfg = float(args["cfg"])
    if not (0 <= cfg <= 30):
        raise ValueError(f"cfg out of range: {cfg}")
    agent.session.params.cfg = cfg
    return ToolResult(name="set_cfg", ok=True, content=f"cfg={cfg}")


def _h_set_seed(agent, args):
    agent.session.params.seed = int(args["seed"])
    return ToolResult(name="set_seed", ok=True,
                      content=f"seed={agent.session.params.seed}")


def _h_set_frames(agent, args):
    n = int(args["frames"])
    if not (1 <= n <= 1000):
        raise ValueError(f"frames out of range: {n}")
    agent.session.params.frames = n
    return ToolResult(name="set_frames", ok=True, content=f"frames={n}")


def _h_set_fps(agent, args):
    n = int(args["fps"])
    if not (1 <= n <= 120):
        raise ValueError(f"fps out of range: {n}")
    agent.session.params.fps = n
    return ToolResult(name="set_fps", ok=True, content=f"fps={n}")


def _h_queue(agent: Agent, args: dict) -> ToolResult:
    count = int(args.get("count", 1))
    if not (1 <= count <= 64):
        raise ValueError(f"count out of range: {count}")
    queued: list[int] = []
    base = WorkflowParams(**asdict(agent.session.params))
    seed = base.seed
    for i in range(count):
        params = WorkflowParams(**asdict(base))
        params.seed = seed + i
        # Validate: builder will raise if its inputs are bad.
        build(agent.session.workflow, params)
        job = agent.queue.enqueue(agent.session.workflow, asdict(params))
        queued.append(job.id)
    return ToolResult(name="queue", ok=True,
                      content=f"queued {count} job(s): {queued}",
                      queued_ids=queued)


_HANDLERS: dict[str, Callable[[Agent, dict], ToolResult]] = {
    "list_workflows": _h_list,
    "select_workflow": _h_select,
    "set_prompt": _h_set_prompt,
    "set_negative_prompt": _h_set_negative,
    "set_resolution": _h_set_resolution,
    "set_steps": _h_set_steps,
    "set_cfg": _h_set_cfg,
    "set_seed": _h_set_seed,
    "set_frames": _h_set_frames,
    "set_fps": _h_set_fps,
    "queue": _h_queue,
}
