"""Agent + EchoBackend tests."""
from __future__ import annotations

from dataclasses import asdict

import pytest

from studio.agent import Agent, AgentSession, EchoBackend, ToolCall, ToolResult, TOOLS
from studio.queue import JobQueue


@pytest.fixture
def queue(tmp_path):
    q = JobQueue(tmp_path / "q.sqlite3")
    yield q
    q.close()


def test_tools_schema_includes_required_tools():
    names = {t.name for t in TOOLS}
    expected = {
        "list_workflows", "select_workflow", "set_prompt",
        "set_negative_prompt", "set_resolution", "set_steps",
        "set_cfg", "set_seed", "set_frames", "set_fps", "queue",
    }
    assert expected <= names


# --- direct dispatch -------------------------------------------------------

class ScriptedBackend:
    def __init__(self, calls):
        self.calls = list(calls)

    def plan(self, instruction, *, session, workflows):
        return self.calls


def test_dispatch_select_workflow_changes_session(queue):
    a = Agent(ScriptedBackend([
        ToolCall("select_workflow", {"name": "sdxl-turbo-fp8"}),
    ]), queue)
    res = a.chat("anything")
    assert a.session.workflow == "sdxl-turbo-fp8"
    assert res.tool_results[0].ok is True


def test_dispatch_unknown_workflow_fails(queue):
    a = Agent(ScriptedBackend([
        ToolCall("select_workflow", {"name": "no-such"}),
    ]), queue)
    res = a.chat("x")
    assert res.tool_results[0].ok is False
    assert "unknown" in res.tool_results[0].content


def test_dispatch_unknown_tool_fails(queue):
    a = Agent(ScriptedBackend([
        ToolCall("brew_coffee", {}),
    ]), queue)
    res = a.chat("x")
    assert res.tool_results[0].ok is False


def test_setters_update_session(queue):
    a = Agent(ScriptedBackend([
        ToolCall("set_prompt", {"text": "a fox"}),
        ToolCall("set_negative_prompt", {"text": "blurry"}),
        ToolCall("set_resolution", {"width": 768, "height": 512}),
        ToolCall("set_steps", {"steps": 8}),
        ToolCall("set_cfg", {"cfg": 1.5}),
        ToolCall("set_seed", {"seed": 99}),
        ToolCall("set_frames", {"frames": 49}),
        ToolCall("set_fps", {"fps": 24}),
    ]), queue)
    res = a.chat("noop")
    assert all(r.ok for r in res.tool_results)
    p = a.session.params
    assert p.prompt == "a fox"
    assert p.negative_prompt == "blurry"
    assert (p.width, p.height) == (768, 512)
    assert p.steps == 8 and p.cfg == 1.5 and p.seed == 99
    assert p.frames == 49 and p.fps == 24


def test_invalid_resolution_rejected(queue):
    a = Agent(ScriptedBackend([
        ToolCall("set_resolution", {"width": -1, "height": 100}),
    ]), queue)
    res = a.chat("x")
    assert res.tool_results[0].ok is False


def test_invalid_steps_rejected(queue):
    a = Agent(ScriptedBackend([
        ToolCall("set_steps", {"steps": 0}),
    ]), queue)
    assert a.chat("x").tool_results[0].ok is False


def test_queue_enqueues_jobs(queue):
    a = Agent(ScriptedBackend([
        ToolCall("select_workflow", {"name": "flux-schnell-fp8"}),
        ToolCall("set_prompt", {"text": "fox"}),
        ToolCall("queue", {"count": 3}),
    ]), queue)
    res = a.chat("x")
    assert len(res.queued_ids) == 3
    jobs = queue.list()
    assert {j.id for j in jobs} == set(res.queued_ids)
    # Seeds should auto-increment.
    seeds = sorted(j.params["seed"] for j in jobs)
    assert seeds == [0, 1, 2]


def test_queue_count_out_of_range_fails(queue):
    a = Agent(ScriptedBackend([
        ToolCall("queue", {"count": 0}),
    ]), queue)
    assert a.chat("x").tool_results[0].ok is False


# --- echo backend ----------------------------------------------------------

def _names(calls):
    return [c.name for c in calls]


def test_echo_selects_flux_for_keyword():
    b = EchoBackend()
    plan = b.plan("use flux to make an image of a fox in snow",
                  session=AgentSession(), workflows=[])
    assert "select_workflow" in _names(plan)
    sel = next(c for c in plan if c.name == "select_workflow")
    assert sel.arguments["name"] == "flux-schnell-fp8"


def test_echo_selects_video_workflow_implicitly():
    b = EchoBackend()
    plan = b.plan("make a video of a rocket launch",
                  session=AgentSession(workflow="flux-schnell-fp8"),
                  workflows=[])
    sel = next(c for c in plan if c.name == "select_workflow")
    assert sel.arguments["name"] == "ltx-video"


def test_echo_extracts_resolution():
    b = EchoBackend()
    plan = b.plan("render a tree at 768x512",
                  session=AgentSession(), workflows=[])
    res = next(c for c in plan if c.name == "set_resolution")
    assert res.arguments == {"width": 768, "height": 512}


def test_echo_extracts_steps_cfg_seed():
    b = EchoBackend()
    plan = b.plan("a forest, 30 steps, cfg 6.5, seed 42",
                  session=AgentSession(), workflows=[])
    args = {c.name: c.arguments for c in plan}
    assert args["set_steps"] == {"steps": 30}
    assert args["set_cfg"] == {"cfg": 6.5}
    assert args["set_seed"] == {"seed": 42}


def test_echo_extracts_negative_prompt():
    b = EchoBackend()
    plan = b.plan("make an image of a cat. negative: blurry, low quality",
                  session=AgentSession(), workflows=[])
    n = next(c for c in plan if c.name == "set_negative_prompt")
    assert "blurry" in n.arguments["text"]


def test_echo_extracts_prompt_body():
    b = EchoBackend()
    plan = b.plan("make an image of a fox in snow",
                  session=AgentSession(), workflows=[])
    p = next(c for c in plan if c.name == "set_prompt")
    assert "fox" in p.arguments["text"] and "snow" in p.arguments["text"]


def test_echo_strips_flags_from_prompt():
    b = EchoBackend()
    plan = b.plan("render an image of a forest at 768x512, 30 steps, cfg 6",
                  session=AgentSession(), workflows=[])
    p = next(c for c in plan if c.name == "set_prompt")
    text = p.arguments["text"]
    assert "768" not in text and "30 steps" not in text and "cfg" not in text
    assert "forest" in text


def test_echo_renders_implicitly_on_render_verb(queue):
    a = Agent(EchoBackend(), queue)
    res = a.chat("render an image of a fox")
    assert len(res.queued_ids) == 1


def test_echo_explicit_queue_count(queue):
    a = Agent(EchoBackend(), queue)
    res = a.chat("flux: a fox in snow. queue 4")
    assert len(res.queued_ids) == 4


def test_echo_end_to_end_video(queue):
    a = Agent(EchoBackend(), queue)
    res = a.chat("make a video of a city street, 49 frames, 24 fps. queue")
    assert len(res.queued_ids) == 1
    job = queue.get(res.queued_ids[0])
    assert job.workflow == "ltx-video"
    assert job.params["frames"] == 49
    assert job.params["fps"] == 24
