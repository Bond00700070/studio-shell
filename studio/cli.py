"""`studio` CLI — entry point for everything."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

from .agent import Agent, EchoBackend
from .civitai import CivitAIClient
from .civitai.gate import PolicyError
from .comfy import ComfyClient
from .config import StudioConfig, load
from .gallery import Gallery
from .installer import plan_install
from .installer.installer import run_install
from .queue import JobQueue, JobStatus


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    )
    parser = _build_parser()
    args = parser.parse_args(argv)

    cfg = load(Path(args.config) if args.config else None)
    cfg.ensure_dirs()

    handler = _COMMANDS.get(args.cmd)
    if handler is None:
        parser.print_help()
        return 2
    return handler(args, cfg) or 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="studio")
    p.add_argument("--config", help="path to config.toml")
    sub = p.add_subparsers(dest="cmd")

    s = sub.add_parser("install",
                       help="clone + set up ComfyUI")
    s.add_argument("--cuda", help="cuda version (e.g. 12.1) or omit for CPU")
    s.add_argument("--dry-run", action="store_true",
                   help="print steps without executing")

    s = sub.add_parser("serve", help="start the studio web UI + API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)

    s = sub.add_parser("worker", help="run the queue worker")

    s = sub.add_parser("agent", help="one-off chat to the agent")
    s.add_argument("instruction")

    s = sub.add_parser("queue", help="list / cancel jobs")
    s.add_argument("action", choices=["list", "cancel"])
    s.add_argument("job_id", nargs="?", type=int)
    s.add_argument("--status", choices=[s.value for s in JobStatus])

    s = sub.add_parser("gallery", help="list gallery entries")
    s.add_argument("--limit", type=int, default=50)

    s = sub.add_parser("civitai", help="CivitAI helpers")
    s.add_argument("action", choices=["info", "download"])
    s.add_argument("model_id", type=int)
    s.add_argument("--version-id", type=int)
    s.add_argument("--allow-mature", action="store_true",
                   help="permit downloads CivitAI tags as adult")
    s.add_argument("--dest", help="output directory (default: <root>/models)")

    return p


# --- handlers --------------------------------------------------------------

def cmd_install(args, cfg: StudioConfig) -> int:
    install_dir = (cfg.comfy_install_dir or cfg.root / "comfy").expanduser()
    plan = plan_install(install_dir, cuda=args.cuda)
    print(f"install dir: {plan.install_dir}")
    print(f"torch index: {plan.torch_index}")
    print("steps:")
    for step in plan.steps:
        print("  $", " ".join(step))
    if args.dry_run:
        return 0
    run_install(plan)
    return 0


def cmd_serve(args, cfg: StudioConfig) -> int:
    import uvicorn
    from .api import create_app
    queue = JobQueue(cfg.db_path)
    try:
        app = create_app(cfg, queue=queue)
        uvicorn.run(app, host=args.host, port=args.port,
                    log_level="info", access_log=False)
    finally:
        queue.close()
    return 0


def cmd_worker(args, cfg: StudioConfig) -> int:
    from .worker import Worker
    queue = JobQueue(cfg.db_path)
    comfy = ComfyClient(cfg.comfy_url)
    try:
        if not comfy.is_alive():
            print(f"warning: ComfyUI is not reachable at {cfg.comfy_url}",
                  file=sys.stderr)
        Worker(queue, comfy, cfg.outputs_dir).run_forever()
    except KeyboardInterrupt:
        return 0
    finally:
        queue.close()
        comfy.close()
    return 0


def cmd_agent(args, cfg: StudioConfig) -> int:
    queue = JobQueue(cfg.db_path)
    try:
        agent = Agent(EchoBackend(), queue)
        result = agent.chat(args.instruction)
        for tr in result.tool_results:
            sym = "✓" if tr.ok else "✗"
            print(f"  {sym} {tr.name}: {tr.content}")
        print(f"workflow: {result.session.workflow}")
        if result.queued_ids:
            print(f"queued: {result.queued_ids}")
    finally:
        queue.close()
    return 0


def cmd_queue(args, cfg: StudioConfig) -> int:
    queue = JobQueue(cfg.db_path)
    try:
        if args.action == "list":
            status = JobStatus(args.status) if args.status else None
            for j in queue.list(status, limit=200):
                print(f"{j.id:5d} {j.status.value:9s} {j.workflow:24s} "
                      f"retries={j.retries}/{j.max_retries}")
            return 0
        if args.action == "cancel":
            if args.job_id is None:
                print("usage: studio queue cancel <job_id>", file=sys.stderr)
                return 2
            j = queue.cancel(args.job_id)
            print(f"job {j.id} -> {j.status.value}")
            return 0
    finally:
        queue.close()
    return 0


def cmd_gallery(args, cfg: StudioConfig) -> int:
    g = Gallery(cfg.outputs_dir)
    for e in g.list(limit=args.limit):
        wf = e.workflow or "?"
        prompt = (e.prompt or "")[:60]
        print(f"{e.path}\n    {wf}: {prompt}")
    return 0


def cmd_civitai(args, cfg: StudioConfig) -> int:
    c = CivitAIClient(token=cfg.civitai_token)
    try:
        if args.action == "info":
            data = c.get_model(args.model_id)
            decision = c.classify(args.model_id, version_id=args.version_id)
            print(json.dumps({
                "name": data.get("name"),
                "type": data.get("type"),
                "policy": decision.policy.value,
                "reason": decision.reason,
                "matched": decision.matched_terms,
            }, indent=2))
            return 0
        if args.action == "download":
            if args.version_id is None:
                print("--version-id is required", file=sys.stderr)
                return 2
            dest = Path(args.dest).expanduser() if args.dest else cfg.models_dir
            try:
                p = c.download(args.model_id, args.version_id, dest,
                               allow_mature=args.allow_mature or cfg.allow_mature)
            except PolicyError as exc:
                print(f"refused: {exc}", file=sys.stderr)
                return 1
            print(f"downloaded: {p}")
            return 0
    finally:
        c.close()
    return 0


_COMMANDS = {
    "install": cmd_install,
    "serve": cmd_serve,
    "worker": cmd_worker,
    "agent": cmd_agent,
    "queue": cmd_queue,
    "gallery": cmd_gallery,
    "civitai": cmd_civitai,
}


if __name__ == "__main__":
    sys.exit(main())
