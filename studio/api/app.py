"""FastAPI app — exposes the studio over HTTP."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from starlette.requests import Request

from studio.agent import Agent, EchoBackend
from studio.config import StudioConfig
from studio.gallery import Gallery
from studio.queue import JobQueue, JobStatus
from studio.workflows import list_workflows
from studio.workflows.registry import WorkflowParams


# --- request bodies --------------------------------------------------------

class EnqueueBody(BaseModel):
    workflow: str
    params: dict


class ChatBody(BaseModel):
    message: str


# --- factory ---------------------------------------------------------------

def create_app(cfg: StudioConfig, *, queue: JobQueue,
               gallery: Optional[Gallery] = None) -> FastAPI:
    """Build a FastAPI app bound to the given config + queue."""
    cfg.ensure_dirs()
    if gallery is None:
        gallery = Gallery(cfg.outputs_dir)

    app = FastAPI(title="lowvram-studio", version="0.1.0")

    web_root = Path(__file__).parent.parent / "web"
    static_dir = web_root / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    templates = Jinja2Templates(directory=str(web_root / "templates"))

    # ---- pages ------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return templates.TemplateResponse(
            request=request, name="index.html",
            context={"workflows": [asdict(w) | {"default_params": asdict(w.default_params)}
                                    for w in list_workflows()]},
        )

    # ---- workflows --------------------------------------------------------

    @app.get("/api/workflows")
    def workflows():
        return [{
            "name": w.name,
            "kind": w.kind,
            "description": w.description,
            "vram_gb": w.vram_gb,
            "default_params": asdict(w.default_params),
            "notes": w.notes,
        } for w in list_workflows()]

    # ---- queue ------------------------------------------------------------

    @app.get("/api/jobs")
    def jobs(status: Optional[JobStatus] = None, limit: int = 100):
        return [_job_view(j) for j in queue.list(status, limit)]

    @app.get("/api/jobs/{job_id}")
    def job(job_id: int):
        j = queue.get(job_id)
        if j is None:
            raise HTTPException(404, "no such job")
        return _job_view(j)

    @app.post("/api/jobs", status_code=201)
    def enqueue(body: EnqueueBody):
        try:
            # Validate by attempting to build the graph.
            from studio.workflows import build
            build(body.workflow, WorkflowParams(**body.params))
        except (KeyError, ValueError, TypeError) as exc:
            raise HTTPException(400, str(exc))
        j = queue.enqueue(body.workflow, body.params)
        return _job_view(j)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: int):
        try:
            return _job_view(queue.cancel(job_id))
        except KeyError:
            raise HTTPException(404, "no such job")

    # ---- gallery ----------------------------------------------------------

    @app.get("/api/gallery")
    def gallery_list(limit: int = 200):
        return [{
            "path": str(e.path),
            "rel_path": str(e.path.relative_to(cfg.outputs_dir))
                         if cfg.outputs_dir in e.path.parents else e.path.name,
            "size_bytes": e.size_bytes,
            "mtime": e.mtime,
            "workflow": e.workflow,
            "prompt": e.prompt,
            "params": e.params,
        } for e in gallery.list(limit=limit)]

    @app.get("/api/gallery/file")
    def gallery_file(rel: str):
        target = (cfg.outputs_dir / rel).resolve()
        try:
            target.relative_to(cfg.outputs_dir.resolve())
        except ValueError:
            raise HTTPException(400, "path escapes outputs root")
        if not target.is_file():
            raise HTTPException(404, "no such file")
        return FileResponse(target)

    # ---- agent ------------------------------------------------------------

    @app.post("/api/chat")
    def chat(body: ChatBody):
        agent = Agent(EchoBackend(), queue)
        result = agent.chat(body.message)
        return {
            "session": result.session.to_view(),
            "tools": [{
                "name": r.name, "ok": r.ok, "content": r.content,
                "queued_ids": r.queued_ids,
            } for r in result.tool_results],
            "queued_ids": result.queued_ids,
        }

    @app.get("/api/health")
    def health():
        return {"ok": True}

    return app


def _job_view(j) -> dict:
    return {
        "id": j.id,
        "workflow": j.workflow,
        "params": j.params,
        "status": j.status.value,
        "retries": j.retries,
        "max_retries": j.max_retries,
        "error": j.error,
        "outputs": j.outputs,
        "created_at": j.created_at,
        "started_at": j.started_at,
        "finished_at": j.finished_at,
    }
