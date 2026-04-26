"""Queue worker — pulls jobs, builds graphs, submits to ComfyUI, records
outputs. The worker is a synchronous loop suitable for being driven by a
single thread or process. It has no global state and can run as many
parallel instances as you have GPUs (or just one for low-VRAM rigs).
"""
from __future__ import annotations

import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from .comfy.client import ComfyClient, ComfyError
from .gallery import write_sidecar
from .queue import Job, JobQueue, JobStatus
from .workflows import build
from .workflows.registry import WorkflowParams


log = logging.getLogger(__name__)


class Worker:
    def __init__(self, queue: JobQueue, comfy: ComfyClient,
                 outputs_dir: Path):
        self.queue = queue
        self.comfy = comfy
        self.outputs_dir = Path(outputs_dir)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    def run_once(self) -> Optional[Job]:
        """Process the next pending job. Returns the (final) job state, or
        None if the queue was empty."""
        job = self.queue.claim_next()
        if job is None:
            return None
        try:
            params = WorkflowParams(**job.params)
            graph = build(job.workflow, params)
            prompt_id = self.comfy.submit(graph)
            result = self.comfy.wait(prompt_id)
            paths = self._save_outputs(result.outputs, params, job.workflow)
            return self.queue.mark_success(job.id, [str(p) for p in paths])
        except (ComfyError, ValueError, KeyError, OSError) as exc:
            log.exception("job %s failed", job.id)
            return self.queue.mark_failed(job.id, str(exc))

    def run_forever(self, *, idle_sleep: float = 1.0,
                    stop: "Optional[callable]" = None) -> None:  # type: ignore[type-arg]
        while not (stop and stop()):
            done = self.run_once()
            if done is None:
                time.sleep(idle_sleep)

    def _save_outputs(self, outputs: list[dict], params: WorkflowParams,
                      workflow: str) -> list[Path]:
        saved: list[Path] = []
        for o in outputs:
            data = self.comfy.download(
                o["filename"],
                subfolder=o.get("subfolder", ""),
                type_=o.get("type", "output"),
            )
            sub = o.get("subfolder", "")
            target_dir = self.outputs_dir / sub if sub else self.outputs_dir
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / o["filename"]
            target.write_bytes(data)
            write_sidecar(target, workflow=workflow,
                          prompt=params.prompt or "",
                          params=asdict(params))
            saved.append(target)
        return saved
