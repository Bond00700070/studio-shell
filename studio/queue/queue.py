"""SQLite-backed job queue with retries and cancellation.

Each job records the workflow name, parameter JSON, status, retry count,
and (on success) the produced output paths. The queue is process-safe via
SQLite's WAL mode so a worker can be running while the API enqueues new
jobs.
"""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, List, Optional


SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workflow TEXT NOT NULL,
    params_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    retries INTEGER NOT NULL DEFAULT 0,
    max_retries INTEGER NOT NULL DEFAULT 1,
    error TEXT,
    outputs_json TEXT,
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS jobs_status_idx ON jobs (status, id);
"""


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Job:
    id: int
    workflow: str
    params: dict
    status: JobStatus
    retries: int
    max_retries: int
    error: Optional[str]
    outputs: List[str]
    created_at: float
    started_at: Optional[float]
    finished_at: Optional[float]


class JobQueue:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, isolation_level=None,
                                     check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript("PRAGMA journal_mode=WAL;\n" + SCHEMA)

    def close(self) -> None:
        self._conn.close()

    # --- writes ------------------------------------------------------------

    def enqueue(self, workflow: str, params: dict, *, max_retries: int = 1) -> Job:
        now = time.time()
        cur = self._conn.execute(
            "INSERT INTO jobs (workflow, params_json, max_retries, created_at) "
            "VALUES (?, ?, ?, ?)",
            (workflow, json.dumps(params), max_retries, now),
        )
        job_id = cur.lastrowid
        return self.get(job_id)  # type: ignore[arg-type]

    def claim_next(self) -> Optional[Job]:
        """Atomically transition the oldest pending job to RUNNING."""
        with self._conn:
            row = self._conn.execute(
                "SELECT id FROM jobs WHERE status = ? ORDER BY id LIMIT 1",
                (JobStatus.PENDING.value,),
            ).fetchone()
            if row is None:
                return None
            now = time.time()
            self._conn.execute(
                "UPDATE jobs SET status = ?, started_at = ? WHERE id = ?",
                (JobStatus.RUNNING.value, now, row["id"]),
            )
            return self.get(row["id"])

    def mark_success(self, job_id: int, outputs: Iterable[str]) -> Job:
        now = time.time()
        self._conn.execute(
            "UPDATE jobs SET status = ?, outputs_json = ?, finished_at = ? "
            "WHERE id = ?",
            (JobStatus.SUCCESS.value, json.dumps(list(outputs)), now, job_id),
        )
        return self.get(job_id)  # type: ignore[return-value]

    def mark_failed(self, job_id: int, error: str) -> Job:
        """Mark a job failed, retrying if its retry budget allows."""
        with self._conn:
            row = self._conn.execute(
                "SELECT retries, max_retries FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown job {job_id}")
            now = time.time()
            new_retries = (row["retries"] or 0) + 1
            if new_retries <= row["max_retries"]:
                self._conn.execute(
                    "UPDATE jobs SET status = ?, retries = ?, error = ?, "
                    "started_at = NULL WHERE id = ?",
                    (JobStatus.PENDING.value, new_retries, error, job_id),
                )
            else:
                self._conn.execute(
                    "UPDATE jobs SET status = ?, retries = ?, error = ?, "
                    "finished_at = ? WHERE id = ?",
                    (JobStatus.FAILED.value, new_retries, error, now, job_id),
                )
        return self.get(job_id)  # type: ignore[return-value]

    def cancel(self, job_id: int) -> Job:
        """Cancel a pending or running job."""
        now = time.time()
        with self._conn:
            row = self._conn.execute(
                "SELECT status FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown job {job_id}")
            if row["status"] in (JobStatus.SUCCESS.value, JobStatus.FAILED.value,
                                  JobStatus.CANCELLED.value):
                return self.get(job_id)  # type: ignore[return-value]
            self._conn.execute(
                "UPDATE jobs SET status = ?, finished_at = ? WHERE id = ?",
                (JobStatus.CANCELLED.value, now, job_id),
            )
        return self.get(job_id)  # type: ignore[return-value]

    # --- reads -------------------------------------------------------------

    def get(self, job_id: int) -> Optional[Job]:
        row = self._conn.execute(
            "SELECT * FROM jobs WHERE id = ?", (job_id,),
        ).fetchone()
        if row is None:
            return None
        return _row_to_job(row)

    def list(self, status: Optional[JobStatus] = None, limit: int = 100) -> List[Job]:
        if status is None:
            rows = self._conn.execute(
                "SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM jobs WHERE status = ? ORDER BY id DESC LIMIT ?",
                (status.value, limit),
            ).fetchall()
        return [_row_to_job(r) for r in rows]


def _row_to_job(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"],
        workflow=row["workflow"],
        params=json.loads(row["params_json"]),
        status=JobStatus(row["status"]),
        retries=row["retries"],
        max_retries=row["max_retries"],
        error=row["error"],
        outputs=json.loads(row["outputs_json"]) if row["outputs_json"] else [],
        created_at=row["created_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
    )
