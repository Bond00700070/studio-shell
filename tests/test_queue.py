"""Job-queue tests."""
from __future__ import annotations

import pytest

from studio.queue import JobQueue, JobStatus


@pytest.fixture
def q(tmp_path):
    qq = JobQueue(tmp_path / "q.sqlite3")
    yield qq
    qq.close()


def test_enqueue_returns_job(q):
    j = q.enqueue("flux-schnell-fp8", {"prompt": "cat"}, max_retries=2)
    assert j.id == 1
    assert j.status is JobStatus.PENDING
    assert j.params == {"prompt": "cat"}
    assert j.max_retries == 2


def test_claim_next_transitions_to_running(q):
    j = q.enqueue("flux-schnell-fp8", {"prompt": "cat"})
    claimed = q.claim_next()
    assert claimed is not None and claimed.id == j.id
    assert claimed.status is JobStatus.RUNNING
    assert claimed.started_at is not None


def test_claim_next_empty_returns_none(q):
    assert q.claim_next() is None


def test_claim_next_skips_running_and_succeeded(q):
    j1 = q.enqueue("a", {})
    j2 = q.enqueue("b", {})
    c1 = q.claim_next()
    assert c1.id == j1.id
    q.mark_success(j1.id, ["out.png"])
    c2 = q.claim_next()
    assert c2 is not None and c2.id == j2.id


def test_mark_success_records_outputs(q):
    j = q.enqueue("flux", {})
    q.claim_next()
    done = q.mark_success(j.id, ["a.png", "b.png"])
    assert done.status is JobStatus.SUCCESS
    assert done.outputs == ["a.png", "b.png"]
    assert done.finished_at is not None


def test_mark_failed_retries_until_budget_exhausted(q):
    j = q.enqueue("flux", {}, max_retries=2)
    q.claim_next()

    after1 = q.mark_failed(j.id, "boom")
    assert after1.status is JobStatus.PENDING
    assert after1.retries == 1
    assert after1.error == "boom"

    q.claim_next()
    after2 = q.mark_failed(j.id, "boom2")
    assert after2.status is JobStatus.PENDING
    assert after2.retries == 2

    q.claim_next()
    after3 = q.mark_failed(j.id, "boom3")
    assert after3.status is JobStatus.FAILED
    assert after3.retries == 3
    assert after3.finished_at is not None


def test_cancel_pending(q):
    j = q.enqueue("flux", {})
    cancelled = q.cancel(j.id)
    assert cancelled.status is JobStatus.CANCELLED
    assert q.claim_next() is None


def test_cancel_completed_is_noop(q):
    j = q.enqueue("flux", {})
    q.claim_next()
    q.mark_success(j.id, ["x.png"])
    after = q.cancel(j.id)
    assert after.status is JobStatus.SUCCESS


def test_list_filters_by_status(q):
    a = q.enqueue("flux", {})
    b = q.enqueue("flux", {})
    q.claim_next()
    q.mark_success(a.id, ["x.png"])

    pending = q.list(JobStatus.PENDING)
    assert [j.id for j in pending] == [b.id]
    success = q.list(JobStatus.SUCCESS)
    assert [j.id for j in success] == [a.id]
    all_jobs = q.list()
    assert sorted(j.id for j in all_jobs) == [a.id, b.id]


def test_persistence_across_connections(tmp_path):
    p = tmp_path / "q.sqlite3"
    q1 = JobQueue(p)
    q1.enqueue("flux", {"prompt": "x"})
    q1.close()

    q2 = JobQueue(p)
    try:
        rows = q2.list()
        assert len(rows) == 1
        assert rows[0].params == {"prompt": "x"}
    finally:
        q2.close()
