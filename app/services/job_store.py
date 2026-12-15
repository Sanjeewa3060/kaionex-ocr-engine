"""Ephemeral user-scoped async job store for large-document processing."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

from app.schemas.ocr import AsyncJobResponse, OCRScanResponse


@dataclass
class _JobRecord:
    job_id: str
    user_id: str
    status: Literal["queued", "processing", "completed", "failed"] = "queued"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_at: str | None = None
    expires_at_mono: float = 0.0
    result: OCRScanResponse | None = None
    error: dict[str, Any] | None = None


class AsyncJobStore:
    """TTL-bounded in-memory store for asynchronous OCR jobs (zero long-term document retention)."""

    def __init__(self, *, ttl_seconds: int = 900) -> None:
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._jobs: dict[str, _JobRecord] = {}

    def _evict_expired(self) -> None:
        now = time.monotonic()
        expired = [jid for jid, rec in self._jobs.items() if rec.expires_at_mono <= now]
        for jid in expired:
            del self._jobs[jid]

    def create_job(self, user_id: str) -> str:
        job_id = f"job_{uuid.uuid4().hex[:16]}"
        with self._lock:
            self._evict_expired()
            self._jobs[job_id] = _JobRecord(
                job_id=job_id,
                user_id=user_id,
                status="queued",
                expires_at_mono=time.monotonic() + self.ttl_seconds,
            )
        return job_id

    def mark_processing(self, job_id: str) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].status = "processing"

    def mark_completed(self, job_id: str, result: OCRScanResponse) -> None:
        with self._lock:
            if job_id in self._jobs:
                rec = self._jobs[job_id]
                rec.status = "completed"
                rec.completed_at = datetime.now(timezone.utc).isoformat()
                rec.result = result

    def mark_failed(self, job_id: str, error_payload: dict[str, Any]) -> None:
        with self._lock:
            if job_id in self._jobs:
                rec = self._jobs[job_id]
                rec.status = "failed"
                rec.completed_at = datetime.now(timezone.utc).isoformat()
                rec.error = error_payload

    def get_job(self, job_id: str, *, user_id: str) -> AsyncJobResponse | None:
        with self._lock:
            self._evict_expired()
            rec = self._jobs.get(job_id)
            if rec is None or rec.user_id != user_id:
                return None
            return AsyncJobResponse(
                job_id=rec.job_id,
                status=rec.status,
                created_at=rec.created_at,
                completed_at=rec.completed_at,
                result=rec.result,
                error=rec.error,
            )
