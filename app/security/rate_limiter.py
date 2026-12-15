"""In-memory per-subject sliding-window rate limiter."""

from __future__ import annotations

import threading
import time
from collections import deque

from app.core.exceptions import RateLimitExceededError


class SlidingWindowRateLimiter:
    """Enforces per-user or per-IP request rate limits to protect OCR CPU/GPU capacity."""

    def __init__(self, *, requests_per_minute: int = 30, window_seconds: float = 60.0) -> None:
        self.requests_per_minute = max(1, requests_per_minute)
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def check(self, subject_key: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            dq = self._buckets.setdefault(subject_key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.requests_per_minute:
                oldest = dq[0]
                retry_after = max(1, int(self.window_seconds - (now - oldest)) + 1)
                raise RateLimitExceededError(retry_after_seconds=retry_after)
            dq.append(now)

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
