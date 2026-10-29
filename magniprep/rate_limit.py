"""Per-client write budgets for hosted mode (security review UP-3; upload_features_PRD §15).

Any passphrase holder can write, so without a budget one guest could fill the
change log (which then refuses every change), the trash (which holds deleted
uploads for 30 days) or the disk. Each client key gets a sliding one-hour
window of changes and of uploaded bytes. Keys are client addresses, because
guest names are self-declared; a None key (the local single-operator app) is
never limited. A refused attempt costs nothing.
"""
import math
import threading
import time
from collections import deque
from collections.abc import Callable

WINDOW_SECONDS = 3600
MAX_TRACKED_KEYS = 10_000


class RateLimitError(RuntimeError):
    def __init__(self, message: str, retry_after_seconds: int):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class WriteBudget:
    def __init__(self, max_changes_per_hour: int, max_upload_bytes_per_hour: int,
                 clock: Callable[[], float] = time.monotonic):
        self._max_changes = max_changes_per_hour
        self._max_bytes = max_upload_bytes_per_hour
        self._clock = clock
        self._lock = threading.Lock()
        self._events: dict[str, deque[tuple[float, int]]] = {}

    def _recent(self, key: str, now: float) -> deque[tuple[float, int]]:
        events = self._events.setdefault(key, deque())
        while events and events[0][0] <= now - WINDOW_SECONDS:
            events.popleft()
        return events

    def spend(self, key: str | None, upload_bytes: int = 0) -> None:
        """Record one change (and its upload bytes) for `key`, or raise RateLimitError."""
        if key is None:
            return
        with self._lock:
            now = self._clock()
            if key not in self._events and len(self._events) >= MAX_TRACKED_KEYS:
                del self._events[next(iter(self._events))]
            events = self._recent(key, now)
            retry = max(1, math.ceil(events[0][0] + WINDOW_SECONDS - now)) if events else 1
            if len(events) >= self._max_changes:
                raise RateLimitError("too many changes from this client; try again later", retry)
            if sum(size for _, size in events) + upload_bytes > self._max_bytes:
                raise RateLimitError("upload limit for this client reached; try again later", retry)
            events.append((now, upload_bytes))
