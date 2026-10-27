"""One shared cap on concurrent full-image decodes (upload_features_PRD UP-NFR2,
UP-NFR3a).

A 5120x3840 capture decodes to ~20 MB and the runbook measured ~100 MB peak
per high-mag decode, so on the hosted 512 MB machine a handful of parallel
decodes is an out-of-memory kill. Every route that decodes a full image
(review cards, the raw-image viewer, thumbnailing, upload validation) takes a
slot here first. A caller that cannot get one within `wait_seconds` gets
DecodeBusyError, which the HTTP layer answers with 503 + Retry-After rather
than leaving the connection silent past the Fly proxy's idle timeout.
"""
import math
import threading
from collections.abc import Iterator
from contextlib import contextmanager


class DecodeBusyError(RuntimeError):
    """No decode slot became free in time."""

    def __init__(self, retry_after_seconds: int):
        super().__init__(f"image decoding is busy; retry in {retry_after_seconds}s")
        self.retry_after_seconds = retry_after_seconds


class DecodeLimiter:
    def __init__(self, max_concurrent: int, wait_seconds: float):
        if max_concurrent < 1:
            raise ValueError(f"max_concurrent must be at least 1, got {max_concurrent}")
        if wait_seconds <= 0:
            raise ValueError(f"wait_seconds must be positive, got {wait_seconds}")
        self._slots = threading.BoundedSemaphore(max_concurrent)
        self._wait_seconds = wait_seconds

    @contextmanager
    def slot(self) -> Iterator[None]:
        if not self._slots.acquire(timeout=self._wait_seconds):
            raise DecodeBusyError(max(1, math.ceil(self._wait_seconds)))
        try:
            yield
        finally:
            self._slots.release()
