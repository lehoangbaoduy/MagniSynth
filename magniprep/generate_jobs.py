"""Background generation jobs (GAN-FR45): **one at a time**, with progress, ETA and cancel.

A job is a callable ``work(progress, cancelled) -> generation_id`` run on a daemon thread.
``progress(done, total)`` counts tiles; ``cancelled()`` turns True after ``cancel``. A job that
raises after a cancel request ends "cancelled"; any other exception ends "failed" with its
message (never re-raised into the server). Finished jobs are remembered (the last ``keep``)
so the page can still read their final status.
"""
import secrets
import sys
import threading
import time
import traceback
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

DEFAULT_KEEP = 20
GENERIC_FAILURE = "the generation failed; the details are in the app's terminal"


class JobBusyError(RuntimeError):
    def __init__(self, job_id: str):
        super().__init__(f"a generation is already running (job {job_id}); wait for it or cancel it")
        self.job_id = job_id


@dataclass
class _Job:
    job_id: str
    started: float
    thread: threading.Thread | None = None
    state: str = "running"
    done: int = 0
    total: int = 0
    ended: float | None = None
    error: str | None = None
    generation_id: str | None = None
    cancel: threading.Event = field(default_factory=threading.Event)


class JobRunner:
    def __init__(self, clock: Callable[[], float] = time.monotonic, keep: int = DEFAULT_KEEP):
        self._clock, self._keep = clock, keep
        self._jobs: OrderedDict[str, _Job] = OrderedDict()
        self._lock = threading.Lock()

    def start(self, work: Callable) -> str:
        with self._lock:
            running = next((j for j in self._jobs.values() if j.state == "running"), None)
            if running is not None:
                raise JobBusyError(running.job_id)
            job = _Job(job_id="j" + secrets.token_hex(8), started=self._clock())
            self._jobs[job.job_id] = job
            while len(self._jobs) > self._keep:
                oldest = next(iter(self._jobs))
                if self._jobs[oldest].state == "running":
                    break
                self._jobs.pop(oldest)
            job.thread = threading.Thread(target=self._run, args=(job, work), name=f"generate-{job.job_id}",
                                          daemon=True)
            job.thread.start()
        return job.job_id

    def _run(self, job: _Job, work: Callable) -> None:
        def progress(done: int, total: int) -> None:
            job.done, job.total = int(done), int(total)

        try:
            generation_id = work(progress, job.cancel.is_set)
        except BaseException as exc:  # noqa: BLE001 - reported through status, never into the server
            job.state = "cancelled" if job.cancel.is_set() else "failed"
            if job.state == "failed":
                # only messages written for the page are shown; library errors can carry paths (review S3)
                job.error = str(exc) if getattr(exc, "public", False) else GENERIC_FAILURE
                print(f"[generate] job {job.job_id} failed:", file=sys.stderr)
                traceback.print_exception(exc, file=sys.stderr)
        else:
            job.generation_id, job.state = generation_id, "done"
        finally:
            job.ended = self._clock()

    def status(self, job_id: str) -> dict | None:
        job = self._jobs.get(job_id)
        if job is None:
            return None
        elapsed = (job.ended if job.ended is not None else self._clock()) - job.started
        eta = None
        if job.state == "running" and job.done > 0 and job.total >= job.done:
            eta = round(elapsed / job.done * (job.total - job.done), 1)
        elif job.state == "done":
            eta = 0.0
        return {"job_id": job.job_id, "state": job.state, "tiles_done": job.done, "tiles_total": job.total,
                "elapsed_s": round(elapsed, 1), "eta_s": eta, "error": job.error,
                "generation_id": job.generation_id}

    def cancel(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job is None:
            return False
        job.cancel.set()
        return True

    def wait(self, job_id: str, timeout: float) -> bool:
        """True once the job has finished (tests and shutdown)."""
        job = self._jobs.get(job_id)
        if job is None or job.thread is None:
            return job is not None
        job.thread.join(timeout)
        return not job.thread.is_alive()
