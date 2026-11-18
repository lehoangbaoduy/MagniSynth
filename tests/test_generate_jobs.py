"""magniprep.generate_jobs: one background generation at a time, with progress and cancel (GAN-FR45)."""
import threading

import pytest

from magniprep.generate_jobs import JobBusyError, JobRunner


def _blocking(release: threading.Event, total=4):
    def work(progress, cancelled):
        for done in range(1, total + 1):
            if cancelled():
                raise RuntimeError("stopped")
            progress(done, total)
            release.wait(5)
        return "g-result"
    return work


def test_a_job_runs_to_done_with_progress():
    runner = JobRunner()
    release = threading.Event()
    release.set()
    job = runner.start(_blocking(release))
    assert runner.wait(job, 5)
    status = runner.status(job)
    assert status["state"] == "done" and status["generation_id"] == "g-result"
    assert status["tiles_done"] == status["tiles_total"] == 4 and status["elapsed_s"] >= 0


def test_only_one_job_runs_at_a_time():
    runner = JobRunner()
    release = threading.Event()
    job = runner.start(_blocking(release))
    with pytest.raises(JobBusyError) as err:
        runner.start(_blocking(release))
    assert err.value.job_id == job
    release.set()
    assert runner.wait(job, 5)
    second = runner.start(_blocking(release))
    assert runner.wait(second, 5) and runner.status(second)["state"] == "done"


def test_cancel_stops_the_job_and_reports_cancelled():
    runner = JobRunner()
    release = threading.Event()
    job = runner.start(_blocking(release, total=50))
    assert runner.cancel(job) is True
    release.set()
    assert runner.wait(job, 5)
    status = runner.status(job)
    assert status["state"] == "cancelled" and status["generation_id"] is None
    assert runner.cancel("nope") is False


def test_failures_are_reported_not_raised():
    runner = JobRunner()

    def boom(progress, cancelled):
        raise ValueError("model exploded")

    job = runner.start(boom)
    assert runner.wait(job, 5)
    status = runner.status(job)
    # internals (paths, library messages) stay in the terminal; the page gets a plain sentence (review S3)
    assert status["state"] == "failed" and "model exploded" not in status["error"] and "terminal" in status["error"]


def test_public_errors_pass_through():
    class Public(Exception):
        public = True

    runner = JobRunner()
    job = runner.start(lambda progress, cancelled: (_ for _ in ()).throw(Public("this image is not 8-bit")))
    assert runner.wait(job, 5) and runner.status(job)["error"] == "this image is not 8-bit"


def test_eta_comes_from_the_tile_rate():
    clock = iter([0.0, 10.0, 10.0, 10.0, 10.0, 10.0])
    runner = JobRunner(clock=lambda: next(clock, 10.0))
    gate = threading.Event()

    def work(progress, cancelled):
        progress(1, 5)
        gate.wait(5)
        return "g"

    job = runner.start(work)
    for _ in range(200):
        if runner.status(job)["tiles_done"] == 1:
            break
        threading.Event().wait(0.01)
    status = runner.status(job)
    assert status["state"] == "running" and status["eta_s"] == pytest.approx(40.0)
    gate.set()
    runner.wait(job, 5)


def test_unknown_jobs_have_no_status():
    assert JobRunner().status("missing") is None
