"""Tests for the maintenance sweep (upload_features_PRD UP-FR23a purge, §10 interrupted uploads,
§9.2 thumbnail pruning): run at startup and on an interval."""
import os
import threading
import time
from datetime import datetime, timedelta, timezone

from magniprep.maintenance import run_maintenance, start_maintenance
from magniprep.object_trash import move_to_trash
from magniprep.upload_config import UploadConfig


def test_one_sweep_purges_trash_incoming_and_thumbnails(tmp_path):
    now = datetime(2026, 10, 27, 12, tzinfo=timezone.utc)
    trash, cache, log = tmp_path / "trash", tmp_path / "cache", tmp_path / "log.jsonl"
    src = tmp_path / "x.bmp"
    src.write_bytes(b"x")
    move_to_trash(trash, "Old", src, None, now - timedelta(days=40))
    (cache / "incoming").mkdir(parents=True)
    stale_part = cache / "incoming" / "a.part"
    stale_part.write_bytes(b"x")
    os.utime(stale_part, (now.timestamp() - 7200,) * 2)
    (cache / "thumbs").mkdir()
    stale_thumb = cache / "thumbs" / "k.jpg"
    stale_thumb.write_bytes(b"x")
    os.utime(stale_thumb, (now.timestamp() - 40 * 86400,) * 2)
    result = run_maintenance(trash, cache, log, UploadConfig(), now)
    assert result == {"trash_purged": 1, "incoming_removed": 1, "thumbnails_removed": 1}
    assert not stale_part.exists() and not stale_thumb.exists()


def test_the_background_sweep_runs_at_once_and_then_repeats(tmp_path):
    calls = []
    stop = threading.Event()
    seen_twice = threading.Event()

    def sweep():
        calls.append(time.monotonic())
        if len(calls) >= 2:
            seen_twice.set()

    thread = start_maintenance(sweep, interval_seconds=0.05, stop=stop)
    assert seen_twice.wait(5)
    stop.set()
    thread.join(5)
    assert not thread.is_alive()


def test_a_failing_sweep_does_not_kill_the_thread(tmp_path, capsys):
    stop = threading.Event()
    ran_after_failure = threading.Event()
    calls = []

    def sweep():
        calls.append(1)
        if len(calls) == 1:
            raise OSError("disk hiccup")
        ran_after_failure.set()

    thread = start_maintenance(sweep, interval_seconds=0.05, stop=stop)
    assert ran_after_failure.wait(5)
    stop.set()
    thread.join(5)
    assert "disk hiccup" in capsys.readouterr().err


def test_the_purge_waits_for_the_write_lock_and_skips_a_round_if_busy(tmp_path):
    from magniprep.file_lock import output_write_lock
    now = datetime(2026, 10, 27, 12, tzinfo=timezone.utc)
    src = tmp_path / "x.bmp"
    src.write_bytes(b"x")
    move_to_trash(tmp_path / "trash", "Old", src, None, now - timedelta(days=40))
    with output_write_lock(tmp_path / "output"):
        result = run_maintenance(tmp_path / "trash", tmp_path / "cache", tmp_path / "log.jsonl", UploadConfig(), now,
                                 output_root=tmp_path / "output", lock_timeout=0.1)
    assert result["trash_purged"] == 0  # skipped this round, not interleaved with a writer
    result = run_maintenance(tmp_path / "trash", tmp_path / "cache", tmp_path / "log.jsonl", UploadConfig(), now,
                             output_root=tmp_path / "output", lock_timeout=0.1)
    assert result["trash_purged"] == 1
