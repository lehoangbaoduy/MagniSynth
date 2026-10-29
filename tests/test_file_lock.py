"""Tests for the cross-process write lock (upload_features_PRD UP-NFR6)."""
import subprocess
import sys
import threading

import pytest

from magniprep.file_lock import LOCK_FILENAME, LockTimeoutError, file_lock, output_write_lock


def test_creates_the_lock_file_and_its_folder(tmp_path):
    with output_write_lock(tmp_path / "out"):
        assert (tmp_path / "out" / LOCK_FILENAME).exists()


def test_a_second_holder_in_the_same_process_waits_then_times_out(tmp_path):
    lock = tmp_path / LOCK_FILENAME
    holding, release = threading.Event(), threading.Event()

    def holder():
        with file_lock(lock):
            holding.set()
            release.wait(5)

    t = threading.Thread(target=holder)
    t.start()
    assert holding.wait(5)
    with pytest.raises(LockTimeoutError):
        with file_lock(lock, timeout=0.1):
            pass
    release.set()
    t.join(5)
    with file_lock(lock, timeout=1):  # free again
        pass


def test_another_process_holding_the_lock_blocks_us(tmp_path):
    lock = tmp_path / LOCK_FILENAME
    code = (
        "import sys, time; from magniprep.file_lock import file_lock\n"
        f"with file_lock(__import__('pathlib').Path({str(lock)!r})):\n"
        "    print('held', flush=True); sys.stdin.readline()\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "held"
        with pytest.raises(LockTimeoutError):
            with file_lock(lock, timeout=0.2):
                pass
    finally:
        proc.stdin.write("\n")
        proc.stdin.flush()
        proc.wait(5)
    with file_lock(lock, timeout=1):
        pass


def test_the_lock_is_released_when_the_body_raises(tmp_path):
    lock = tmp_path / LOCK_FILENAME
    with pytest.raises(RuntimeError):
        with file_lock(lock):
            raise RuntimeError("boom")
    with file_lock(lock, timeout=0.5):
        pass


def test_timeout_error_is_a_timeout_error():
    assert issubclass(LockTimeoutError, TimeoutError)
