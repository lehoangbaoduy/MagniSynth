"""Tests for the shared full-image decode limiter (upload_features_PRD UP-NFR2, UP-NFR3a)."""
import threading

import pytest

from magniprep.decode_limiter import DecodeBusyError, DecodeLimiter


def test_allows_up_to_the_limit_then_times_out():
    limiter = DecodeLimiter(max_concurrent=2, wait_seconds=0.05)
    with limiter.slot(), limiter.slot():
        with pytest.raises(DecodeBusyError):
            with limiter.slot():
                pass


def test_a_slot_is_released_even_when_the_body_raises():
    limiter = DecodeLimiter(max_concurrent=1, wait_seconds=0.05)
    with pytest.raises(RuntimeError):
        with limiter.slot():
            raise RuntimeError("decode failed")
    with limiter.slot():  # must not be stuck
        pass


def test_a_waiting_caller_gets_the_slot_once_it_is_released():
    limiter = DecodeLimiter(max_concurrent=1, wait_seconds=5)
    holding, release, got = threading.Event(), threading.Event(), threading.Event()

    def holder():
        with limiter.slot():
            holding.set()
            release.wait(5)

    def waiter():
        with limiter.slot():
            got.set()

    t1 = threading.Thread(target=holder)
    t1.start()
    assert holding.wait(5)
    t2 = threading.Thread(target=waiter)
    t2.start()
    assert not got.wait(0.05)  # still blocked while the holder has it
    release.set()
    assert got.wait(5)
    t1.join(5)
    t2.join(5)


def test_busy_error_carries_a_retry_hint():
    limiter = DecodeLimiter(max_concurrent=1, wait_seconds=0.01)
    with limiter.slot():
        with pytest.raises(DecodeBusyError) as info:
            with limiter.slot():
                pass
    assert info.value.retry_after_seconds >= 1


@pytest.mark.parametrize("kwargs", [{"max_concurrent": 0, "wait_seconds": 1}, {"max_concurrent": 1, "wait_seconds": 0}])
def test_rejects_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        DecodeLimiter(**kwargs)
