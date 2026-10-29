"""Tests for per-client write budgets in hosted mode (security review UP-3: a guest must not be able
to fill the change log, the trash or the disk; upload_features_PRD §15)."""
import pytest

from magniprep.rate_limit import RateLimitError, WriteBudget


def _budget(changes=3, upload_bytes=100):
    now = [0.0]
    return WriteBudget(max_changes_per_hour=changes, max_upload_bytes_per_hour=upload_bytes, clock=lambda: now[0]), now


def test_changes_are_limited_per_key_within_an_hour():
    budget, now = _budget(changes=2)
    budget.spend("a")
    budget.spend("a")
    with pytest.raises(RateLimitError) as info:
        budget.spend("a")
    assert info.value.retry_after_seconds >= 1
    budget.spend("b")  # another client has its own budget
    now[0] = 3601
    budget.spend("a")  # the window slid


def test_upload_bytes_are_limited_per_key():
    budget, _ = _budget(upload_bytes=100)
    budget.spend("a", upload_bytes=60)
    with pytest.raises(RateLimitError):
        budget.spend("a", upload_bytes=50)


def test_a_none_key_is_never_limited():
    budget, _ = _budget(changes=1)
    for _ in range(5):
        budget.spend(None)


def test_a_refused_spend_costs_nothing():
    budget, _ = _budget(changes=1, upload_bytes=10)
    with pytest.raises(RateLimitError):
        budget.spend("a", upload_bytes=50)
    budget.spend("a", upload_bytes=5)  # the refused attempt did not use up the change
