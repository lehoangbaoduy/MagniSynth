"""Tests for the streaming upload pipeline (upload_features_PRD UP-FR13, UP-FR17, UP-NFR3, UP-NFR3a;
spec MAGNI-DOM-011 UploadLifecycle: requested -> receiving -> validating -> placed, or refused)."""
import hashlib
import io
import os
import socket

import cv2
import numpy as np
import pytest

from magniprep.decode_limiter import DecodeBusyError, DecodeLimiter
from magniprep.upload_config import UploadConfig
from magniprep.uploads import (
    SpaceGuard, UploadError, check_length, place, receive, sweep_incoming, validate_image,
)


def _png_bytes(shape=(48, 64), dtype=np.uint8, channels=None):
    arr = np.full(shape if channels is None else (*shape, channels), 100, dtype=dtype)
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    return buf.tobytes()


@pytest.fixture
def limiter():
    return DecodeLimiter(1, 0.05)


class TestCheckLength:
    @pytest.mark.parametrize("raw,expected", [("1", 1), ("1048576", 1048576)])
    def test_accepts_sane_lengths(self, raw, expected):
        assert check_length(raw, UploadConfig()) == expected

    @pytest.mark.parametrize("raw", [None, "", "abc", "-5", "0", "1.5", " 12x"])
    def test_refuses_missing_or_malformed_lengths(self, raw):
        with pytest.raises(UploadError) as info:
            check_length(raw, UploadConfig())
        assert info.value.status == 400

    def test_refuses_too_large_before_reading(self):
        with pytest.raises(UploadError) as info:
            check_length(str(64 * 1024 * 1024 + 1), UploadConfig())
        assert info.value.status == 413


class TestSpaceGuard:
    def _guard(self, free, reserve=100):
        usage = type("U", (), {"free": free})()
        return SpaceGuard(reserve_bytes=reserve, disk_usage=lambda _: usage)

    def test_refuses_when_the_reserve_would_be_breached(self, tmp_path):
        with pytest.raises(UploadError) as info:
            with self._guard(free=150).reserve(tmp_path, 60):
                pass
        assert info.value.status == 507

    def test_counts_uploads_still_in_flight(self, tmp_path):
        guard = self._guard(free=300)
        with guard.reserve(tmp_path, 100):
            with pytest.raises(UploadError):
                with guard.reserve(tmp_path, 150):  # 300 - 100 in flight - 150 < 100 reserve
                    pass
        with guard.reserve(tmp_path, 150):  # released: fits again
            pass


class TestReceive:
    def test_streams_to_a_temp_file_with_its_digest(self, tmp_path):
        data = os.urandom(3 * 1024 * 1024 + 7)
        incoming = receive(io.BytesIO(data), len(data), tmp_path / "incoming")
        assert incoming.size_bytes == len(data)
        assert incoming.sha256 == hashlib.sha256(data).hexdigest()
        assert incoming.path.read_bytes() == data
        assert incoming.path.parent == tmp_path / "incoming"

    def test_a_short_body_is_refused_and_leaves_nothing(self, tmp_path):
        with pytest.raises(UploadError) as info:
            receive(io.BytesIO(b"abc"), 10, tmp_path / "incoming")
        assert info.value.status == 400
        assert not any((tmp_path / "incoming").iterdir())

    def test_a_stalled_client_times_out_and_leaves_nothing(self, tmp_path):
        class Stalls(io.RawIOBase):
            def read(self, n=-1):
                raise socket.timeout("timed out")
        with pytest.raises(UploadError) as info:
            receive(Stalls(), 10, tmp_path / "incoming")
        assert info.value.status == 408
        assert not any((tmp_path / "incoming").iterdir())


class TestValidateImage:
    def _write(self, tmp_path, data):
        path = tmp_path / "up.png"
        path.write_bytes(data)
        return path

    def test_accepts_8_bit_grayscale_and_reports_size(self, tmp_path, limiter):
        assert validate_image(self._write(tmp_path, _png_bytes()), UploadConfig(), limiter) == (64, 48)

    @pytest.mark.parametrize("data", [
        _png_bytes(dtype=np.uint16), _png_bytes(channels=3), b"not an image", b"\x89PNG\r\n\x1a\n" + b"\0" * 30,
    ])
    def test_refuses_anything_else_with_415(self, tmp_path, limiter, data):
        with pytest.raises(UploadError) as info:
            validate_image(self._write(tmp_path, data), UploadConfig(), limiter)
        assert info.value.status == 415

    def test_refuses_too_many_pixels_with_413(self, tmp_path, limiter):
        with pytest.raises(UploadError) as info:
            validate_image(self._write(tmp_path, _png_bytes()), UploadConfig(max_upload_pixels=100), limiter)
        assert info.value.status == 413

    def test_waits_for_a_decode_slot(self, tmp_path, limiter):
        path = self._write(tmp_path, _png_bytes())
        with limiter.slot():
            with pytest.raises(DecodeBusyError):
                validate_image(path, UploadConfig(), limiter)


class TestPlace:
    def test_moves_into_place_without_overwriting(self, tmp_path):
        temp = tmp_path / "incoming" / "x.part"
        temp.parent.mkdir()
        temp.write_bytes(b"new")
        dest = tmp_path / "obj" / "a.bmp"
        dest.parent.mkdir()
        place(temp, dest)
        assert dest.read_bytes() == b"new" and not temp.exists()

    def test_an_existing_destination_is_never_overwritten(self, tmp_path):
        temp = tmp_path / "x.part"
        temp.write_bytes(b"new")
        dest = tmp_path / "a.bmp"
        dest.write_bytes(b"old")
        with pytest.raises(UploadError) as info:
            place(temp, dest)
        assert info.value.status == 409
        assert dest.read_bytes() == b"old" and not temp.exists()


class TestSweepIncoming:
    def test_removes_only_old_temp_files(self, tmp_path):
        incoming = tmp_path / "incoming"
        incoming.mkdir()
        old, young = incoming / "old.part", incoming / "young.part"
        old.write_bytes(b"x")
        young.write_bytes(b"y")
        os.utime(old, (1000, 1000))
        os.utime(young, (5000, 5000))
        assert sweep_incoming(incoming, max_age_seconds=3600, now=5000) == 1
        assert not old.exists() and young.exists()

    def test_missing_folder_is_fine(self, tmp_path):
        assert sweep_incoming(tmp_path / "none", 3600, 0) == 0


class TestReviewFindingsUP3:
    def test_a_trickling_client_hits_the_overall_deadline(self, tmp_path):
        clock = iter(range(0, 10_000, 30))  # every chunk read "takes" 30 s

        class Trickle(io.RawIOBase):
            def read(self, n=-1):
                return b"x"

        with pytest.raises(UploadError) as info:
            receive(Trickle(), 1000, tmp_path / "incoming", min_rate_bytes_per_second=100,
                    clock=lambda: float(next(clock)))
        assert info.value.status == 408
        assert not any((tmp_path / "incoming").iterdir())

    def test_a_fast_upload_is_unaffected_by_the_deadline(self, tmp_path):
        data = os.urandom(5000)
        result = receive(io.BytesIO(data), len(data), tmp_path / "incoming", min_rate_bytes_per_second=1)
        assert result.size_bytes == 5000

    def test_too_many_uploads_at_once_is_503(self, tmp_path):
        usage = type("U", (), {"free": 10**12})()
        guard = SpaceGuard(reserve_bytes=0, disk_usage=lambda _: usage, max_in_flight=1)
        with guard.reserve(tmp_path, 10):
            with pytest.raises(UploadError) as info:
                with guard.reserve(tmp_path, 10):
                    pass
        assert info.value.status == 503
