"""Tests for the thumbnail cache (upload_features_PRD UP-FR4, §9.2)."""
import os

import cv2
import numpy as np
import pytest

import magniprep.thumbnails as thumbnails
from magniprep.decode_limiter import DecodeBusyError, DecodeLimiter
from magniprep.thumbnails import get_thumbnail, resize_long_side, thumbnail_cache_path


def _write(path, shape=(480, 640), value=100):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full(shape, value, dtype=np.uint8))
    return path


def _decode(jpeg: bytes):
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)


@pytest.fixture
def limiter():
    return DecodeLimiter(max_concurrent=1, wait_seconds=0.05)


class TestResizeLongSide:
    def test_shrinks_the_long_side(self):
        assert resize_long_side(np.zeros((480, 640), np.uint8), 320).shape == (240, 320)
        assert resize_long_side(np.zeros((640, 480), np.uint8), 320).shape == (320, 240)

    def test_never_upscales(self):
        small = np.zeros((50, 100), np.uint8)
        assert resize_long_side(small, 320).shape == (50, 100)


class TestGetThumbnail:
    def test_returns_a_jpeg_of_the_right_size(self, tmp_path, limiter):
        src = _write(tmp_path / "in" / "a.bmp")
        jpeg = get_thumbnail(tmp_path / "cache", src, 320, 85, limiter)
        assert jpeg[:2] == b"\xff\xd8"
        assert _decode(jpeg).shape == (240, 320)

    def test_second_call_is_a_cache_hit_without_decoding(self, tmp_path, limiter, monkeypatch):
        src = _write(tmp_path / "in" / "a.bmp")
        first = get_thumbnail(tmp_path / "cache", src, 320, 85, limiter)
        monkeypatch.setattr(thumbnails.cv2, "imread", lambda *a, **k: (_ for _ in ()).throw(AssertionError("decoded")))
        with limiter.slot():  # a cache hit must not need a decode slot either
            assert get_thumbnail(tmp_path / "cache", src, 320, 85, limiter) == first

    def test_cache_lives_under_thumbs_and_leaves_no_temp_files(self, tmp_path, limiter):
        src = _write(tmp_path / "in" / "a.bmp")
        get_thumbnail(tmp_path / "cache", src, 320, 85, limiter)
        files = list((tmp_path / "cache" / "thumbs").iterdir())
        assert [f.suffix for f in files] == [".jpg"]
        assert thumbnail_cache_path(tmp_path / "cache", src, 320) == files[0]

    def test_a_changed_file_gets_a_new_thumbnail(self, tmp_path, limiter):
        src = _write(tmp_path / "in" / "a.bmp", value=10)
        before = thumbnail_cache_path(tmp_path / "cache", src, 320)
        get_thumbnail(tmp_path / "cache", src, 320, 85, limiter)
        _write(src, shape=(300, 400), value=200)
        os.utime(src, ns=(1, 1))
        after = thumbnail_cache_path(tmp_path / "cache", src, 320)
        assert after != before
        assert _decode(get_thumbnail(tmp_path / "cache", src, 320, 85, limiter)).shape == (240, 320)
        assert int(_decode(get_thumbnail(tmp_path / "cache", src, 320, 85, limiter)).mean()) > 150

    def test_unreadable_source_raises_and_caches_nothing(self, tmp_path, limiter):
        src = tmp_path / "in" / "bad.bmp"
        src.parent.mkdir(parents=True)
        src.write_bytes(b"garbage")
        with pytest.raises(ValueError):
            get_thumbnail(tmp_path / "cache", src, 320, 85, limiter)
        assert not (tmp_path / "cache" / "thumbs").exists() or not any((tmp_path / "cache" / "thumbs").iterdir())

    def test_a_cache_miss_needs_a_decode_slot(self, tmp_path, limiter):
        src = _write(tmp_path / "in" / "a.bmp")
        with limiter.slot():
            with pytest.raises(DecodeBusyError):
                get_thumbnail(tmp_path / "cache", src, 320, 85, limiter)


class TestReviewFindings:
    def test_a_failed_cache_write_still_returns_the_thumbnail(self, tmp_path, limiter, monkeypatch):
        src = _write(tmp_path / "in" / "a.bmp")
        monkeypatch.setattr(thumbnails, "_write_atomic", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
        assert get_thumbnail(tmp_path / "cache", src, 320, 85, limiter)[:2] == b"\xff\xd8"

    def test_refuses_to_decode_more_pixels_than_allowed(self, tmp_path, limiter):
        from magniprep.image_header import ImageTooLargeError
        src = _write(tmp_path / "in" / "a.bmp")
        with pytest.raises(ImageTooLargeError):
            get_thumbnail(tmp_path / "cache", src, 320, 85, limiter, max_pixels=100)

    def test_prune_removes_only_old_thumbnails(self, tmp_path, limiter):
        import time
        from magniprep.thumbnails import prune_thumbnails
        old = _write(tmp_path / "in" / "old.bmp")
        young = _write(tmp_path / "in" / "young.bmp", value=50)
        get_thumbnail(tmp_path / "cache", old, 320, 85, limiter)
        get_thumbnail(tmp_path / "cache", young, 320, 85, limiter)
        old_thumb = thumbnail_cache_path(tmp_path / "cache", old, 320)
        stale = time.time() - 40 * 86400
        os.utime(old_thumb, (stale, stale))
        removed = prune_thumbnails(tmp_path / "cache", max_age_days=30, now=time.time())
        assert removed == 1
        assert not old_thumb.exists()
        assert thumbnail_cache_path(tmp_path / "cache", young, 320).exists()

    def test_prune_without_a_cache_is_a_no_op(self, tmp_path):
        from magniprep.thumbnails import prune_thumbnails
        assert prune_thumbnails(tmp_path / "nothing", max_age_days=30, now=0) == 0
