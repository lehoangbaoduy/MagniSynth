"""Tests for header-only image dimension reading (upload_features_PRD UP-FR2, UP-FR13 step 2)."""
import struct
import zlib

import cv2
import numpy as np
import pytest
from PIL import Image

from magniprep.image_header import ImageTooLargeError, UnreadableImageError, read_dimensions


def _write(path, shape=(48, 64)):
    assert cv2.imwrite(str(path), np.full(shape, 90, dtype=np.uint8))
    return path


def _png_claiming(path, width, height):
    """A tiny PNG whose header claims width x height (no pixel data needed to open it)."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b""))
    return path


@pytest.mark.parametrize("ext", [".bmp", ".tif", ".png", ".jpg"])
def test_reads_width_and_height(tmp_path, ext):
    assert read_dimensions(_write(tmp_path / f"a{ext}")) == (64, 48)


def test_never_decodes_pixel_data(tmp_path, monkeypatch):
    path = _write(tmp_path / "a.png")
    monkeypatch.setattr(Image.Image, "load", lambda self: (_ for _ in ()).throw(AssertionError("decoded")))
    assert read_dimensions(path) == (64, 48)


def test_refuses_more_pixels_than_allowed(tmp_path):
    with pytest.raises(ImageTooLargeError):
        read_dimensions(_write(tmp_path / "a.png"), max_pixels=64 * 48 - 1)


def test_a_decompression_bomb_header_is_refused_before_decoding(tmp_path):
    # 100000 x 100000 claims 10 gigapixels in a ~60-byte file.
    with pytest.raises(ImageTooLargeError):
        read_dimensions(_png_claiming(tmp_path / "bomb.png", 100_000, 100_000), max_pixels=50_000_000)


@pytest.mark.parametrize("content", [b"", b"not an image at all", b"\x89PNG\r\n\x1a\n" + b"\x00" * 10])
def test_unreadable_content(tmp_path, content):
    path = tmp_path / "bad.png"
    path.write_bytes(content)
    with pytest.raises(UnreadableImageError):
        read_dimensions(path)


def test_missing_file_is_unreadable(tmp_path):
    with pytest.raises(UnreadableImageError):
        read_dimensions(tmp_path / "absent.png")


def test_errors_are_value_errors():
    assert issubclass(ImageTooLargeError, ValueError) and issubclass(UnreadableImageError, ValueError)


def test_only_the_four_supported_formats_are_parsed(tmp_path):
    # Defence in depth (security review UP-2): don't expose every Pillow parser to hostile files.
    path = tmp_path / "a.gif"
    Image.new("L", (10, 10)).save(path)
    with pytest.raises(UnreadableImageError):
        read_dimensions(path)
