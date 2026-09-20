"""Tests for magniprep.imaging (spec MAGNI-DOM-003).

Not in the plan's original §8 module list — added because Unit C's
registration code and its own tests need to load real image pixels, and
Unit A's discovery module deliberately only handles paths/metadata, never
pixel data. Logged as an implementation-time addition in the progress doc.
"""
from pathlib import Path

import numpy as np
import pytest

from magniprep.imaging import load_grayscale

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_ROOT = REPO_ROOT / "magnification images"

requires_real_fixtures = pytest.mark.skipif(
    not FIXTURE_ROOT.is_dir(), reason="real 'magnification images/' fixture directory not present"
)


class TestLoadGrayscale:
    def test_raises_clear_error_for_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_grayscale(tmp_path / "does_not_exist.tif")

    def test_raises_clear_error_for_unreadable_content(self, tmp_path):
        bad = tmp_path / "not_an_image.tif"
        bad.write_bytes(b"this is not image data")
        with pytest.raises(ValueError):
            load_grayscale(bad)

    def test_raises_instead_of_silently_downcasting_16_bit_input(self, tmp_path):
        # Plan §4/§6: 16-bit input is out of scope unless encountered, and
        # must be flagged/fail loudly, never silently downcast — a silent
        # 16-bit -> 8-bit truncation would silently change registration
        # accuracy. cv2.IMREAD_GRAYSCALE does exactly the forbidden thing
        # (truncates transparently), so this loader must not rely on it
        # alone without validating the source dtype first.
        import cv2

        path = tmp_path / "sixteen_bit.tif"
        img16 = np.arange(20 * 30, dtype=np.uint16).reshape(20, 30) * 500
        cv2.imwrite(str(path), img16)
        with pytest.raises(ValueError, match="bit depth"):
            load_grayscale(path)

    def test_raises_instead_of_silently_flattening_multi_channel_input(self, tmp_path):
        # Plan §4/§6: multi-channel input must fail loudly, not be silently
        # converted/flattened to grayscale.
        import cv2

        path = tmp_path / "color.png"
        img_bgr = np.zeros((20, 30, 3), dtype=np.uint8)
        img_bgr[..., 0] = 100
        cv2.imwrite(str(path), img_bgr)
        with pytest.raises(ValueError, match="channel"):
            load_grayscale(path)


@requires_real_fixtures
class TestLoadGrayscaleRealFixtures:
    @pytest.mark.parametrize(
        "relative_path",
        [
            "Honeybee worker leg - composite/5x.bmp",
            "Honeybee worker leg - composite/20x images/20x-1.tif",
            "Honeybee worker leg - composite/20x images/20x_30.jpg",
            "Honeybee worker leg - composite/20x images/20x_30.bpm.bmp",
        ],
    )
    def test_loads_every_real_format_as_2d_uint8(self, relative_path):
        img = load_grayscale(FIXTURE_ROOT / relative_path)
        assert isinstance(img, np.ndarray)
        assert img.ndim == 2
        assert img.dtype == np.uint8
        assert img.shape == (3840, 5120)
