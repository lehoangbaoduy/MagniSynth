"""Tests for magniprep.cropper (spec MAGNI-DOM-005).

Per the explicit project instruction: cropping logic gets integration tests
written and run BEFORE the cropping implementation exists, and re-run after
every significant change — this file (and its RED confirmation) precedes
cropper.py entirely.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from magniprep.cropper import crop_filename, crop_image, write_crop
from magniprep.geometry import CropBox


def _make_image(shape=(100, 120), seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, size=shape, dtype=np.uint8)


class TestCropImage:
    def test_slices_the_exact_requested_region(self):
        img = _make_image()
        box = CropBox(x_min=10, y_min=5, x_max=39, y_max=24)  # 30x20
        crop = crop_image(img, box)
        assert crop.shape == (20, 30)
        assert np.array_equal(crop, img[5:25, 10:40])

    def test_does_not_resample_or_alter_pixel_values(self):
        img = _make_image()
        box = CropBox(x_min=0, y_min=0, x_max=9, y_max=9)
        crop = crop_image(img, box)
        assert crop.dtype == img.dtype
        assert np.array_equal(crop, img[0:10, 0:10])

    def test_does_not_mutate_the_source_image(self):
        img = _make_image()
        original = img.copy()
        box = CropBox(x_min=0, y_min=0, x_max=9, y_max=9)
        crop = crop_image(img, box)
        crop[:] = 0  # mutate the returned crop
        assert np.array_equal(img, original), "mutating the returned crop must not affect the source image"

    def test_raises_for_box_extending_past_the_right_or_bottom_edge(self):
        img = _make_image(shape=(100, 120))
        box = CropBox(x_min=100, y_min=0, x_max=129, y_max=9)  # x_max=129 > width-1=119
        with pytest.raises(ValueError):
            crop_image(img, box)

    def test_raises_for_box_with_negative_origin(self):
        img = _make_image()
        box = CropBox(x_min=-1, y_min=0, x_max=9, y_max=9)
        with pytest.raises(ValueError):
            crop_image(img, box)


class TestCropFilename:
    def test_matches_plan_naming_convention(self):
        # plan §4: <high_stem>__crop_from_<low_stem>.<low_ext>
        name = crop_filename(high_stem="20x-7", low_stem="10x_3", low_ext=".tif")
        assert name == "20x-7__crop_from_10x_3.tif"

    def test_normalizes_extension_without_leading_dot(self):
        name = crop_filename(high_stem="a", low_stem="b", low_ext="bmp")
        assert name == "a__crop_from_b.bmp"


class TestWriteCrop:
    def test_writes_a_file_with_exact_pixel_content(self, tmp_path):
        img = _make_image()
        box = CropBox(x_min=10, y_min=5, x_max=39, y_max=24)
        output_path = tmp_path / "nested" / "crops" / "out.tif"
        write_crop(img, box, output_path)

        assert output_path.is_file()
        reloaded = cv2.imread(str(output_path), cv2.IMREAD_UNCHANGED)
        assert reloaded.dtype == np.uint8
        assert np.array_equal(reloaded, img[5:25, 10:40])

    def test_creates_parent_directories_that_do_not_exist_yet(self, tmp_path):
        img = _make_image()
        box = CropBox(x_min=0, y_min=0, x_max=9, y_max=9)
        output_path = tmp_path / "a" / "b" / "c" / "out.bmp"
        write_crop(img, box, output_path)
        assert output_path.is_file()

    def test_raises_for_out_of_bounds_box_without_writing_a_partial_file(self, tmp_path):
        img = _make_image(shape=(100, 120))
        box = CropBox(x_min=100, y_min=0, x_max=129, y_max=9)
        output_path = tmp_path / "out.tif"
        with pytest.raises(ValueError):
            write_crop(img, box, output_path)
        assert not output_path.exists()

    def test_raises_when_cv2_imwrite_fails_instead_of_reporting_false_success(self, tmp_path, monkeypatch):
        # code-reviewer M5: cv2.imwrite returns False (rather than raising)
        # on several failure modes (disk full, permission denied, unwritable
        # target) -- silently treating that as success lets resolve_high_image
        # record status="matched" with an output_crop_path pointing at a
        # file that doesn't actually exist, breaking "the manifest is the
        # audit trail" (plan §7) for exactly the failure this project cares
        # most about (a manifest that doesn't reflect reality).
        import magniprep.cropper as cropper_module

        monkeypatch.setattr(cropper_module.cv2, "imwrite", lambda *a, **k: False)

        img = _make_image()
        box = CropBox(x_min=0, y_min=0, x_max=9, y_max=9)
        output_path = tmp_path / "out.tif"
        with pytest.raises(OSError):
            write_crop(img, box, output_path)
