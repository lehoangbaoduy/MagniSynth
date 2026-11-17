"""magnigan.normalise: per-pair intensity mapping so the model learns
structure, not exposure differences between objectives (GAN-FR5)."""
import numpy as np
import pytest

from magnigan.normalise import IntensityMap, apply_intensity_map, fit_intensity_map
from tests.gan_fixtures import texture


def test_meanstd_maps_source_statistics_onto_the_reference():
    reference = texture((64, 64), 1)
    source = np.clip(reference.astype(np.float32) * 0.6 + 70, 0, 255).astype(np.uint8)
    m = fit_intensity_map(source, reference, method="meanstd")
    mapped = apply_intensity_map(source, m)
    assert mapped.dtype == np.uint8
    assert abs(mapped.mean() - reference.mean()) < 1.0
    assert abs(mapped.std() - reference.std()) < 1.0
    assert m.gain == pytest.approx(1 / 0.6, rel=0.05)


def test_masked_pixels_do_not_influence_the_fit():
    reference = texture((64, 64), 2)
    source = reference.copy()
    source[:, :16] = 255  # invalid border, e.g. pulled from outside the HR
    mask = np.ones_like(source)
    mask[:, :16] = 0
    m = fit_intensity_map(source, reference, mask=mask, reference_mask=mask, method="meanstd")
    assert m.gain == pytest.approx(1.0, abs=0.02)
    assert m.offset == pytest.approx(0.0, abs=2.0)


def test_histogram_lut_is_monotonic_and_matches_the_reference_distribution():
    reference = texture((64, 64), 3)
    source = np.clip(reference.astype(np.float32) ** 1.1 / 255 ** 0.1, 0, 255).astype(np.uint8)
    m = fit_intensity_map(source, reference, method="histogram")
    assert m.lut is not None and len(m.lut) == 256
    assert all(b >= a for a, b in zip(m.lut, m.lut[1:]))
    mapped = apply_intensity_map(source, m)
    assert abs(np.median(mapped) - np.median(reference)) <= 2


def test_none_is_the_identity():
    source = texture((32, 32), 4)
    m = fit_intensity_map(source, texture((32, 32), 5), method="none")
    np.testing.assert_array_equal(apply_intensity_map(source, m), source)


def test_round_trips_through_a_dict():
    m = fit_intensity_map(texture((32, 32), 6), texture((32, 32), 7), method="histogram")
    assert IntensityMap.from_dict(m.to_dict()) == m
    m2 = fit_intensity_map(texture((32, 32), 6), texture((32, 32), 7), method="meanstd")
    assert IntensityMap.from_dict(m2.to_dict()) == m2


def test_unknown_method_is_refused():
    with pytest.raises(ValueError):
        fit_intensity_map(texture((8, 8), 1), texture((8, 8), 2), method="gamma")
