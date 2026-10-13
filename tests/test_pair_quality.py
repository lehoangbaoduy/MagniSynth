"""Tests for magniprep.pair_quality: a cheap sanity score for a crop pair.

The score is the correlation between the high-mag image reduced to the
crop's size and the crop itself. It cannot prove alignment, but a pair
whose score is near zero shows no visible relationship between the two
images, which is exactly what a wrongly accepted crop looks like.
"""
import cv2
import numpy as np

from magniprep.pair_quality import (
    LOW_CORRELATION_BELOW,
    WEAK_CORRELATION_BELOW,
    classify_correlation,
    pair_correlation,
)


def _texture(shape, seed):
    rng = np.random.default_rng(seed)
    noise = rng.random(shape).astype(np.float32)
    smooth = cv2.GaussianBlur(noise, (0, 0), 3)
    return (128 + 40 * (smooth - smooth.mean()) / smooth.std()).clip(0, 255).astype(np.uint8)


class TestPairCorrelation:
    def test_a_crop_that_is_a_reduced_copy_of_its_high_mag_partner_scores_near_one(self):
        high = _texture((96, 128), seed=1)
        low = cv2.resize(high, (64, 48), interpolation=cv2.INTER_AREA)
        assert pair_correlation(low, high, blur_sigma_low_px=0.0) > 0.95

    def test_an_unrelated_crop_scores_near_zero(self):
        high = _texture((96, 128), seed=1)
        low = _texture((48, 64), seed=2)
        assert abs(pair_correlation(low, high, blur_sigma_low_px=0.0)) < 0.3

    def test_a_featureless_crop_scores_zero_rather_than_nan(self):
        high = _texture((96, 128), seed=1)
        low = np.full((48, 64), 120, dtype=np.uint8)
        assert pair_correlation(low, high, blur_sigma_low_px=0.0) == 0.0


class TestClassifyCorrelation:
    def test_buckets_by_the_documented_thresholds(self):
        assert classify_correlation(LOW_CORRELATION_BELOW - 0.01) == "low_correlation"
        assert classify_correlation(LOW_CORRELATION_BELOW) == "weak_correlation"
        assert classify_correlation(WEAK_CORRELATION_BELOW - 0.01) == "weak_correlation"
        assert classify_correlation(WEAK_CORRELATION_BELOW) == "ok"

    def test_unmeasured_pairs_are_labelled_unchecked(self):
        assert classify_correlation(None) == "unchecked"
