"""magnigan.fid: Frechet and kernel (KID) distances between feature sets (GAN-FR31)."""
import numpy as np
import pytest

from magnigan.fid import frechet_distance, kernel_distance


def _feats(n, d=16, shift=0.0, seed=0):
    return np.random.default_rng(seed).normal(shift, 1.0, (n, d))


def test_identical_distributions_score_near_zero_and_shifts_score_higher():
    a, b = _feats(400, seed=1), _feats(400, seed=2)
    near = frechet_distance(a, b)
    far = frechet_distance(a, _feats(400, shift=1.0, seed=3))
    assert near < 0.5 < far
    assert kernel_distance(a, b) < kernel_distance(a, _feats(400, shift=1.0, seed=3))


def test_frechet_of_a_set_with_itself_is_zero():
    a = _feats(200)
    assert frechet_distance(a, a) == pytest.approx(0.0, abs=1e-6)


def test_kernel_distance_is_deterministic_and_needs_two_samples():
    a, b = _feats(60, seed=4), _feats(60, seed=5)
    assert kernel_distance(a, b, seed=1) == kernel_distance(a, b, seed=1)
    with pytest.raises(ValueError):
        kernel_distance(a[:1], b)
