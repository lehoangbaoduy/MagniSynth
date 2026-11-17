"""magnigan.splits: leave-one-specimen-out folds, validation by spatial
region, and the leakage assertion (GAN-FR6, GAN-NFR2, edge cases E3, E13)."""
import pytest

from magnigan.splits import LeakageError, assert_no_leakage, final_fold, loso_available, make_folds


def _pairs(spec):
    """spec: {specimen: n_pairs} -> list of pair dicts with x positions 0..n-1."""
    out = []
    for specimen, n in spec.items():
        for i in range(n):
            out.append({"id": f"{specimen[:3]}{i}", "specimen": specimen, "position": [float(i * 100), 0.0]})
    return out


def test_two_specimens_give_two_disjoint_folds():
    pairs = _pairs({"Honeybee": 6, "Hydrilla": 4})
    folds = make_folds(pairs, val_fraction=0.2)
    assert [f.test_specimen for f in folds] == ["Honeybee", "Hydrilla"]
    by_id = {p["id"]: p["specimen"] for p in pairs}
    for fold in folds:
        assert {by_id[i] for i in fold.test} == {fold.test_specimen}
        assert fold.test_specimen not in {by_id[i] for i in fold.train + fold.val}
        assert set(fold.train).isdisjoint(fold.val)
        assert sorted(fold.train + fold.val + fold.test) == sorted(by_id)


def test_a_new_specimen_adds_a_fold():
    folds = make_folds(_pairs({"A": 3, "B": 3, "C": 3}), val_fraction=0.2)
    assert [f.test_specimen for f in folds] == ["A", "B", "C"]


def test_one_specimen_means_no_folds_and_no_random_fallback():
    pairs = _pairs({"Honeybee": 8})
    assert make_folds(pairs, val_fraction=0.2) == []
    assert loso_available(pairs) is False
    assert loso_available(_pairs({"A": 1, "B": 1})) is True


def test_validation_is_whole_pairs_from_one_spatial_edge_of_each_training_specimen():
    pairs = _pairs({"A": 10, "B": 5, "C": 1})
    fold = next(f for f in make_folds(pairs, val_fraction=0.2) if f.test_specimen == "C")
    # A: 2 of 10 (largest x), B: 1 of 5 (largest x); never a patch, always whole pair ids
    assert sorted(fold.val) == ["A8", "A9", "B4"]
    fold_a = next(f for f in make_folds(pairs, val_fraction=0.2) if f.test_specimen == "A")
    assert "C0" in fold_a.train  # a single-pair specimen gives no validation pair


def test_final_fold_trains_on_every_specimen():
    pairs = _pairs({"A": 5, "B": 5})
    fold = final_fold(pairs, val_fraction=0.2)
    assert fold.test_specimen is None and fold.test == []
    assert sorted(fold.train + fold.val) == sorted(p["id"] for p in pairs)


def test_folds_do_not_depend_on_input_order():
    pairs = _pairs({"A": 5, "B": 4})
    assert make_folds(list(reversed(pairs)), 0.2) == make_folds(pairs, 0.2)


def test_leakage_assertion_covers_training_normalisation_and_calibration():
    pairs = _pairs({"A": 3, "B": 3})
    fold = make_folds(pairs, 0.2)[0]
    specimen_of = {p["id"]: p["specimen"] for p in pairs}
    assert_no_leakage(fold, specimen_of, {"train": fold.train, "calibration": fold.train})
    for purpose in ("train", "normalisation", "calibration"):
        with pytest.raises(LeakageError, match=purpose):
            assert_no_leakage(fold, specimen_of, {purpose: fold.train + [fold.test[0]]})
    with pytest.raises(LeakageError, match="unknown"):
        assert_no_leakage(fold, specimen_of, {"train": ["nope"]})


# ---- review M2: crop_box positions live in each parent image's own pixels, so validation
# is chosen per transition, and no training pair may share an image with a validation pair
# (other than the specimen's lowest-magnification frame, which every pair touches).

def _pair(pid, specimen, transition, low, high, x):
    return {"id": pid, "specimen": specimen, "transition": transition, "position": [x, 0.0],
            "source": {"low_image": low, "high_image": high}}


def _mixed():
    a = [  # specimen A: one 5x frame, three 10x tiles, 20x captures inside tiles 1 and 2
        _pair("a510_1", "A", [5, 10], "A/5x", "A/10x_1", 100.0),
        _pair("a510_2", "A", [5, 10], "A/5x", "A/10x_2", 900.0),
        _pair("a510_3", "A", [5, 10], "A/5x", "A/10x_3", 500.0),
        _pair("a1020_1", "A", [10, 20], "A/10x_1", "A/20x_1", 50.0),
        _pair("a1020_2", "A", [10, 20], "A/10x_2", "A/20x_2", 60.0),
        _pair("a1020_3", "A", [10, 20], "A/10x_1", "A/20x_3", 2000.0),
    ]
    b = [_pair("b1", "B", [10, 20], "B/10x_1", "B/20x_1", 10.0)]
    return a + b


def test_validation_is_chosen_within_each_transition():
    fold = next(f for f in make_folds(_mixed(), 0.34) if f.test_specimen == "B")
    # 5x->10x: largest x of 3 -> a510_2; 10x->20x: largest x of 3 -> a1020_3 (frames not compared across transitions)
    assert sorted(fold.val) == ["a1020_3", "a510_2"]


def test_training_pairs_sharing_an_image_with_validation_are_dropped_and_listed():
    fold = next(f for f in make_folds(_mixed(), 0.34) if f.test_specimen == "B")
    # a510_2's HR (10x_2) is a1020_2's LR; a1020_3's LR (10x_1) is a510_1's HR and a1020_1's LR
    assert sorted(fold.dropped) == ["a1020_1", "a1020_2", "a510_1"]
    assert sorted(fold.train) == ["a510_3"]           # shares only the 5x frame, which is allowed
    assert set(fold.train).isdisjoint(fold.val) and set(fold.dropped).isdisjoint(fold.train + fold.val)


def test_every_pair_is_in_exactly_one_list_of_a_fold():
    pairs = _mixed()
    for fold in make_folds(pairs, 0.34) + [final_fold(pairs, 0.34)]:
        lists = fold.train + fold.val + fold.test + fold.dropped
        assert sorted(lists) == sorted(p["id"] for p in pairs) or fold.name == "final"
        assert len(lists) == len(set(lists))
