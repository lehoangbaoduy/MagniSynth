"""magnigan.review_kit: blind "which is the real high-mag?" kit per rater, answer key kept
apart, scoring with a 95% Wilson interval and Cohen's kappa (GAN-FR33, PRD R11)."""
import csv
import json

import pytest

torch = pytest.importorskip("torch")

from magnigan.bundle import build_bundle
from magnigan.review_kit import build_kit, score_answers, wilson_interval
from tests.gan_fixtures import make_export
from tests.test_gan_evaluate import _x2_model


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("kit")
    make_export(root / "export", [{"sample": s, "low_mag": 10, "high_mag": 20, "seed": i}
                                  for i, s in enumerate(["A", "A", "B", "B"])])
    build_bundle(root / "export", root / "bundle", scale=2)
    model = _x2_model(root / "models")
    return root / "bundle", {"test=A": model, "test=B": model}


def _answers(kit, path, correct=True, rater="r1"):
    key = json.loads((kit / "answer_key" / "key.json").read_text())
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["trial", "real_side", "realism_1_to_5"])
        for t in key["trials"]:
            side = t["real_side"] if correct else ("left" if t["real_side"] == "right" else "right")
            writer.writerow([t["trial"], side, 3])
    return path


def test_kit_has_pages_images_and_a_separate_key(setup, tmp_path):
    bundle, models = setup
    kit = build_kit(bundle, tmp_path / "kit", models, rater="r1", trials_per_transition=6, patch=24)
    html = (kit / "index.html").read_text()
    key = json.loads((kit / "answer_key" / "key.json").read_text())
    assert len(key["trials"]) == 6 and "real_side" not in html
    assert all((kit / t["left"]).is_file() and (kit / t["right"]).is_file() for t in key["trials"])
    assert (kit / "answers_template.csv").is_file()
    assert {t["fold"] for t in key["trials"]} <= {"test=A", "test=B"}
    assert {t["real_side"] for t in key["trials"]} == {"left", "right"} or len(key["trials"]) < 4


def test_each_rater_gets_a_reproducible_own_order(setup, tmp_path):
    bundle, models = setup
    a = build_kit(bundle, tmp_path / "a", models, rater="r1", trials_per_transition=6, patch=24)
    b = build_kit(bundle, tmp_path / "b", models, rater="r1", trials_per_transition=6, patch=24)
    c = build_kit(bundle, tmp_path / "c", models, rater="r2", trials_per_transition=6, patch=24)
    key = lambda k: json.loads((k / "answer_key" / "key.json").read_text())["trials"]
    assert key(a) == key(b)
    assert [t["real_side"] for t in key(a)] != [t["real_side"] for t in key(c)] or \
        [t["item"] for t in key(a)] != [t["item"] for t in key(c)]


def test_scoring_accuracy_interval_and_kappa(setup, tmp_path):
    bundle, models = setup
    k1 = build_kit(bundle, tmp_path / "k1", models, rater="r1", trials_per_transition=6, patch=24)
    k2 = build_kit(bundle, tmp_path / "k2", models, rater="r2", trials_per_transition=6, patch=24)
    perfect = score_answers([(k1, _answers(k1, tmp_path / "a1.csv")), (k2, _answers(k2, tmp_path / "a2.csv"))])
    assert perfect["raters"]["r1"]["accuracy"] == 1.0 and perfect["raters"]["r1"]["ci95"][1] == 1.0
    assert perfect["kappa"] == pytest.approx(1.0) or perfect["kappa"] is None
    wrong = score_answers([(k1, _answers(k1, tmp_path / "w1.csv", correct=False))])
    assert wrong["raters"]["r1"]["accuracy"] == 0.0


def test_wilson_interval_and_bad_answers():
    lo, hi = wilson_interval(20, 40)
    assert lo < 0.5 < hi
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_answers_for_unknown_trials_are_refused(setup, tmp_path):
    bundle, models = setup
    kit = build_kit(bundle, tmp_path / "k", models, rater="r1", trials_per_transition=4, patch=24)
    bad = tmp_path / "bad.csv"
    bad.write_text("trial,real_side,realism_1_to_5\n999,left,3\n")
    with pytest.raises(ValueError):
        score_answers([(kit, bad)])


def test_items_are_unique_even_when_fields_are_reused(setup, tmp_path):
    """Review M4: more trials than pairs reuse pairs, but every trial is its own item."""
    bundle, models = setup
    kit = build_kit(bundle, tmp_path / "k", models, rater="r1", trials_per_transition=12, patch=24)
    trials = json.loads((kit / "answer_key" / "key.json").read_text())["trials"]
    assert len({t["item"] for t in trials}) == len(trials) == 12


def test_a_used_output_folder_is_refused(setup, tmp_path):
    """Review L6: stale images from an earlier kit must never reach a rater."""
    bundle, models = setup
    (tmp_path / "k").mkdir()
    (tmp_path / "k" / "old.png").write_bytes(b"x")
    with pytest.raises(ValueError, match="not empty"):
        build_kit(bundle, tmp_path / "k", models, rater="r1", trials_per_transition=2, patch=24)


def test_known_wilson_and_kappa_values():
    from magnigan.review_kit import cohen_kappa
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert cohen_kappa([True, True, False, False], [True, False, False, False]) == pytest.approx(0.5)
    assert cohen_kappa([], []) is None
