"""magnigan.backend: the Generator interface the app calls (GAN-NFR7, GAN-FR48)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from magnigan.backend import TorchBackend
from magnigan.tiling import TileConfig
from tests.test_gan_evaluate import _x2_model


@pytest.fixture(scope="module")
def backend(tmp_path_factory):
    root = tmp_path_factory.mktemp("models")
    _x2_model(root)
    (root / "broken").mkdir()                      # a folder without a card is skipped, not fatal
    return TorchBackend(root, tile=TileConfig(tile=32, overlap=8))


def test_lists_valid_cards_only(backend):
    models = backend.models()
    assert [m["model_id"] for m in models] == ["x2"]
    assert models[0]["scale"] == 2 and models[0]["weights_sha256"] and "fold" in models[0]


def test_direct_run_reports_monotonic_progress_to_the_total(backend):
    seen = []
    region = (np.arange(40 * 56) % 200).astype(np.uint8).reshape(40, 56)
    outs = backend.run("x2", region, 1, lambda d, t: seen.append((d, t)), lambda: False)
    assert len(outs) == 1 and outs[0].shape == (80, 112) and outs[0].dtype == np.uint8
    assert seen[-1][0] == seen[-1][1] and all(a[0] <= b[0] for a, b in zip(seen, seen[1:]))
    assert len({t for _, t in seen}) == 1                      # the total is known up front


def test_chain_run_applies_the_model_twice(backend):
    seen = []
    outs = backend.run("x2", np.zeros((24, 32), np.uint8), 2, lambda d, t: seen.append((d, t)), lambda: False)
    assert [o.shape for o in outs] == [(48, 64), (96, 128)]
    assert seen[-1][0] == seen[-1][1] and len({t for _, t in seen}) == 1


def test_cancel_and_unknown_model(backend):
    from magnigan.infer import GenerationCancelled
    with pytest.raises(GenerationCancelled):
        backend.run("x2", np.zeros((64, 64), np.uint8), 1, lambda d, t: None, lambda: True)
    with pytest.raises(KeyError):
        backend.run("nope", np.zeros((8, 8), np.uint8), 1, lambda d, t: None, lambda: False)


def test_default_loader_returns_a_backend(tmp_path):
    from magniprep.generate_routes import default_backend_loader
    loaded = default_backend_loader(tmp_path / "no-models")()
    assert loaded is not None and loaded.models() == []
