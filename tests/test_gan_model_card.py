"""magnigan.model_card: every exported model carries a card; the app lists and loads
only models whose card is valid and whose weights match its SHA-256 (GAN-FR29, E10)."""
import json

import pytest

torch = pytest.importorskip("torch")

from magnigan import model_card as mc  # noqa: E402
from magnigan.model_card import ModelCard, ModelCardError, discover_models, load_generator, write_model_card  # noqa: E402
from magnigan.models import RRDBNet  # noqa: E402

ARCH = {"name": "rrdbnet", "scale": 2, "num_feat": 8, "num_block": 1, "num_grow_ch": 4}


def _card(model_id="m1", **kw):
    base = dict(model_id=model_id, arch=ARCH, scale=2, transitions=[[5, 10], [10, 20]], layers=["L0", "FT"],
                fold="test=Hydrilla", metrics={"lpips": 0.2}, git_commit="abc1234", fast=False)
    return ModelCard(**{**base, **kw})


def _install(root, model_id="m1", **kw):
    folder = root / model_id
    folder.mkdir(parents=True)
    weights = folder / "generator_ema.pt"
    torch.save(RRDBNet(scale=2, num_feat=8, num_block=1, num_grow_ch=4).state_dict(), weights)
    write_model_card(folder, _card(model_id, **kw), weights)
    return folder


def test_a_written_card_records_the_weights_hash_and_marks_output_synthetic(tmp_path):
    folder = _install(tmp_path)
    data = json.loads((folder / "model_card.json").read_text())
    assert data["synthetic"] is True
    assert "synthetic" in data["intended_use"]
    assert len(data["weights_sha256"]) == 64 and data["weights_file"] == "generator_ema.pt"


def test_discovery_lists_valid_models(tmp_path):
    _install(tmp_path, "a")
    _install(tmp_path, "b")
    cards, skipped = discover_models(tmp_path)
    assert [c.model_id for c in cards] == ["a", "b"] and skipped == []


def _break(folder, how):
    card = folder / "model_card.json"
    if how == "no_card":
        card.unlink()
    elif how == "bad_json":
        card.write_text("{")
    elif how == "no_weights":
        (folder / "generator_ema.pt").unlink()
    elif how == "hash_mismatch":
        (folder / "generator_ema.pt").write_bytes(b"tampered")
    elif how == "not_synthetic":
        data = json.loads(card.read_text())
        card.write_text(json.dumps({**data, "synthetic": False}))
    elif how == "unknown_arch":
        data = json.loads(card.read_text())
        card.write_text(json.dumps({**data, "arch": {"name": "unet", "scale": 2}}))
    elif how == "arch_not_a_dict":
        data = json.loads(card.read_text())
        card.write_text(json.dumps({**data, "arch": "x"}))
    elif how == "arch_null":
        data = json.loads(card.read_text())
        card.write_text(json.dumps({**data, "arch": None}))
    elif how == "card_unreadable":
        card.unlink()
        card.mkdir()          # reading a directory raises OSError
    elif how == "weights_outside":
        data = json.loads(card.read_text())
        card.write_text(json.dumps({**data, "weights_file": "../other.pt"}))


@pytest.mark.parametrize("how", ["no_card", "bad_json", "no_weights", "hash_mismatch", "not_synthetic",
                                 "unknown_arch", "weights_outside", "arch_not_a_dict", "arch_null",
                                 "card_unreadable"])
def test_a_broken_model_is_skipped_with_a_reason_on_stderr(tmp_path, capsys, how):
    _install(tmp_path, "good")
    _break(_install(tmp_path, "bad"), how)
    cards, skipped = discover_models(tmp_path)
    assert [c.model_id for c in cards] == ["good"]
    assert [s["model"] for s in skipped] == ["bad"] and skipped[0]["reason"]
    assert "bad" in capsys.readouterr().err


def test_loading_checks_the_hash_before_unpickling(tmp_path, monkeypatch):
    folder = _install(tmp_path)
    (folder / "generator_ema.pt").write_bytes(b"tampered")
    monkeypatch.setattr(mc.torch, "load", lambda *a, **k: pytest.fail("torch.load called before hash check"))
    with pytest.raises(ModelCardError, match="sha256"):
        load_generator(folder)


def test_load_generator_returns_an_eval_mode_network(tmp_path):
    net, card = load_generator(_install(tmp_path))
    assert not net.training and card.scale == 2
    with torch.no_grad():
        assert net(torch.rand(1, 1, 8, 8)).shape == (1, 1, 16, 16)


def test_card_scale_must_match_the_arch(tmp_path):
    with pytest.raises(ValueError):
        _card(scale=4)


def test_the_bytes_that_were_hashed_are_the_bytes_that_are_loaded(tmp_path, monkeypatch):
    # review M4: swapping the file between the hash check and the load must not matter
    folder = _install(tmp_path)
    good = (folder / "generator_ema.pt").read_bytes()
    real_load = mc.load_state_dict_bytes

    def swap_then_load(data):
        (folder / "generator_ema.pt").write_bytes(b"swapped after hashing")
        return real_load(data)

    monkeypatch.setattr(mc, "load_state_dict_bytes", swap_then_load)
    net, _ = load_generator(folder)
    assert net(torch.rand(1, 1, 8, 8)).shape == (1, 1, 16, 16)
    assert good != (folder / "generator_ema.pt").read_bytes()


def test_cards_are_world_readable(tmp_path):
    folder = _install(tmp_path)
    assert (folder / "model_card.json").stat().st_mode & 0o044 == 0o044
