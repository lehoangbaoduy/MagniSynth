"""magnigan.l0: install a public Real-ESRGAN checkpoint as a single-channel model with a
valid model card (layer L0; GAN-FR22, GAN-FR29), without touching the network in tests."""
import io
import json

import pytest

torch = pytest.importorskip("torch")

from magnigan.l0 import install_public_model, main  # noqa: E402
from magnigan.model_card import discover_models, load_generator  # noqa: E402
from magnigan.models import RRDBNet  # noqa: E402

TINY = {"name": "rrdbnet", "scale": 2, "num_feat": 8, "num_block": 1, "num_grow_ch": 4}


def _rgb_checkpoint(scale=2) -> bytes:
    torch.manual_seed(0)
    state = RRDBNet(num_in_ch=3, num_out_ch=3, scale=scale, num_feat=8, num_block=1, num_grow_ch=4).state_dict()
    buffer = io.BytesIO()
    torch.save({"params_ema": state}, buffer)
    return buffer.getvalue()


def test_installs_a_gray_model_with_a_card_marked_L0(tmp_path):
    folder = install_public_model("realesrgan_x2plus", tmp_path / "models", tmp_path / "cache",
                                  opener=lambda url: _rgb_checkpoint(), arch_override=TINY, git_commit="abc1234")
    card = json.loads((folder / "model_card.json").read_text())
    assert card["layers"] == ["L0"] and card["scale"] == 2 and card["transitions"] == [[5, 10], [10, 20]]
    assert card["provenance"]["source"] == "realesrgan_x2plus" and len(card["provenance"]["source_sha256"]) == 64
    cards, skipped = discover_models(tmp_path / "models")
    assert [c.model_id for c in cards] == [folder.name] and skipped == []
    net, _ = load_generator(folder)
    assert net(torch.rand(1, 1, 8, 8)).shape == (1, 1, 16, 16)


def test_refuses_to_overwrite_an_installed_model(tmp_path):
    kwargs = dict(opener=lambda url: _rgb_checkpoint(), arch_override=TINY, git_commit="abc1234")
    install_public_model("realesrgan_x2plus", tmp_path / "m", tmp_path / "c", **kwargs)
    with pytest.raises(FileExistsError):
        install_public_model("realesrgan_x2plus", tmp_path / "m", tmp_path / "c", **kwargs)


def test_a_discriminator_checkpoint_is_not_a_generator_model(tmp_path):
    with pytest.raises(ValueError, match="generator"):
        install_public_model("realesrgan_x4plus_netD", tmp_path / "m", tmp_path / "c", opener=lambda u: b"")


def test_cli_lists_known_weights(capsys):
    assert main(["--list"]) == 0
    assert "realesrgan_x2plus" in capsys.readouterr().out


def test_a_failed_install_leaves_no_half_installed_folder(tmp_path, monkeypatch):
    from magnigan import l0
    monkeypatch.setattr(l0, "write_model_card", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        install_public_model("realesrgan_x2plus", tmp_path / "m", tmp_path / "c",
                             opener=lambda url: _rgb_checkpoint(), arch_override=TINY, git_commit="x")
    assert not (tmp_path / "m" / "l0-realesrgan_x2plus").exists()
    assert list((tmp_path / "m").iterdir()) == []


def test_installs_the_x4_and_the_compact_generator(tmp_path):
    from magnigan.models import SRVGGNetCompact
    x4 = {"name": "rrdbnet", "scale": 4, "num_feat": 8, "num_block": 1, "num_grow_ch": 4}
    folder = install_public_model("realesrgan_x4plus", tmp_path / "m", tmp_path / "c",
                                  opener=lambda url: _rgb_checkpoint(scale=4), arch_override=x4, git_commit="x")
    assert json.loads((folder / "model_card.json").read_text())["transitions"] == [[5, 20]]
    torch.manual_seed(0)
    state = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=8, num_conv=2, upscale=4).state_dict()
    buffer = io.BytesIO()
    torch.save({"params": state}, buffer)
    compact = {"name": "srvgg", "scale": 4, "num_feat": 8, "num_conv": 2, "act_type": "prelu"}
    folder = install_public_model("realesr_general_x4v3", tmp_path / "m", tmp_path / "c",
                                  opener=lambda url: buffer.getvalue(), arch_override=compact, git_commit="x")
    card = json.loads((folder / "model_card.json").read_text())
    assert card["fast"] is True
    net, _ = load_generator(folder)
    assert net(torch.rand(1, 1, 6, 6)).shape == (1, 1, 24, 24)
