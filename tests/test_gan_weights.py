"""magnigan.weights: fetching the public Real-ESRGAN weights safely and adapting them
from RGB to single-channel (GAN-FR22, layer L0; master prompt: weights_only=True,
pickled weights from the internet are code)."""
import hashlib
import json
import pickle

import pytest

torch = pytest.importorskip("torch")

from magnigan.models import RRDBNet, SRVGGNetCompact, UNetDiscriminatorSN  # noqa: E402
from magnigan.weights import (  # noqa: E402
    KNOWN_WEIGHTS, LUMA, WeightsIntegrityError, adapt_discriminator_rgb_state, adapt_generator_rgb_state,
    fetch_weights, load_state_dict,
)

TINY = {"num_feat": 8, "num_block": 1, "num_grow_ch": 4}


def _luma(rgb):
    return sum(w * rgb[:, c:c + 1] for c, w in enumerate(LUMA))


@pytest.mark.parametrize("scale", [2, 4])
def test_adapted_rrdbnet_matches_the_rgb_model_luminance(scale):
    torch.manual_seed(0)
    rgb = RRDBNet(num_in_ch=3, num_out_ch=3, scale=scale, **TINY).eval()
    gray = RRDBNet(scale=scale, **TINY).eval()
    gray.load_state_dict(adapt_generator_rgb_state(rgb.state_dict(), unshuffle=scale == 2))
    x = torch.rand(1, 1, 12, 16)
    with torch.no_grad():
        torch.testing.assert_close(gray(x), _luma(rgb(x.repeat(1, 3, 1, 1))), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("scale", [2, 4])
def test_adapted_compact_generator_matches_the_rgb_model_luminance(scale):
    torch.manual_seed(1)
    rgb = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=8, num_conv=2, upscale=scale).eval()
    gray = SRVGGNetCompact(num_feat=8, num_conv=2, upscale=scale).eval()
    gray.load_state_dict(adapt_generator_rgb_state(rgb.state_dict(), unshuffle=False, upscale=scale))
    x = torch.rand(1, 1, 10, 14)
    with torch.no_grad():
        torch.testing.assert_close(gray(x), _luma(rgb(x.repeat(1, 3, 1, 1))), atol=1e-5, rtol=1e-4)


def test_adapted_discriminator_scores_gray_like_the_rgb_model_scores_gray_replicated():
    torch.manual_seed(2)
    rgb = UNetDiscriminatorSN(num_in_ch=3, num_feat=8).eval()
    gray = UNetDiscriminatorSN(num_in_ch=1, num_feat=8).eval()
    gray.load_state_dict(adapt_discriminator_rgb_state(rgb.state_dict()))
    x = torch.rand(1, 1, 32, 32)
    with torch.no_grad():
        # untrained D outputs are ~1e5 in magnitude; float32 summation order alone gives ~1e-4 relative
        torch.testing.assert_close(gray(x), rgb(x.repeat(1, 3, 1, 1)), atol=1e-3, rtol=1e-3)


def test_luma_weights_sum_to_one():
    assert sum(LUMA) == pytest.approx(1.0)


def test_load_state_dict_unwraps_params_ema_and_params(tmp_path):
    state = RRDBNet(scale=4, **TINY).state_dict()
    for wrapper in ("params_ema", "params", None):
        path = tmp_path / f"{wrapper}.pth"
        torch.save({wrapper: state} if wrapper else state, path)
        loaded = load_state_dict(path)
        assert set(loaded) == set(state)


class Payload:
    def __reduce__(self):  # what a malicious checkpoint would do on unpickling
        return (print, ("pwned",))


def test_a_checkpoint_carrying_code_is_refused(tmp_path, capsys):
    path = tmp_path / "evil.pth"
    with open(path, "wb") as handle:
        pickle.dump({"params": Payload()}, handle)
    with pytest.raises(Exception):
        load_state_dict(path)
    assert "pwned" not in capsys.readouterr().out


def _opener(payload: bytes, calls: list):
    def fake(url):
        calls.append(url)
        return payload
    return fake


def _checkpoint_bytes(seed=0) -> bytes:
    import io
    torch.manual_seed(seed)
    buffer = io.BytesIO()
    torch.save({"params_ema": RRDBNet(num_in_ch=3, num_out_ch=3, scale=2, **TINY).state_dict()}, buffer)
    return buffer.getvalue()


V1 = _checkpoint_bytes(0)


def test_fetch_pins_the_hash_on_first_download_and_verifies_after(tmp_path):
    calls = []
    path = fetch_weights("realesrgan_x2plus", tmp_path, opener=_opener(V1, calls))
    assert path.read_bytes() == V1 and len(calls) == 1
    lock = json.loads((tmp_path / "weights.lock.json").read_text())
    assert lock["realesrgan_x2plus"]["sha256"] == hashlib.sha256(V1).hexdigest()
    assert fetch_weights("realesrgan_x2plus", tmp_path, opener=_opener(V1, calls)) == path
    assert len(calls) == 1  # cached and verified, not downloaded again
    path.write_bytes(b"tampered")
    with pytest.raises(WeightsIntegrityError):
        fetch_weights("realesrgan_x2plus", tmp_path, opener=_opener(V1, calls))


def test_a_download_that_does_not_match_an_expected_hash_is_never_written(tmp_path):
    with pytest.raises(WeightsIntegrityError):
        fetch_weights("realesrgan_x4plus", tmp_path, opener=_opener(V1, []), expected_sha256="0" * 64)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("payload", [b"<html>rate limited</html>", V1[: len(V1) // 2]])
def test_a_download_that_is_not_a_loadable_checkpoint_is_neither_written_nor_pinned(tmp_path, payload):
    # review M8: an error page or a truncated file must not be locked in as the trusted copy
    with pytest.raises(WeightsIntegrityError, match="loadable"):
        fetch_weights("realesrgan_x2plus", tmp_path, opener=_opener(payload, []))
    assert list(tmp_path.iterdir()) == []


def test_a_lock_entry_for_a_different_url_is_refused(tmp_path):
    fetch_weights("realesrgan_x2plus", tmp_path, opener=_opener(V1, []))
    lock = json.loads((tmp_path / "weights.lock.json").read_text())
    lock["realesrgan_x2plus"]["url"] = "https://example.org/other.pth"
    (tmp_path / "weights.lock.json").write_text(json.dumps(lock))
    with pytest.raises(WeightsIntegrityError, match="URL"):
        fetch_weights("realesrgan_x2plus", tmp_path, opener=_opener(V1, []))


def test_redirects_to_a_non_https_url_are_refused():
    from magnigan.weights import HttpsOnlyRedirects
    handler = HttpsOnlyRedirects()
    with pytest.raises(Exception, match="HTTPS"):
        handler.redirect_request(None, None, 302, "Found", {}, "http://evil.example/x.pth")


def test_an_oversized_download_is_refused(monkeypatch):
    from magnigan import weights as w

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n):
            return b"x" * n

        def geturl(self):
            return "https://github.com/x"

    monkeypatch.setattr(w, "MAX_DOWNLOAD_BYTES", 10)
    monkeypatch.setattr(w, "_open", lambda url: Response())
    with pytest.raises(ValueError, match="larger"):
        w._download("https://github.com/x")


def test_known_weights_are_https_github_releases_and_unknown_names_are_refused(tmp_path):
    assert {"realesrgan_x2plus", "realesrgan_x4plus", "realesr_general_x4v3"} <= set(KNOWN_WEIGHTS)
    for entry in KNOWN_WEIGHTS.values():
        assert entry["url"].startswith("https://github.com/xinntao/Real-ESRGAN/releases/download/")
    with pytest.raises(KeyError):
        fetch_weights("nope", tmp_path, opener=_opener(b"", []))
