"""magniprep.generate_import: stand-alone imports, converted to 8-bit gray with a warning (GAN-FR41)."""
import io
import json

import cv2
import numpy as np
import pytest
import tifffile

from magniprep.decode_limiter import DecodeLimiter
from magniprep.generate_import import ImportContext, import_upload, to_gray8
from magniprep.generate_store import GeneratedStore, GenerateError
from magniprep.upload_config import UploadConfig
from magniprep.uploads import SpaceGuard


def _encode(img, ext=".png"):
    ok, buf = cv2.imencode(ext, img)
    assert ok
    return buf.tobytes()


@pytest.fixture
def ctx(tmp_path):
    config = UploadConfig()
    return GeneratedStore(tmp_path / "generated"), ImportContext(
        config=config, limiter=DecodeLimiter(2, 1.0), cache_root=tmp_path / "cache",
        space=SpaceGuard(0, max_in_flight=2))


def _upload(ctx, data, filename="leaf 10x.png", mag=None, length=None):
    store, uctx = ctx
    return import_upload(store, uctx, filename, mag, io.BytesIO(data), str(len(data) if length is None else length))


def test_gray8_is_untouched():
    img = np.arange(48 * 64, dtype=np.uint8).reshape(48, 64)
    out, conversion = to_gray8(img)
    assert conversion is None and (out == img).all()


def test_colour_uses_bt601_luminance_and_drops_alpha():
    bgr = np.dstack([np.full((4, 4), v, np.uint8) for v in (10, 100, 200)])
    out, conversion = to_gray8(bgr)
    assert conversion == "rgb->gray" and (out == cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)).all()
    bgra = np.dstack([bgr, np.full((4, 4), 7, np.uint8)])
    out2, conversion2 = to_gray8(bgra)
    assert conversion2 == "rgba->gray" and (out2 == out).all()


def test_16_bit_is_rescaled_over_its_own_range():
    img = np.array([[1000, 2000], [3000, 1000]], np.uint16)
    out, conversion = to_gray8(img)
    assert conversion == "16-bit->8-bit" and out.dtype == np.uint8 and out.min() == 0 and out.max() == 255
    flat, _ = to_gray8(np.full((3, 3), 500, np.uint16))
    assert (flat == 0).all()
    both, c = to_gray8(np.dstack([img, img, img]))
    assert c == "rgb->gray,16-bit->8-bit" and both.dtype == np.uint8


def test_other_depths_are_refused():
    for img in (np.zeros((4, 4), np.float32), np.zeros((4, 4), np.int32), np.zeros((4, 4, 2), np.uint8)):
        with pytest.raises(GenerateError) as err:
            to_gray8(img)
        assert err.value.status == 415


def test_rgb_upload_is_converted_with_a_warning_and_the_original_kept(ctx):
    rgb = np.dstack([np.full((48, 64), v, np.uint8) for v in (10, 100, 200)])
    data = _encode(rgb)
    result = _upload(ctx, data)
    assert result["mag"] == 10 and result["width"] == 64 and result["height"] == 48
    assert "grayscale" in result["warning"]
    folder = ctx[0].import_dir(result["import_id"])
    assert (folder / "input.png").read_bytes() == data
    gray = cv2.imread(str(folder / "input_gray8.png"), cv2.IMREAD_UNCHANGED)
    assert gray.ndim == 2 and gray.dtype == np.uint8
    assert json.loads((folder / "input.json").read_text())["conversion"] == "rgb->gray"


def test_gray_upload_has_no_warning_and_mag_can_be_given(ctx):
    result = _upload(ctx, _encode(np.full((48, 64), 50, np.uint8)), filename="plain.png", mag="5")
    assert result["warning"] is None and result["mag"] == 5


def test_mag_is_required_when_the_name_has_none(ctx):
    for mag in (None, "7", "abc", "40"):   # 40x is the top level: nothing to generate from it
        with pytest.raises(GenerateError) as err:
            _upload(ctx, _encode(np.zeros((8, 8), np.uint8)), filename="plain.png", mag=mag)
        assert err.value.status == 400


def test_bad_names_lengths_and_contents_are_refused(ctx):
    data = _encode(np.zeros((8, 8), np.uint8))
    for name in ("../x 10x.png", "a/b 10x.png", "x 10x.exe", ""):
        with pytest.raises(GenerateError) as err:
            _upload(ctx, data, filename=name)
        assert err.value.status == 400
    with pytest.raises(GenerateError) as err:
        _upload(ctx, data, length=UploadConfig().max_upload_bytes + 1)
    assert err.value.status == 413
    with pytest.raises(GenerateError) as err:
        _upload(ctx, b"not an image at all" * 10)
    assert err.value.status == 415
    with pytest.raises(GenerateError) as err:
        _upload(ctx, data, length="12x")
    assert err.value.status == 400


def test_multi_page_tiff_is_refused(ctx):
    buf = io.BytesIO()
    with tifffile.TiffWriter(buf) as tif:
        tif.write(np.zeros((8, 8), np.uint8))
        tif.write(np.zeros((8, 8), np.uint8))
    with pytest.raises(GenerateError) as err:
        _upload(ctx, buf.getvalue(), filename="stack 10x.tif")
    assert err.value.status == 415


def test_no_temp_files_are_left_behind(ctx, tmp_path):
    with pytest.raises(GenerateError):
        _upload(ctx, b"junk" * 10)
    _upload(ctx, _encode(np.zeros((8, 8), np.uint8)))
    assert not [p for p in (tmp_path / "cache").rglob("*") if p.is_file()]


def test_conversion_happens_inside_the_decode_slot(ctx, monkeypatch):
    """Security review S1: a 16-bit RGBA conversion allocates as much as the decode."""
    import contextlib

    import magniprep.generate_import as gi
    state = {"inside": False, "converted_inside": None}

    class Limiter:
        @contextlib.contextmanager
        def slot(self):
            state["inside"] = True
            try:
                yield
            finally:
                state["inside"] = False

    real = gi.to_gray8
    monkeypatch.setattr(gi, "to_gray8", lambda img: (state.__setitem__("converted_inside", state["inside"]), real(img))[1])
    store, uctx = ctx
    uctx = gi.ImportContext(config=uctx.config, limiter=Limiter(), cache_root=uctx.cache_root, space=uctx.space)
    data = _encode(np.zeros((8, 8, 3), np.uint8))
    import_upload(store, uctx, "a 10x.png", None, io.BytesIO(data), str(len(data)))
    assert state["converted_inside"] is True
