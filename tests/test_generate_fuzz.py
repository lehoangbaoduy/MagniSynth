"""Fuzzing the Generate page's untrusted inputs (GAN-FR41, PRD §8): upload bytes and names, ids
and start payloads only ever produce a clean GenerateError (or success), never another
exception, and never touch anything outside the generated store."""
import io
from pathlib import Path

import cv2
import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from magniprep.decode_limiter import DecodeLimiter
from magniprep.generate_import import ImportContext
from magniprep.generate_routes import GenerateConfig, GenerateService
from magniprep.generate_store import GeneratedStore, GenerateError
from magniprep.upload_config import UploadConfig
from magniprep.uploads import SpaceGuard
from tests.test_generate_routes import FakeBackend

SETTINGS = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
JSONISH = st.recursive(st.none() | st.booleans() | st.integers(-10**6, 10**6) | st.text(max_size=20),
                       lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=8), inner, max_size=4),
                       max_leaves=12)


def _service(root: Path) -> GenerateService:
    image = root / "data" / "img 10x.png"
    if not image.exists():
        image.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(image), np.zeros((48, 64), np.uint8))
    return GenerateService(
        store=GeneratedStore(root / "generated"), backend_loader=FakeBackend,
        resolve_object_image=lambda name, path: image if (name, path) == ("Obj", "Obj/img 10x.png") else None,
        trash_root=root / "trash",
        import_ctx=ImportContext(config=UploadConfig(), limiter=DecodeLimiter(2, 1.0), cache_root=root / "cache",
                                 space=SpaceGuard(0, max_in_flight=4)),
        config=GenerateConfig(frame=(64, 48)))


def _outside_files(root: Path) -> set:
    allowed = ("generated", "cache", "data", "trash")
    return {p for p in root.rglob("*") if p.is_file() and p.relative_to(root).parts[0] not in allowed}


@SETTINGS
@given(data=st.binary(max_size=2048), name=st.text(max_size=40), mag=st.one_of(st.none(), st.text(max_size=4)))
def test_upload_fuzz(tmp_path, data, name, mag):
    service = _service(tmp_path)
    try:
        result = service.import_upload(name, mag, io.BytesIO(data), str(len(data)))
        assert service.store.import_dir(result["import_id"]) is not None
    except GenerateError as err:
        assert err.status in (400, 413, 415)
    assert not _outside_files(tmp_path)
    assert not [p for p in (tmp_path / "cache").rglob("*") if p.is_file()]


@SETTINGS
@given(item=st.text(max_size=40), kind=st.text(max_size=12), fmt=st.text(max_size=5), clean=st.text(max_size=3))
def test_id_fuzz(tmp_path, item, kind, fmt, clean):
    service = _service(tmp_path)
    for call in (lambda: service.image_path(item, kind), lambda: service.download(item, fmt, clean),
                 lambda: service.read_meta(item), lambda: service.status(item), lambda: service.cancel(item)):
        try:
            path = call()
            assert Path(path).resolve().is_relative_to((tmp_path / "generated").resolve())
        except GenerateError as err:
            assert err.status in (400, 404)


@SETTINGS
@given(payload=JSONISH)
def test_start_payload_fuzz(tmp_path, payload):
    service = _service(tmp_path)
    try:
        job = service.start(payload)
        assert service.jobs.wait(job, 5)
    except GenerateError as err:
        assert err.status in (400, 404)
