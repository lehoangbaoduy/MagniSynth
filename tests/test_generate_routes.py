"""magniprep.generate_routes: the Generate page's logic behind §8, without HTTP and without
PyTorch (a fake backend stands in; GAN-FR43-49, GAN-NFR1, GAN-NFR7)."""
import io
import json
import threading
from datetime import datetime, timezone

import cv2
import numpy as np
import pytest

from magniprep.decode_limiter import DecodeLimiter
from magniprep.generate_import import ImportContext
from magniprep.generate_routes import GenerateConfig, GenerateService
from magniprep.generate_store import GeneratedStore, GenerateError
from magniprep.upload_config import UploadConfig
from magniprep.uploads import SpaceGuard

CARD = {"model_id": "x2-test", "scale": 2, "transitions": [[5, 10], [10, 20]], "layers": ["L0"],
        "metrics": {}, "fast": False, "weights_sha256": "ab" * 32, "git_commit": "abc1234", "fold": "none"}
CARD4 = {**CARD, "model_id": "x4-test", "scale": 4, "transitions": [[5, 20]]}


class FakeBackend:
    """Nearest-neighbour 'model'; optionally blocks until released (for the single-job rule)."""

    def __init__(self, cards=(CARD, CARD4), gate: threading.Event | None = None):
        self.cards, self.gate, self.calls = list(cards), gate, []

    def models(self):
        return [dict(c) for c in self.cards]

    def run(self, model_id, region, steps, progress, cancelled):
        card = next(c for c in self.cards if c["model_id"] == model_id)
        outs, image = [], region
        for step in range(steps):
            if self.gate is not None:
                self.gate.wait(5)
            if cancelled():
                raise RuntimeError("cancelled")
            image = np.kron(image, np.ones((card["scale"], card["scale"]), np.uint8))
            outs.append(image)
            progress(step + 1, steps)
        self.calls.append((model_id, region.shape, steps))
        return outs


IMAGE = (np.arange(48 * 64) % 251).astype(np.uint8).reshape(48, 64)


@pytest.fixture
def env(tmp_path):
    input_root = tmp_path / "data"
    image_path = input_root / "Leaf A" / "10x" / "leaf 10x.png"
    image_path.parent.mkdir(parents=True)
    cv2.imwrite(str(image_path), IMAGE)
    low = input_root / "Leaf A" / "5x.png"
    cv2.imwrite(str(low), IMAGE)
    images = {("Leaf A", "Leaf A/10x/leaf 10x.png"): image_path, ("Leaf A", "Leaf A/5x.png"): low}

    def make(backend=FakeBackend()):
        store = GeneratedStore(tmp_path / "generated")
        uctx = ImportContext(config=UploadConfig(), limiter=DecodeLimiter(2, 1.0), cache_root=tmp_path / "cache",
                             space=SpaceGuard(0, max_in_flight=2))
        return GenerateService(store=store, backend_loader=lambda: backend,
                               resolve_object_image=lambda name, path: images.get((name, path)),
                               trash_root=tmp_path / "trash", import_ctx=uctx,
                               config=GenerateConfig(frame=(64, 48)))
    return {"make": make, "input_root": input_root, "tmp": tmp_path}


def _start(service, **over):
    payload = {"source": {"object": "Leaf A", "path": "Leaf A/10x/leaf 10x.png"}, "from_mag": 10, "to_mag": 20,
               "model_id": "x2-test", "mode": "direct", "box": {"x": 8, "y": 4}, **over}
    return service.start(payload)


def _finish(service, job):
    assert service.jobs.wait(job, 10)
    status = service.status(job)
    assert status["state"] == "done", status
    return status["generation_id"]


def _code(fn, *args, **kwargs):
    with pytest.raises(GenerateError) as err:
        fn(*args, **kwargs)
    return err.value.status


def test_everything_is_503_when_generation_is_not_installed(env):
    for backend in (None, FakeBackend(cards=())):
        service = env["make"](backend)
        assert _code(service.models) == 503
        assert _code(_start, service) == 503
        assert _code(service.import_upload, "a 10x.png", None, io.BytesIO(b"x"), "1") == 503
        assert service.installed() is False


def test_models_list_cards_for_the_picker(env):
    models = env["make"]().models()
    assert [m["model_id"] for m in models] == ["x2-test", "x4-test"]
    assert set(models[0]) >= {"model_id", "scale", "transitions", "layers", "metrics", "fast"}


def test_direct_generation_from_an_object_image(env):
    service = env["make"]()
    gid = _finish(service, _start(service))
    folder = service.store.generation_dir(gid)
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["synthetic"] is True and meta["group"] == "Leaf A" and meta["model_id"] == "x2-test"
    assert meta["box"] == {"x": 8, "y": 4, "w": 32, "h": 24} and meta["mode"] == "direct"
    assert meta["source"] == {"object": "Leaf A", "path": "Leaf A/10x/leaf 10x.png"}
    assert len(meta["input_sha256"]) == 64 and meta["weights_sha256"] == "ab" * 32 and meta["conversion"] is None
    out = cv2.imread(str(folder / "output.tif"), cv2.IMREAD_UNCHANGED)
    assert out.shape == (48, 64)                                     # one camera frame
    assert (out == np.kron(IMAGE[4:28, 8:40], np.ones((2, 2), np.uint8))).all()
    assert cv2.imread(str(folder / "bicubic.png"), cv2.IMREAD_UNCHANGED).shape == (48, 64)
    assert (cv2.imread(str(folder / "input.png"), cv2.IMREAD_UNCHANGED) == IMAGE[4:28, 8:40]).all()
    assert [m["id"] for m in service.list_generations("Leaf A")] == [gid]


def test_generated_files_never_enter_the_data_root(env):
    before = sorted(p for p in env["input_root"].rglob("*"))
    service = env["make"]()
    _finish(service, _start(service))
    assert sorted(p for p in env["input_root"].rglob("*")) == before


def test_chain_mode_runs_a_x2_model_twice_and_keeps_the_intermediate(env):
    service = env["make"]()
    gid = _finish(service, _start(service, source={"object": "Leaf A", "path": "Leaf A/5x.png"}, from_mag=5,
                                  to_mag=20, mode="chain", box={"x": 0, "y": 0}))
    folder = service.store.generation_dir(gid)
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["mode"] == "chain" and meta["box"]["w"] == 16 and meta["box"]["h"] == 12
    assert [s["to_mag"] for s in meta["steps"]] == [10, 20]
    assert cv2.imread(str(folder / "intermediate.png"), cv2.IMREAD_UNCHANGED).shape == (24, 32)
    assert cv2.imread(str(folder / "output.tif"), cv2.IMREAD_UNCHANGED).shape == (48, 64)


def test_direct_x4_uses_a_x4_model(env):
    service = env["make"]()
    gid = _finish(service, _start(service, source={"object": "Leaf A", "path": "Leaf A/5x.png"}, from_mag=5,
                                  to_mag=20, model_id="x4-test", box={"x": 48, "y": 36}))
    assert service.store.generation_dir(gid) is not None


@pytest.mark.parametrize("over", [
    {"box": {"x": 33, "y": 0}}, {"box": {"x": -1, "y": 0}}, {"box": {"x": 0, "y": 25}}, {"box": {"x": "1", "y": 0}},
    {"box": {"x": True, "y": 0}}, {"box": [0, 0]}, {"box": None},
    {"model_id": "nope"}, {"model_id": "x4-test"},                      # x4 model on a x2 transition
    {"to_mag": 40}, {"from_mag": 20, "to_mag": 10}, {"from_mag": 10, "to_mag": 30}, {"from_mag": "10"},
    {"mode": "chain"},                                                  # chain needs a x4 transition
    {"mode": "magic"}, {"source": {"object": "Leaf A"}}, {"source": "Leaf A"},
    {"source": {"object": "Leaf A", "path": "Leaf A/10x/leaf 10x.png", "import_id": "i" + "0" * 20}},
])
def test_invalid_requests_are_400(env, over):
    assert _code(_start, env["make"](), **over) == 400


def test_unknown_sources_are_404(env):
    service = env["make"]()
    assert _code(_start, service, source={"object": "Leaf A", "path": "../../etc/passwd"}) == 404
    assert _code(_start, service, source={"import_id": "i" + "0" * 20}) == 404
    assert _code(_start, service, source={"import_id": "../x"}) == 404


def test_from_mag_must_match_an_object_image_level(env):
    """An object image's magnification comes from its name/folder; the client cannot relabel it."""
    assert _code(_start, env["make"](), from_mag=5) == 400


def test_a_second_job_is_409_with_the_running_id(env):
    gate = threading.Event()
    service = env["make"](FakeBackend(gate=gate))
    job = _start(service)
    with pytest.raises(GenerateError) as err:
        _start(service)
    assert err.value.status == 409 and err.value.extra == {"job_id": job}
    gate.set()
    _finish(service, job)


def test_cancel_leaves_no_generation(env):
    gate = threading.Event()
    service = env["make"](FakeBackend(gate=gate))
    job = _start(service)
    assert service.cancel(job) == {"ok": True}
    gate.set()
    assert service.jobs.wait(job, 5) and service.status(job)["state"] == "cancelled"
    assert service.list_generations("Leaf A") == []
    assert _code(service.status, "missing") == 404
    assert _code(service.cancel, "missing") == 404


def test_imported_images_generate_into_the_imports_group(env):
    service = env["make"]()
    ok, buf = cv2.imencode(".png", np.dstack([IMAGE, IMAGE, IMAGE]))
    data = buf.tobytes()
    imported = service.import_upload("leaf 10x.png", None, io.BytesIO(data), str(len(data)))
    assert imported["warning"]
    gid = _finish(service, _start(service, source={"import_id": imported["import_id"]}))
    meta = service.read_meta(gid)
    assert meta["group"] == "_imports" and meta["conversion"] == "rgb->gray"
    assert meta["source"] == {"import_id": imported["import_id"]}
    assert [m["id"] for m in service.list_generations("_imports")] == [gid]
    assert service.list_imports()[0]["import_id"] == imported["import_id"]


def test_an_input_smaller_than_one_box_is_refused(env):
    service = env["make"]()
    small = np.zeros((10, 10), np.uint8)
    ok, buf = cv2.imencode(".png", small)
    imported = service.import_upload("tiny 10x.png", None, io.BytesIO(buf.tobytes()), str(len(buf)))
    assert _code(_start, service, source={"import_id": imported["import_id"]}, box={"x": 0, "y": 0}) == 400


def test_images_downloads_and_delete(env):
    service = env["make"]()
    gid = _finish(service, _start(service))
    for kind in ("output", "preview", "bicubic", "input"):
        assert service.image_path(gid, kind).is_file()
    assert _code(service.image_path, gid, "meta") == 400
    assert _code(service.image_path, "g" + "0" * 20, "output") == 404
    labelled, name = service.download(gid, "png", "0")
    clean, _ = service.download(gid, "png", "1")
    assert name.startswith("GAN_") and labelled != clean
    assert _code(service.download, gid, "gif", "0") == 400
    assert _code(service.download, gid, "png", "maybe") == 400
    assert service.delete(gid, datetime(2026, 11, 18, tzinfo=timezone.utc)) == {"ok": True}
    assert service.list_generations("Leaf A") == [] and any((env["tmp"] / "trash").iterdir())
    assert _code(service.delete, gid, datetime(2026, 11, 18, tzinfo=timezone.utc)) == 404


def test_a_broken_backend_install_is_503_and_loaded_once(env):
    calls = []

    def loader():
        calls.append(1)
        raise OSError("libcudart.so: cannot open shared object file")

    service = env["make"]()
    service._loader = loader
    for _ in range(3):
        with pytest.raises(GenerateError) as err:
            service.models()
        assert err.value.status == 503 and "could not be loaded" in str(err.value)
    assert len(calls) == 1


def test_box_boundaries(env):
    service = env["make"]()
    _finish(service, _start(service, box={"x": 32, "y": 24}))          # flush with the bottom-right corner
    assert _code(_start, service, box={"x": 32, "y": 25}) == 400


def test_a_non_gray8_object_image_fails_with_a_clear_message(env, tmp_path):
    rgb = env["input_root"] / "Leaf A" / "10x" / "leaf 10x.png"
    cv2.imwrite(str(rgb), np.dstack([IMAGE, IMAGE, IMAGE]))
    service = env["make"]()
    job = _start(service)
    assert service.jobs.wait(job, 10)
    status = service.status(job)
    assert status["state"] == "failed" and "8-bit grayscale" in status["error"]


def test_damaged_generation_is_500_on_read_and_still_deletable(env):
    service = env["make"]()
    gid = _finish(service, _start(service))
    (service.store.generation_dir(gid) / "meta.json").write_text("not json")
    assert _code(service.download, gid, "png", "0") == 500
    assert service.delete(gid, datetime(2026, 11, 18, tzinfo=timezone.utc)) == {"ok": True}


def test_imports_can_be_deleted_through_the_service(env):
    service = env["make"]()
    ok, buf = cv2.imencode(".png", IMAGE)
    imported = service.import_upload("leaf 10x.png", None, io.BytesIO(buf.tobytes()), str(len(buf)))
    assert service.delete(imported["import_id"], datetime(2026, 11, 18, tzinfo=timezone.utc)) == {"ok": True}
    assert service.list_imports() == []


def test_the_frame_is_published_for_the_page(env):
    assert env["make"]().frame() == [64, 48]
