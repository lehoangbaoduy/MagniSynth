"""magniprep.generate_store: the generated/ tree outside the data root (GAN-FR40, GAN-FR47, PRD §9)."""
import io
import json
import os
from datetime import datetime, timezone

import numpy as np
import pytest
import tifffile
from PIL import Image

from magniprep.generate_store import (
    IMPORTS_GROUP,
    GeneratedStore,
    burn_label,
    is_valid_id,
    new_id,
    render_download,
)

NOW = datetime(2026, 11, 18, 12, 0, tzinfo=timezone.utc)


def _meta(**extra):
    return {"model_id": "x2-test", "weights_sha256": "ab" * 32, "git_commit": "abc1234", "from_mag": 10,
            "to_mag": 20, "box": {"x": 1, "y": 2, "w": 32, "h": 24}, **extra}


def _save(store, group="Leaf A", **extra):
    out = np.tile(np.arange(64, dtype=np.uint8), (48, 1))
    return store.save_generation(group, {"output.tif": out, "preview.png": out, "bicubic.png": out,
                                         "input.png": out[:24, :32]}, _meta(**extra))


def test_ids_are_random_and_strictly_shaped():
    a, b = new_id("g"), new_id("g")
    assert a != b and is_valid_id(a, "g") and is_valid_id(new_id("i"), "i")
    for bad in ("", "g", "../g", "g" + "z" * 20, a + "0", a.upper(), "i" + a[1:]):
        assert not is_valid_id(bad, "g")


def test_save_list_and_resolve(tmp_path):
    store = GeneratedStore(tmp_path / "generated")
    gid = _save(store)
    folder = store.generation_dir(gid)
    assert folder is not None and folder.parent.parent == (tmp_path / "generated").resolve()
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["synthetic"] is True and meta["id"] == gid and meta["group"] == "Leaf A" and meta["created_at"]
    assert {p.name for p in folder.iterdir()} >= {"output.tif", "preview.png", "bicubic.png", "input.png", "meta.json"}
    assert [m["id"] for m in store.list_generations("Leaf A")] == [gid]
    assert store.list_generations("Other") == []
    assert not any((tmp_path / "generated" / ".tmp").iterdir())       # nothing half-written left


def test_hostile_object_names_stay_inside_the_store(tmp_path):
    store = GeneratedStore(tmp_path / "generated")
    for name in ("..", "../../etc", "a/b", ".", "_imports", "x\\y"):
        gid = _save(store, group=name)
        assert store.generation_dir(gid).resolve().is_relative_to((tmp_path / "generated").resolve())
        assert [m["id"] for m in store.list_generations(name)] == [gid]
    assert store.list_generations(None) == []      # an object named "_imports" is not the imports group
    gid = _save(store, group=None)
    assert store.read_meta(gid)["group"] == IMPORTS_GROUP and [m["id"] for m in store.list_generations(None)] == [gid]


def test_unknown_or_malformed_ids_resolve_to_nothing(tmp_path):
    store = GeneratedStore(tmp_path / "generated")
    _save(store)
    assert store.generation_dir(new_id("g")) is None
    assert store.generation_dir("../../etc/passwd") is None
    assert store.import_dir(new_id("i")) is None


def test_a_symlink_out_of_the_store_is_refused(tmp_path):
    store = GeneratedStore(tmp_path / "generated")
    gid = _save(store)
    folder = store.generation_dir(gid)
    outside = tmp_path / "secret"
    outside.mkdir()
    fake = new_id("g")
    os.symlink(outside, folder.parent / fake)
    assert store.generation_dir(fake) is None


def test_delete_moves_to_trash(tmp_path):
    store = GeneratedStore(tmp_path / "generated")
    gid = _save(store)
    landed = store.delete_generation(gid, tmp_path / "trash", NOW)
    assert landed.is_relative_to(tmp_path / "trash") and (landed / "meta.json").is_file()
    assert store.generation_dir(gid) is None and store.list_generations("Leaf A") == []


def test_imports_are_stored_with_the_original_kept(tmp_path):
    store = GeneratedStore(tmp_path / "generated")
    original = tmp_path / "upload.tmp"
    original.write_bytes(b"original bytes")
    gray = np.full((48, 64), 9, np.uint8)
    iid = store.save_import(original, ".png", gray, {"mag": 10, "conversion": "rgb->gray"})
    folder = store.import_dir(iid)
    assert (folder / "input.png").read_bytes() == b"original bytes"
    assert (folder / "input_gray8.png").is_file()
    record = json.loads((folder / "input.json").read_text())
    assert record["mag"] == 10 and record["conversion"] == "rgb->gray" and record["import_id"] == iid
    assert record["width"] == 64 and record["height"] == 48


def test_burned_label_marks_a_corner_and_leaves_the_input_alone():
    img = np.full((96, 128), 128, np.uint8)
    out = burn_label(img, "GAN-generated - x2-test")
    assert (img == 128).all() and out.shape == img.shape and (out != 128).any()
    assert (out[:20] == 128).all()      # only the bottom band changes


def test_downloads_carry_synthetic_metadata_and_a_label_by_default():
    out = np.full((96, 128), 100, np.uint8)
    meta = {**_meta(), "id": "g" + "0" * 20, "group": "Leaf A"}
    png, name = render_download(out, meta, "png", clean=False)
    assert name.startswith("GAN_") and name.endswith(".png") and "/" not in name
    image = Image.open(io.BytesIO(png))
    assert "synthetic" in image.text.get("Description", "") and "x2-test" in image.text["Description"]
    assert (np.asarray(image) != 100).any()
    tif, tname = render_download(out, meta, "tif", clean=True)
    assert tname.endswith(".tif")
    with tifffile.TiffFile(io.BytesIO(tif)) as handle:
        assert "synthetic" in handle.pages[0].description and "ab" * 32 in handle.pages[0].description
        assert (handle.pages[0].asarray() == 100).all()        # clean: metadata-marked only
    with pytest.raises(ValueError):
        render_download(out, meta, "jpg", clean=False)


def test_stored_generated_files_are_marked_synthetic_in_the_file_itself(tmp_path):
    """Review C8: a file copied straight out of the store still says what it is."""
    store = GeneratedStore(tmp_path / "generated")
    folder = store.generation_dir(_save(store, mode="direct"))
    with tifffile.TiffFile(folder / "output.tif") as handle:
        assert "synthetic" in handle.pages[0].description
    assert "synthetic" in Image.open(folder / "preview.png").text.get("Description", "")


def test_listing_order_is_stable_within_a_second(tmp_path):
    store = GeneratedStore(tmp_path / "generated")
    ids = [_save(store) for _ in range(4)]
    listed = [m["id"] for m in store.list_generations("Leaf A")]
    assert sorted(listed) == sorted(ids) and listed == [m["id"] for m in store.list_generations("Leaf A")]
    assert all("." in m["created_at"] for m in store.list_generations("Leaf A"))     # milliseconds


def test_a_damaged_meta_still_lists_and_deletes(tmp_path):
    store = GeneratedStore(tmp_path / "generated")
    gid = _save(store)
    (store.generation_dir(gid) / "meta.json").write_text("{ truncated")
    with pytest.raises(ValueError, match="damaged"):
        store.read_meta(gid)
    assert store.delete_generation(gid, tmp_path / "trash", NOW) is not None
    assert store.generation_dir(gid) is None


def test_imports_can_be_deleted(tmp_path):
    store = GeneratedStore(tmp_path / "generated")
    original = tmp_path / "u.tmp"
    original.write_bytes(b"x")
    iid = store.save_import(original, ".png", np.zeros((4, 4), np.uint8), {"mag": 10})
    assert store.delete_import(iid, tmp_path / "trash", NOW) is not None
    assert store.import_dir(iid) is None and store.list_imports() == []
