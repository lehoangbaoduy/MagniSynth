"""magnigan.shards: pre-training patches in checksummed .npz shards that load without
pickle (GAN-FR13, GAN-FR61)."""
import json

import numpy as np
import pytest

from magnigan.shards import ShardError, ShardManifest, iter_patches, read_shard, write_shard


def _patches(n, size=16, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, size, size), dtype=np.uint8)


def test_write_then_read_round_trips_with_coordinates(tmp_path):
    hr = _patches(5)
    coords = np.arange(10, dtype=np.int32).reshape(5, 2)
    entry = write_shard(tmp_path, "slideA", 0, hr, coords)
    assert entry["count"] == 5 and len(entry["sha256"]) == 64 and entry["slide"] == "slideA"
    patches, got_coords = read_shard(tmp_path / entry["file"], entry["sha256"])
    np.testing.assert_array_equal(patches, hr)
    np.testing.assert_array_equal(got_coords, coords)


def test_a_tampered_shard_is_refused(tmp_path):
    entry = write_shard(tmp_path, "s", 0, _patches(3), np.zeros((3, 2), np.int32))
    path = tmp_path / entry["file"]
    path.write_bytes(path.read_bytes()[:-5] + b"xxxxx")
    with pytest.raises(ShardError, match="sha256"):
        read_shard(path, entry["sha256"])


def test_an_object_array_is_never_unpickled(tmp_path):
    import hashlib
    path = tmp_path / "evil.npz"
    np.savez(path, hr=np.array([object()], dtype=object), coords=np.zeros((1, 2), np.int32))
    with pytest.raises(ShardError):
        read_shard(path, hashlib.sha256(path.read_bytes()).hexdigest())


def test_wrong_dtype_or_shape_is_refused(tmp_path):
    with pytest.raises(ValueError):
        write_shard(tmp_path, "s", 0, _patches(2).astype(np.float32), np.zeros((2, 2), np.int32))
    with pytest.raises(ValueError):
        write_shard(tmp_path, "s", 0, _patches(2), np.zeros((3, 2), np.int32))


def test_manifest_accumulates_and_saves_atomically(tmp_path):
    manifest = ShardManifest.load(tmp_path)
    assert manifest.total == 0 and manifest.slides_done == []
    e1 = write_shard(tmp_path, "a", 0, _patches(4), np.zeros((4, 2), np.int32))
    manifest = manifest.with_slide("a", [e1])
    manifest.save(tmp_path)
    again = ShardManifest.load(tmp_path)
    assert again.total == 4 and again.slides_done == ["a"]
    assert json.loads((tmp_path / "manifest.json").read_text())["shards"][0]["file"] == e1["file"]
    assert not list(tmp_path.glob(".manifest*"))


def test_iter_patches_verifies_every_shard(tmp_path):
    manifest = ShardManifest.load(tmp_path)
    entries = [write_shard(tmp_path, "a", i, _patches(3, seed=i), np.zeros((3, 2), np.int32)) for i in range(2)]
    manifest = manifest.with_slide("a", entries)
    manifest.save(tmp_path)
    assert sum(len(p) for p in iter_patches(tmp_path)) == 6
    (tmp_path / entries[1]["file"]).write_bytes(b"garbage")
    with pytest.raises(ShardError):
        list(iter_patches(tmp_path))


def test_manifest_refuses_shard_files_outside_its_folder(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"format_version": 1, "shards": [{"file": "../x.npz", "sha256": "0" * 64, "count": 1, "slide": "a"}],
         "slides_done": ["a"], "provenance": {}}))
    with pytest.raises(ShardError, match="outside"):
        list(iter_patches(tmp_path))


def test_a_manifest_entry_missing_keys_is_a_shard_error(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"format_version": 1, "shards": [{"file": "a.npz"}], "slides_done": [], "rejected": {}, "provenance": {}}))
    with pytest.raises(ShardError):
        ShardManifest.load(tmp_path)


def test_with_slide_clears_an_earlier_rejection(tmp_path):
    manifest = ShardManifest().with_rejected("a", "md5 mismatch")
    entry = write_shard(tmp_path, "a", 0, _patches(2), np.zeros((2, 2), np.int32))
    assert manifest.with_slide("a", [entry]).rejected == {}
