"""magnigan.pretrain_data: CAMELYON17 slides, one at a time -> verified download ->
tile-wise decode -> gray, filtered HR patches -> shards -> slide deleted (GAN-FR10,
GAN-FR59). Uses small synthetic tiled-JPEG BigTIFFs; never downloads in tests."""
import hashlib
import json

import cv2
import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")
pytest.importorskip("imagecodecs")

from magnigan import pretrain_data as pd  # noqa: E402
from magnigan.pretrain_data import (  # noqa: E402
    PretrainConfig, build_shards, extract_patches, is_sharp, load_pretrain_config, tissue_fraction,
)
from magnigan.shards import ShardManifest, iter_patches  # noqa: E402

TILE = 64


def _slide(path, height=320, width=448, seed=0):
    """An RGB 'tissue' slide: pink texture on the left 3/4, white background on the right."""
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(rng.random((height, width)).astype(np.float32), (0, 0), 2)
    tissue = np.stack([200 - 80 * noise, 120 - 60 * noise, 170 - 60 * noise], -1)
    img = np.full((height, width, 3), 245, np.float32)
    img[:, : width * 3 // 4] = tissue[:, : width * 3 // 4]
    tifffile.imwrite(path, img.clip(0, 255).astype(np.uint8), bigtiff=True, tile=(TILE, TILE),
                     compression="jpeg", photometric="rgb")
    return path


def _cfg(**kw):
    base = dict(slides=("s1", "s2"), hr_downsample=2, patch_size=32, max_patches_per_slide=100,
                max_total_patches=1000, min_tissue_fraction=0.5, min_sharpness=1.0, patches_per_shard=8,
                max_slide_bytes=50_000_000, min_free_bytes=0, max_shard_bytes_total=10_000_000, seed=0)
    return PretrainConfig(**{**base, **kw})


class FakeSource:
    """Serves local slides by name with the md5 the publisher would list."""

    def __init__(self, folder, names, corrupt=()):
        self.paths = {n: _slide(folder / f"src_{n}.tif", seed=i) for i, n in enumerate(names)}
        self.corrupt = set(corrupt)
        self.downloads = []

    def checksums(self):
        return {n: hashlib.md5(p.read_bytes()).hexdigest() for n, p in self.paths.items()}

    def fetch(self, name, dest, cfg):
        self.downloads.append(name)
        data = self.paths[name].read_bytes()
        dest.write_bytes(data[:-10] + b"0123456789" if name in self.corrupt else data)
        return dest


def test_filters():
    white = np.full((32, 32), 250, np.uint8)
    assert tissue_fraction(white, 220) == 0.0
    flat_tissue = np.full((32, 32), 150, np.uint8)
    assert tissue_fraction(flat_tissue, 220) == 1.0 and not is_sharp(flat_tissue, 1.0)
    noisy = np.random.default_rng(0).integers(0, 200, (32, 32), dtype=np.uint8)
    assert is_sharp(noisy, 1.0)


def test_extract_patches_reads_tile_by_tile_and_keeps_only_tissue(tmp_path):
    path = _slide(tmp_path / "s.tif")
    patches, coords = extract_patches(path, _cfg(), seed=1)
    assert patches.dtype == np.uint8 and patches.shape[1:] == (32, 32) and len(patches) > 0
    # tissue occupies x < 336 at level 0; every kept patch must come from there
    assert all(x + TILE <= 336 for _, x in coords)
    # every coordinate is on the level-0 tile grid
    assert all(y % TILE == 0 and x % TILE == 0 for y, x in coords)


def test_gray_conversion_is_bt601():
    rgb = np.zeros((TILE, TILE, 3), np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 200, 100, 50
    gray = pd.to_gray(rgb)
    assert int(gray[0, 0]) == round(0.299 * 200 + 0.587 * 100 + 0.114 * 50)


def test_patch_caps_are_respected(tmp_path):
    path = _slide(tmp_path / "s.tif")
    patches, _ = extract_patches(path, _cfg(max_patches_per_slide=3), seed=1)
    assert len(patches) == 3


def test_build_processes_slides_one_at_a_time_and_deletes_each(tmp_path, monkeypatch):
    src = FakeSource(tmp_path, ["s1", "s2"])
    live = []
    real = pd.extract_patches

    def spy(path, cfg, seed):
        live.append(sorted(p.name for p in (tmp_path / "out" / "tmp").iterdir()))
        return real(path, cfg, seed)

    monkeypatch.setattr(pd, "extract_patches", spy)
    manifest = build_shards(_cfg(), tmp_path / "out", source=src)
    assert manifest.slides_done == ["s1", "s2"] and manifest.total > 0
    assert all(len(names) == 1 for names in live)          # never two slides on disk
    assert list((tmp_path / "out" / "tmp").iterdir()) == []  # each slide deleted after use
    assert sum(len(p) for p in iter_patches(tmp_path / "out")) == manifest.total
    prov = json.loads((tmp_path / "out" / "manifest.json").read_text())["provenance"]
    assert prov["source"]["s1"]["md5"] == src.checksums()["s1"]


def test_a_rerun_skips_finished_slides(tmp_path):
    src = FakeSource(tmp_path, ["s1", "s2"])
    build_shards(_cfg(slides=("s1",)), tmp_path / "out", source=src)
    build_shards(_cfg(), tmp_path / "out", source=src)
    assert src.downloads == ["s1", "s2"]
    assert ShardManifest.load(tmp_path / "out").slides_done == ["s1", "s2"]


def test_a_checksum_mismatch_rejects_the_slide_and_removes_it(tmp_path):
    src = FakeSource(tmp_path, ["s1", "s2"], corrupt={"s1"})
    manifest = build_shards(_cfg(), tmp_path / "out", source=src)
    assert manifest.slides_done == ["s2"]
    assert manifest.rejected == {"s1": "md5 mismatch"}
    assert list((tmp_path / "out" / "tmp").iterdir()) == []


def test_not_enough_free_space_stops_before_downloading(tmp_path, monkeypatch):
    src = FakeSource(tmp_path, ["s1"])
    monkeypatch.setattr(pd.shutil, "disk_usage", lambda p: type("U", (), {"free": 10})())
    with pytest.raises(pd.StorageBudgetError):
        build_shards(_cfg(min_free_bytes=1_000), tmp_path / "out", source=src)
    assert src.downloads == []


def test_the_total_patch_budget_stops_the_build(tmp_path):
    src = FakeSource(tmp_path, ["s1", "s2"])
    manifest = build_shards(_cfg(max_total_patches=5), tmp_path / "out", source=src)
    assert manifest.total == 5 and src.downloads == ["s1"]


def test_unknown_slides_and_bad_config_are_refused(tmp_path):
    with pytest.raises(ValueError):
        _cfg(slides=("../etc",))
    with pytest.raises(ValueError):
        _cfg(source_url="http://insecure.example/x")
    with pytest.raises(ValueError):
        _cfg(patch_size=0)
    path = tmp_path / "p.toml"
    path.write_text('slides = ["patient_000_node_0"]\nbogus = 1\n')
    with pytest.raises(ValueError, match="bogus"):
        load_pretrain_config(path)


def test_shipped_default_config_loads_and_fits_the_storage_budget():
    cfg = load_pretrain_config(pd.DEFAULT_CONFIG_PATH)
    assert len(cfg.slides) >= 5
    assert cfg.max_shard_bytes_total <= 150 * 10 ** 9      # GAN-FR59
    assert cfg.source_url.startswith("https://")


def test_public_source_parses_the_publishers_checksum_file():
    text = "a270a3270791be6bafed43675a061d33 *images/patient_000_node_0.tif\nxx *README.md\n"
    assert pd.parse_checksums(text) == {"patient_000_node_0": "a270a3270791be6bafed43675a061d33"}


# ---- review fixes (M1-M3, M6, M7) ----

class BadSource(FakeSource):
    """s1 is not a TIFF at all; its md5 is listed correctly, so only decoding fails."""

    def __init__(self, folder):
        super().__init__(folder, ["s1", "s2"])
        self.paths["s1"] = folder / "not_a_tiff.tif"
        self.paths["s1"].write_bytes(b"this is not a tiff")


def test_a_slide_that_fails_to_decode_is_rejected_and_the_build_continues(tmp_path):
    src = BadSource(tmp_path)
    manifest = build_shards(_cfg(), tmp_path / "out", source=src)
    assert manifest.slides_done == ["s2"]
    assert set(manifest.rejected) == {"s1"} and manifest.rejected["s1"]
    assert list((tmp_path / "out" / "tmp").iterdir()) == []


def test_rejected_slides_are_skipped_on_rerun_unless_retried_and_cleared_on_success(tmp_path):
    src = FakeSource(tmp_path, ["s1", "s2"], corrupt={"s1"})
    build_shards(_cfg(), tmp_path / "out", source=src)
    build_shards(_cfg(), tmp_path / "out", source=src)
    assert src.downloads == ["s1", "s2"]                       # not re-downloaded
    src.corrupt = set()
    manifest = build_shards(_cfg(), tmp_path / "out", source=src, retry_rejected=True)
    assert src.downloads == ["s1", "s2", "s1"]
    assert manifest.slides_done == ["s2", "s1"] and manifest.rejected == {}


def test_resuming_with_different_patch_settings_is_refused(tmp_path):
    src = FakeSource(tmp_path, ["s1", "s2"])
    build_shards(_cfg(slides=("s1",)), tmp_path / "out", source=src)
    from magnigan.shards import ShardError
    with pytest.raises(ShardError, match="patch_size"):
        build_shards(_cfg(patch_size=16), tmp_path / "out", source=src)
    build_shards(_cfg(max_total_patches=999), tmp_path / "out", source=src)   # caps may change


def test_every_config_key_must_be_present_and_slides_non_empty(tmp_path):
    with pytest.raises(ValueError):
        _cfg(slides=())
    path = tmp_path / "p.toml"
    path.write_text('slides = ["patient_000_node_0"]\n')
    with pytest.raises(ValueError, match="missing"):
        load_pretrain_config(path)
    path.write_text(pd.DEFAULT_CONFIG_PATH.read_text().replace('slides = [', 'slides_x = [', 1))
    with pytest.raises(ValueError):
        load_pretrain_config(path)


def test_partial_edge_tiles_are_skipped_and_patches_match_the_slide(tmp_path):
    path = _slide(tmp_path / "s.tif", height=300, width=420)        # not a multiple of the tile
    cfg = _cfg(patch_size=16)                                       # 4 patches per 64 px tile at /2
    patches, coords = extract_patches(path, cfg, seed=3)
    assert len(patches) > 4
    # full tiles end at y=256, x=384; a patch's level-0 footprint is 16 x 2 = 32 px
    assert all(y + 32 <= 256 and x + 32 <= 384 for y, x in coords)
    assert any(y % TILE for y, _ in coords) or any(x % TILE for _, x in coords)   # intra-tile offsets occur
    full = tifffile.imread(path)
    gray = pd.to_gray(full)
    for patch, (y, x) in zip(patches[:6], coords[:6]):
        region = gray[y:y + 32, x:x + 32]
        expected = cv2.resize(region, (16, 16), interpolation=cv2.INTER_AREA)
        assert np.abs(patch.astype(int) - expected.astype(int)).max() <= 1


def test_implausible_tiff_geometry_is_refused(tmp_path):
    big_tile = tmp_path / "big.tif"
    tifffile.imwrite(big_tile, np.zeros((64, 4096, 3), np.uint8), tile=(16, 4096), compression="jpeg",
                     photometric="rgb")
    with pytest.raises(ValueError, match="tile"):
        extract_patches(big_tile, _cfg(), seed=0)
    raw = tmp_path / "raw.tif"
    tifffile.imwrite(raw, np.zeros((128, 128, 3), np.uint8), tile=(64, 64), photometric="rgb")
    with pytest.raises(ValueError, match="compression"):
        extract_patches(raw, _cfg(), seed=0)


def test_public_checksum_file_larger_than_the_cap_is_refused(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n):
            return b"x" * n

    monkeypatch.setattr(pd, "MAX_CHECKSUM_FILE_BYTES", 10)
    monkeypatch.setattr("magnigan.weights._open", lambda url: Response())
    with pytest.raises(ValueError, match="larger"):
        pd.PublicSource(_cfg()).checksums()
