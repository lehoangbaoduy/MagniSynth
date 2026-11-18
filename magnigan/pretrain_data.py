"""Pre-training data, layer L1: CAMELYON17 brightfield histology -> gray HR patches -> shards
(GAN-FR10, GAN-FR13, GAN-FR59, GAN-FR61; decision D11).

    python -m magnigan.pretrain_data build OUT_DIR [--config magnigan/config/pretrain.toml]

CAMELYON17 is CC0 (``data_sources.md``). Its slides are 1.4-2.8 GB JPEG-tiled BigTIFFs at
~0.24 um/px (level 0). Storage budget (GAN-FR59): slides are handled **one at a time**:

1. check free space (``min_free_bytes``) before downloading anything;
2. download over HTTPS (redirects HTTPS-only, size-capped) into ``OUT_DIR/tmp``;
3. verify the MD5 against the publisher's ``checksums.md5``; reject on mismatch (an
   integrity check against corruption and truncation, not authenticity: both files come
   from the same HTTPS origin);
4. decode level-0 tiles **one at a time** in a seeded random order (never the whole slide),
   convert to gray (ITU-R BT.601), reduce by ``hr_downsample`` and cut ``patch_size`` patches;
   keep patches that are mostly tissue and not blurred;
5. write shards, update ``manifest.json`` atomically, delete the slide.

A rerun skips finished slides and, unless ``--retry-rejected``, rejected ones; any failure
on one slide (size cap, network, undecodable or implausible TIFF) rejects that slide with
the reason and the build continues. A rerun must keep the settings that define a patch
(``DATA_FIELDS``); caps may change. The low-mag input is not stored: it is synthesised during
training from the calibrated degradation (D11).
"""
import argparse
import hashlib
import math
import re
import shutil
import sys
import tomllib
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from magnigan.shards import SLIDE_NAME, ShardError, ShardManifest, write_shard

DEFAULT_CONFIG_PATH = Path(__file__).parent / "config" / "pretrain.toml"
CHUNK_BYTES = 8 * 1024 * 1024
MAX_CHECKSUM_FILE_BYTES = 4 * 1024 * 1024
# Plausibility bounds for an untrusted slide before anything is decoded (review M7).
MAX_TILE_SIDE = 2048
MAX_IMAGE_PIXELS = 50_000_000_000      # CAMELYON17 level 0 is ~2e10
JPEG = 7
CONTIG = 1
REASON_CHARS = 300
# Settings that define what a patch IS; a resumed build must not change them (review M3).
DATA_FIELDS = ("source_url", "hr_downsample", "patch_size", "tissue_max_gray", "min_tissue_fraction",
               "min_sharpness", "seed")
CHECKSUM_LINE = re.compile(r"^([0-9a-f]{32}) \*images/([A-Za-z0-9._-]+)\.tif$")


class StorageBudgetError(RuntimeError):
    """Not enough free disk space to take the next slide safely (GAN-FR59)."""


@dataclass(frozen=True)
class PretrainConfig:
    source_url: str = "https://camelyon-dataset.s3.amazonaws.com/CAMELYON17"
    slides: tuple[str, ...] = ()
    hr_downsample: int = 2             # level-0 pixels per HR pixel (~0.48 um/px at 2)
    patch_size: int = 256              # HR patch side; the LR is synthesised from it
    max_patches_per_slide: int = 4000
    max_total_patches: int = 40000
    tissue_max_gray: int = 220         # gray below this counts as tissue (glass is ~240+)
    min_tissue_fraction: float = 0.5
    min_sharpness: float = 25.0        # variance of the Laplacian; rejects out-of-focus patches
    patches_per_shard: int = 1000
    max_slide_bytes: int = 4 * 10 ** 9
    min_free_bytes: int = 8 * 10 ** 9  # one slide plus margin must fit before a download starts
    max_shard_bytes_total: int = 150 * 10 ** 9
    seed: int = 0

    def __post_init__(self) -> None:
        if not self.source_url.startswith("https://"):
            raise ValueError("source_url must be HTTPS")
        if not self.slides or isinstance(self.slides, str):
            raise ValueError("slides must be a non-empty list of slide names")
        if any(not isinstance(s, str) or not SLIDE_NAME.fullmatch(s) for s in self.slides):
            raise ValueError("slide names must be plain names such as patient_000_node_0")
        for key in ("hr_downsample", "patch_size", "max_patches_per_slide", "max_total_patches",
                    "patches_per_shard", "max_slide_bytes", "max_shard_bytes_total", "tissue_max_gray"):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{key} must be an integer >= 1")
        if not 0.0 <= self.min_tissue_fraction <= 1.0 or not 0 < self.tissue_max_gray <= 255:
            raise ValueError("tissue thresholds out of range")
        if self.min_sharpness < 0 or self.min_free_bytes < 0:
            raise ValueError("min_sharpness and min_free_bytes must be >= 0")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError("seed must be an integer")


def load_pretrain_config(path: Path) -> PretrainConfig:
    with open(path, "rb") as handle:
        data = tomllib.load(handle)
    names = {f.name for f in fields(PretrainConfig)}
    unknown, missing = sorted(set(data) - names), sorted(names - set(data))
    if unknown:
        raise ValueError(f"unknown pretrain config key(s): {', '.join(unknown)}")
    if missing:   # every key explicit, no hidden defaults (GAN-NFR6, review M6)
        raise ValueError(f"pretrain config is missing key(s): {', '.join(missing)}")
    if not isinstance(data["slides"], list):
        raise ValueError("slides must be a list of slide names")
    return PretrainConfig(**{**data, "slides": tuple(data["slides"])})


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luma, the same weights as the RGB->gray weight adaptation (D8)."""
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def tissue_fraction(gray: np.ndarray, max_gray: int) -> float:
    return float(np.mean(gray < max_gray))


def is_sharp(gray: np.ndarray, min_sharpness: float) -> bool:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var()) >= min_sharpness


def _tile_patches(gray_tile: np.ndarray, cfg: PretrainConfig):
    """(dy, dx, patch) for every full patch of a reduced tile (dy, dx in level-0 px)."""
    d, p = cfg.hr_downsample, cfg.patch_size
    small = cv2.resize(gray_tile, (gray_tile.shape[1] // d, gray_tile.shape[0] // d), interpolation=cv2.INTER_AREA)
    for y in range(0, small.shape[0] - p + 1, p):
        for x in range(0, small.shape[1] - p + 1, p):
            yield y * d, x * d, small[y:y + p, x:x + p].copy()


def _keep(patch: np.ndarray, cfg: PretrainConfig) -> bool:
    return (tissue_fraction(patch, cfg.tissue_max_gray) >= cfg.min_tissue_fraction
            and is_sharp(patch, cfg.min_sharpness))


def extract_patches(path: Path, cfg: PretrainConfig, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Gray HR patches and their level-0 (y, x) origins, read tile by tile from level 0."""
    import tifffile
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        if not page.is_tiled or page.dtype != np.uint8 or page.samplesperpixel not in (1, 3):
            raise ValueError("expected an 8-bit tiled RGB or gray TIFF")
        if int(page.compression) != JPEG or int(page.planarconfig) != CONTIG:
            raise ValueError(f"unexpected compression {int(page.compression)} / planar config; expected JPEG tiles")
        th, tw = page.tilelength, page.tilewidth
        if max(th, tw) > MAX_TILE_SIDE or page.imagelength * page.imagewidth > MAX_IMAGE_PIXELS:
            raise ValueError(f"implausible geometry: tile {tw}x{th}, image {page.imagewidth}x{page.imagelength}")
        if th % cfg.hr_downsample or tw % cfg.hr_downsample or min(th, tw) // cfg.hr_downsample < cfg.patch_size:
            raise ValueError(f"tile {tw}x{th} cannot give {cfg.patch_size} px patches at /{cfg.hr_downsample}")
        height, width = page.imagelength, page.imagewidth
        cols = math.ceil(width / tw)
        full = [i for i in range(len(page.dataoffsets))
                if (i // cols + 1) * th <= height and (i % cols + 1) * tw <= width and page.databytecounts[i]]
        patches, coords = [], []
        for index in np.random.default_rng(seed).permutation(full):
            if len(patches) >= cfg.max_patches_per_slide:
                break
            tif.filehandle.seek(page.dataoffsets[index])
            data = tif.filehandle.read(page.databytecounts[index])
            segment, _, _ = page.decode(data, int(index), jpegtables=page.jpegtables, jpegheader=page.jpegheader)
            tile = segment[0]
            if tile.shape[:2] != (th, tw):
                raise ValueError(f"decoded tile {tile.shape[:2]} does not match the declared {th}x{tw}")
            gray = to_gray(tile) if tile.shape[-1] == 3 else tile[..., 0]
            y0, x0 = (int(index) // cols) * th, (int(index) % cols) * tw
            for dy, dx, patch in _tile_patches(gray, cfg):
                if len(patches) < cfg.max_patches_per_slide and _keep(patch, cfg):
                    patches.append(patch)
                    coords.append((y0 + dy, x0 + dx))
    shape = (0, cfg.patch_size, cfg.patch_size)
    return (np.stack(patches) if patches else np.zeros(shape, np.uint8)), np.array(coords, np.int32).reshape(-1, 2)


def parse_checksums(text: str) -> dict[str, str]:
    """{slide name: md5} from the publisher's ``checksums.md5`` (lines ``md5 *images/<name>.tif``)."""
    return {m.group(2): m.group(1) for m in map(CHECKSUM_LINE.match, text.splitlines()) if m}


class PublicSource:
    """The public CAMELYON17 bucket over HTTPS (no account needed)."""

    def __init__(self, cfg: PretrainConfig):
        self.cfg = cfg

    def checksums(self) -> dict[str, str]:
        from magnigan.weights import _open
        with _open(f"{self.cfg.source_url}/checksums.md5") as response:
            data = response.read(MAX_CHECKSUM_FILE_BYTES + 1)
        if len(data) > MAX_CHECKSUM_FILE_BYTES:
            raise ValueError(f"checksums.md5 is larger than {MAX_CHECKSUM_FILE_BYTES} bytes")
        return parse_checksums(data.decode("utf-8"))

    def fetch(self, name: str, dest: Path, cfg: PretrainConfig) -> Path:
        from magnigan.weights import _open
        written = 0
        with _open(f"{cfg.source_url}/images/{name}.tif") as response, open(dest, "wb") as handle:
            if not response.geturl().startswith("https://"):
                raise ValueError("download ended at a non-HTTPS URL")
            for block in iter(lambda: response.read(CHUNK_BYTES), b""):
                written += len(block)
                if written > cfg.max_slide_bytes:
                    raise ValueError(f"{name} exceeds max_slide_bytes ({cfg.max_slide_bytes})")
                handle.write(block)
        return dest


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def _slide_seed(cfg: PretrainConfig, slide: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{cfg.seed}:{slide}".encode()).digest()[:8], "big")


def _write_shards(out: Path, slide: str, patches: np.ndarray, coords: np.ndarray, per_shard: int) -> list[dict]:
    return [write_shard(out, slide, i // per_shard, patches[i:i + per_shard], coords[i:i + per_shard])
            for i in range(0, len(patches), per_shard)]


def _process_slide(slide: str, expected_md5: str, out: Path, tmp: Path, cfg: PretrainConfig, source,
                   manifest: ShardManifest) -> ShardManifest:
    dest = tmp / f"{slide}.tif"
    try:
        return _download_and_shard(slide, expected_md5, out, dest, cfg, source, manifest)
    except StorageBudgetError:
        raise
    except Exception as exc:   # one bad slide is recorded and skipped, never fatal (review M1)
        return manifest.with_rejected(slide, f"{type(exc).__name__}: {exc}"[:REASON_CHARS])
    finally:
        dest.unlink(missing_ok=True)   # one slide on disk at a time (GAN-FR59)


def _download_and_shard(slide: str, expected_md5: str, out: Path, dest: Path, cfg: PretrainConfig, source,
                        manifest: ShardManifest) -> ShardManifest:
    source.fetch(slide, dest, cfg)
    md5 = _md5(dest)
    if md5 != expected_md5:
        return manifest.with_rejected(slide, "md5 mismatch")
    budget = replace(cfg, max_patches_per_slide=min(cfg.max_patches_per_slide,
                                                    cfg.max_total_patches - manifest.total))
    patches, coords = extract_patches(dest, budget, _slide_seed(cfg, slide))
    entries = _write_shards(out, slide, patches, coords, cfg.patches_per_shard)
    return manifest.with_slide(slide, entries, {"md5": md5, "url": f"{cfg.source_url}/images/{slide}.tif",
                                                "patches": int(len(patches)),
                                                "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})


def _check_resume(manifest: ShardManifest, cfg: PretrainConfig) -> None:
    previous = manifest.provenance.get("config")
    if not previous or not manifest.shards:
        return
    changed = [key for key in DATA_FIELDS if previous.get(key) != getattr(cfg, key)]
    if changed:
        raise ShardError(f"existing shards were built with different {', '.join(changed)}; "
                         "use a new output folder instead of mixing patches")


def build_shards(cfg: PretrainConfig, out_dir: Path, source=None, retry_rejected: bool = False) -> ShardManifest:
    out = Path(out_dir)
    tmp = out / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    source = source or PublicSource(cfg)
    _check_resume(ShardManifest.load(out), cfg)
    manifest = ShardManifest.load(out).with_provenance(
        dataset="CAMELYON17 (CC0)", config=asdict(cfg),
        updated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    checksums = source.checksums()
    for slide in cfg.slides:
        if slide in manifest.slides_done or (slide in manifest.rejected and not retry_rejected):
            continue
        if manifest.total >= cfg.max_total_patches or manifest.total_bytes >= cfg.max_shard_bytes_total:
            break
        if shutil.disk_usage(out).free < cfg.min_free_bytes:
            raise StorageBudgetError(f"less than {cfg.min_free_bytes} bytes free in {out}; stopping before {slide}")
        if slide not in checksums:
            manifest = manifest.with_rejected(slide, "no published checksum")
        else:
            manifest = _process_slide(slide, checksums[slide], out, tmp, cfg, source, manifest)
        manifest.save(out)
        print(f"[pretrain] {slide}: total {manifest.total} patches", file=sys.stderr)
    manifest.save(out)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build CAMELYON17 pre-training shards (layer L1).")
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("out_dir", type=Path)
    build.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    build.add_argument("--retry-rejected", action="store_true", help="try previously rejected slides again")
    args = parser.parse_args(argv)
    manifest = build_shards(load_pretrain_config(args.config), args.out_dir, retry_rejected=args.retry_rejected)
    print(f"{manifest.total} patches in {len(manifest.shards)} shards from {len(manifest.slides_done)} slides; "
          f"rejected: {manifest.rejected or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
