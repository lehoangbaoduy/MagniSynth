"""Public Real-ESRGAN weights (layer L0): safe fetch, safe load, RGB -> gray adaptation
(GAN-FR22; data_sources.md: BSD 3-Clause, Copyright (c) 2021 Xintao Wang).

Safety (master prompt): a ``.pth`` file is a pickle, and pickles from the internet are
code. Every load uses ``torch.load(..., weights_only=True)``. Downloads are HTTPS only,
including every redirect, and size-capped. They are pinned by SHA-256: the official
hashes are not published alongside the files, so the first download that is a
*loadable* checkpoint writes ``weights.lock.json`` next to it and every later use must
match it (trust on first use, recorded in provenance). Pass ``expected_sha256`` to pin
from another trusted copy instead. The lock guards against corruption and later
swaps; it cannot stop someone who can rewrite both the lock and the weights.

Adaptation: the gray model sees one channel where the RGB model saw three equal ones.
The first convolution is summed over the RGB input channels (respecting the x2 model's
pixel-unshuffle channel order), and the last one is combined with ITU-R BT.601 luma
weights, so the adapted model outputs exactly the luminance of the RGB model's output
on a gray image (the parity tests pin this).
"""
import hashlib
import io
import json
import os
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

import torch

LUMA = (0.299, 0.587, 0.114)
RGB = 3
LOCK_FILE = "weights.lock.json"
DOWNLOAD_TIMEOUT_S = 120
MAX_DOWNLOAD_BYTES = 512 * 1024 * 1024
_RELEASES = "https://github.com/xinntao/Real-ESRGAN/releases/download"

KNOWN_WEIGHTS = {
    "realesrgan_x2plus": {"url": f"{_RELEASES}/v0.2.1/RealESRGAN_x2plus.pth", "kind": "generator",
                          "arch": {"name": "rrdbnet", "scale": 2, "num_feat": 64, "num_block": 23, "num_grow_ch": 32}},
    "realesrgan_x4plus": {"url": f"{_RELEASES}/v0.1.0/RealESRGAN_x4plus.pth", "kind": "generator",
                          "arch": {"name": "rrdbnet", "scale": 4, "num_feat": 64, "num_block": 23, "num_grow_ch": 32}},
    "realesr_general_x4v3": {"url": f"{_RELEASES}/v0.2.5.0/realesr-general-x4v3.pth", "kind": "generator",
                             "arch": {"name": "srvgg", "scale": 4, "num_feat": 64, "num_conv": 32,
                                      "act_type": "prelu"}},
    "realesrgan_x2plus_netD": {"url": f"{_RELEASES}/v0.2.2.3/RealESRGAN_x2plus_netD.pth", "kind": "discriminator"},
    "realesrgan_x4plus_netD": {"url": f"{_RELEASES}/v0.2.2.3/RealESRGAN_x4plus_netD.pth", "kind": "discriminator"},
}


class WeightsIntegrityError(RuntimeError):
    """Downloaded or cached weights do not match the pinned SHA-256, or are not loadable."""


class HttpsOnlyRedirects(urllib.request.HTTPRedirectHandler):
    """Follow redirects only to HTTPS URLs (GitHub release assets redirect to a CDN)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise urllib.error.URLError(f"refusing a redirect to a non-HTTPS URL: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url: str):
    opener = urllib.request.build_opener(HttpsOnlyRedirects)
    return opener.open(url, timeout=DOWNLOAD_TIMEOUT_S)  # nosec B310


def _download(url: str) -> bytes:
    if not url.startswith("https://"):
        raise ValueError(f"refusing a non-HTTPS weights URL: {url}")
    with _open(url) as response:
        if not response.geturl().startswith("https://"):
            raise ValueError(f"download ended at a non-HTTPS URL: {response.geturl()}")
        data = response.read(MAX_DOWNLOAD_BYTES + 1)
    if len(data) > MAX_DOWNLOAD_BYTES:
        raise ValueError(f"{url} is larger than {MAX_DOWNLOAD_BYTES} bytes")
    return data


def _atomic_write(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _read_lock(cache_dir: Path) -> dict:
    lock = cache_dir / LOCK_FILE
    return json.loads(lock.read_text(encoding="utf-8")) if lock.is_file() else {}


def _pin(cache_dir: Path, name: str, url: str, sha: str) -> None:
    lock = {**_read_lock(cache_dir), name: {"url": url, "sha256": sha}}
    _atomic_write(cache_dir / LOCK_FILE, (json.dumps(lock, indent=2, sort_keys=True) + "\n").encode())


def _require_loadable(name: str, data: bytes) -> None:
    try:
        load_state_dict_bytes(data)
    except Exception as exc:   # any unpickling/format error means "not a checkpoint"
        raise WeightsIntegrityError(f"{name}: download is not a loadable checkpoint ({type(exc).__name__})") from exc


def _check(name: str, sha: str, pinned: str | None, expected: str | None) -> None:
    for wanted, what in ((expected, "expected"), (pinned, "pinned")):
        if wanted and sha != wanted:
            raise WeightsIntegrityError(f"{name}: sha256 {sha} does not match the {what} {wanted}")


def fetch_weights(name: str, cache_dir: Path, opener: Callable[[str], bytes] | None = None,
                  expected_sha256: str | None = None) -> Path:
    """Return the local path of a known weights file, downloading and pinning it if needed."""
    entry = KNOWN_WEIGHTS[name]
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / entry["url"].rsplit("/", 1)[1]
    lock_entry = _read_lock(cache_dir).get(name, {})
    if lock_entry and lock_entry.get("url") != entry["url"]:
        raise WeightsIntegrityError(f"{name}: lock was pinned for URL {lock_entry.get('url')}, "
                                    f"not {entry['url']}; remove the stale lock entry deliberately")
    pinned = lock_entry.get("sha256")
    if path.is_file():
        data = path.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        _check(name, sha, pinned, expected_sha256)
    else:
        data = (opener or _download)(entry["url"])
        sha = hashlib.sha256(data).hexdigest()
        _check(name, sha, pinned, expected_sha256)
    if not pinned:
        _require_loadable(name, data)      # never lock in an error page or a truncated file
    if not path.is_file():
        _atomic_write(path, data)
    if not pinned:
        _pin(cache_dir, name, entry["url"], sha)
    return path


def load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    """Load a checkpoint file (see ``load_state_dict_bytes``)."""
    return load_state_dict_bytes(Path(path).read_bytes())


def load_state_dict_bytes(data: bytes) -> dict[str, torch.Tensor]:
    """Load checkpoint bytes as plain tensors only (``weights_only=True``); unwraps the
    ``params_ema`` / ``params`` containers Real-ESRGAN uses. Loading from bytes lets callers
    hash exactly what they load (no re-read between check and load)."""
    obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    for wrapper in ("params_ema", "params"):
        if isinstance(obj, dict) and wrapper in obj:
            obj = obj[wrapper]
            break
    if not isinstance(obj, dict) or not all(isinstance(v, torch.Tensor) for v in obj.values()):
        raise ValueError("checkpoint is not a state dict of tensors")
    return dict(obj)


def _last_conv_key(state: dict) -> str:
    if "conv_last.weight" in state:
        return "conv_last"
    body = sorted((int(k.split(".")[1]) for k in state if k.startswith("body.") and k.endswith(".weight")
                   and state[k].dim() == 4))
    return f"body.{body[-1]}"


def _gray_input(weight: torch.Tensor, group: int) -> torch.Tensor:
    """(F, 3*group, k, k) with channel c*group+j -> (F, group, k, k), summed over c."""
    f, _, kh, kw = weight.shape
    return weight.reshape(f, RGB, group, kh, kw).sum(dim=1)


def _gray_output(weight: torch.Tensor, bias: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(3*group, F, k, k) with channel c*group+j -> (group, F, k, k), luma-weighted over c."""
    luma = torch.tensor(LUMA, dtype=weight.dtype).view(RGB, 1, 1, 1, 1)
    _, f, kh, kw = weight.shape
    new_weight = (weight.reshape(RGB, group, f, kh, kw) * luma).sum(dim=0)
    new_bias = (bias.reshape(RGB, group) * luma.view(RGB, 1)).sum(dim=0)
    return new_weight, new_bias


def adapt_generator_rgb_state(state: dict, unshuffle: bool, upscale: int | None = None) -> dict:
    """Return a new single-channel state dict. ``unshuffle``: the RRDBNet x2 pixel-unshuffle
    input (4 channels per colour). ``upscale``: SRVGGNetCompact's pixel-shuffle factor."""
    first = "conv_first" if "conv_first.weight" in state else "body.0"
    last = _last_conv_key(state)
    in_group = 4 if unshuffle else 1
    out_group = (upscale or 1) ** 2 if last != "conv_last" else 1
    weight, bias = _gray_output(state[f"{last}.weight"], state[f"{last}.bias"], out_group)
    return {**state,
            f"{first}.weight": _gray_input(state[f"{first}.weight"], in_group),
            f"{last}.weight": weight, f"{last}.bias": bias}


def adapt_discriminator_rgb_state(state: dict) -> dict:
    """Return a new single-channel discriminator state dict (first conv summed over RGB)."""
    return {**state, "conv0.weight": state["conv0.weight"].sum(dim=1, keepdim=True)}
