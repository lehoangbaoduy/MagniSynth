"""Install a public Real-ESRGAN generator as a single-channel MagniGAN model (layer L0).

    python -m magnigan.l0 --list
    python -m magnigan.l0 realesrgan_x2plus models/ --cache gan_data/weights

Fetch (HTTPS, SHA-256 pinned) -> load with ``weights_only=True`` -> adapt RGB to gray
(``magnigan.weights``) -> save ``generator_ema.pt`` -> write a model card with layers
["L0"] and the source checkpoint's hash in its provenance (GAN-FR22, GAN-FR29, GAN-FR61).
The result is method 3 of GAN-FR30 and the starting point of every training run.
"""
import argparse
import hashlib
import shutil
import subprocess  # nosec B404
import sys
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import torch

from magnigan.config import BundleConfig
from magnigan.model_card import ModelCard, write_model_card
from magnigan.models import build_generator
from magnigan.weights import KNOWN_WEIGHTS, adapt_generator_rgb_state, fetch_weights, load_state_dict_bytes

DEFAULT_CACHE = Path("gan_data/weights")
UNKNOWN_COMMIT = "unknown"
REPO_ROOT = Path(__file__).resolve().parents[1]
GIT_TIMEOUT_S = 10


def current_git_commit() -> str:
    """Short commit of the MagniSynth checkout this code runs from (fixed argv, no shell)."""
    try:
        result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,  # nosec
                                check=False, timeout=GIT_TIMEOUT_S, cwd=REPO_ROOT)
    except (OSError, subprocess.TimeoutExpired):
        return UNKNOWN_COMMIT
    return result.stdout.strip() or UNKNOWN_COMMIT


def install_public_model(name: str, models_root: Path, cache_dir: Path = DEFAULT_CACHE,
                         opener: Callable[[str], bytes] | None = None, arch_override: dict | None = None,
                         git_commit: str | None = None) -> Path:
    """Return the new model folder ``models_root/l0-<name>``; refuses to overwrite one."""
    entry = KNOWN_WEIGHTS[name]
    if entry["kind"] != "generator":
        raise ValueError(f"{name} is a {entry['kind']} checkpoint, not a generator model")
    arch = dict(arch_override or entry["arch"])
    folder = Path(models_root) / f"l0-{name}"
    if folder.exists():
        raise FileExistsError(f"{folder} already exists")
    data = fetch_weights(name, cache_dir, opener=opener).read_bytes()   # hash and load the same bytes
    source_sha = hashlib.sha256(data).hexdigest()
    state = adapt_generator_rgb_state(load_state_dict_bytes(data),
                                      unshuffle=arch["name"] == "rrdbnet" and arch["scale"] == 2,
                                      upscale=arch["scale"] if arch["name"] == "srvgg" else None)
    net = build_generator(arch)
    net.load_state_dict(state)   # strict: every adapted tensor must fit the single-channel network
    work = folder.parent / f".{folder.name}.tmp-{uuid.uuid4().hex[:8]}"
    work.mkdir(parents=True)
    try:
        _write_model(work, folder.name, net, arch, name, source_sha, git_commit)
        work.rename(folder)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)   # never leave a half-installed model (review L2)
        raise
    return folder


def _write_model(work: Path, model_id: str, net: torch.nn.Module, arch: dict, name: str, source_sha: str,
                 git_commit: str | None) -> None:
    entry = KNOWN_WEIGHTS[name]
    weights = work / "generator_ema.pt"
    torch.save(net.state_dict(), weights)
    transitions = [[t.from_mag, t.to_mag] for t in BundleConfig().transitions_for_scale(arch["scale"])]
    card = ModelCard(
        model_id=model_id, arch=arch, scale=arch["scale"], transitions=transitions, layers=["L0"],
        fold="none", metrics={}, git_commit=git_commit or current_git_commit(), fast=arch["name"] == "srvgg",
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        provenance={"source": name, "source_url": entry["url"], "source_sha256": source_sha,
                    "adaptation": "rgb->gray: first conv summed over RGB, last conv BT.601 luma"},
    )
    write_model_card(work, card, weights)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install a public Real-ESRGAN generator as a gray L0 model.")
    parser.add_argument("name", nargs="?", choices=sorted(KNOWN_WEIGHTS))
    parser.add_argument("models_root", nargs="?", type=Path)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--list", action="store_true", help="list the known public checkpoints")
    args = parser.parse_args(argv)
    if args.list:
        for key, entry in sorted(KNOWN_WEIGHTS.items()):
            print(f"{key}\t{entry['kind']}\t{entry['url']}")
        return 0
    if not args.name or not args.models_root:
        parser.error("NAME and MODELS_ROOT are required (or --list)")
    folder = install_public_model(args.name, args.models_root, args.cache)
    print(f"installed {folder}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
