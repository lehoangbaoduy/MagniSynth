"""The Generator the review app calls (GAN-NFR7): list installed models, run one on a region.

The app imports this module lazily (GAN-FR49); moving to a GPU host later means another class
with the same two methods, not an app rewrite:

* ``models()`` -> one dict per installed model whose card validates and whose weights match
  the card's SHA-256 (discovered once per backend; restart the app to pick up new models).
* ``run(model_id, region, steps, progress, cancelled)`` -> the output of every step
  (``steps`` = 2 is the "x2 twice" chain). ``progress(done, total)`` counts tiles over all
  steps, with the total known up front; ``cancelled()`` is polled before every tile and a True
  raises ``magnigan.infer.GenerationCancelled``.
"""
import os
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from magnigan.infer import upscale_image
from magnigan.model_card import ModelCardError, load_generator, read_model_card, verified_weights_bytes
from magnigan.tiling import TileConfig, tile_starts


def _public(card) -> dict:
    return {"model_id": card.model_id, "scale": card.scale, "transitions": card.transitions, "layers": card.layers,
            "metrics": card.metrics, "fast": card.fast, "fold": card.fold, "weights_sha256": card.weights_sha256,
            "git_commit": card.git_commit, "created_at": card.created_at}


def _tiles(height: int, width: int, cfg: TileConfig) -> int:
    return len(tile_starts(height, cfg.tile, cfg.overlap)) * len(tile_starts(width, cfg.tile, cfg.overlap))


class TorchBackend:
    def __init__(self, models_root: Path, tile: TileConfig = TileConfig(), device: torch.device | None = None):
        self.root, self.tile, self.device = Path(models_root), tile, device
        self._folders: dict[str, Path] | None = None
        self._cards: dict = {}
        self._nets: dict = {}
        self._lock = threading.Lock()
        if (device is None or device.type == "cpu") and not torch.cuda.is_available():
            torch.set_num_threads(max(1, os.cpu_count() or 1))     # GAN-FR48: all cores on CPU

    def _discover(self) -> None:
        with self._lock:
            if self._folders is not None:
                return
            folders = {}
            candidates = sorted(p for p in self.root.iterdir() if p.is_dir()) if self.root.is_dir() else []
            for folder in candidates:
                try:
                    card = read_model_card(folder)
                    verified_weights_bytes(folder, card)
                except ModelCardError as exc:
                    print(f"[generate] skipped model folder {folder.name}: {exc}", file=sys.stderr)
                    continue
                if card.model_id in folders:
                    print(f"[generate] skipped {folder.name}: duplicate model id {card.model_id}", file=sys.stderr)
                    continue
                folders[card.model_id], self._cards[card.model_id] = folder, card
            self._folders = folders

    def models(self) -> list[dict]:
        self._discover()
        return [_public(self._cards[m]) for m in sorted(self._folders)]

    def _net(self, model_id: str):
        self._discover()
        if model_id not in self._folders:
            raise KeyError(f"no installed model {model_id!r}")
        with self._lock:
            if model_id not in self._nets:
                self._nets[model_id] = load_generator(self._folders[model_id])
            return self._nets[model_id]

    def run(self, model_id: str, region: np.ndarray, steps: int, progress: Callable[[int, int], None],
            cancelled: Callable[[], bool]) -> list[np.ndarray]:
        net, card = self._net(model_id)
        if steps < 1:
            raise ValueError("steps must be >= 1")
        h, w = region.shape
        counts = [_tiles(h * card.scale ** k, w * card.scale ** k, self.tile) for k in range(steps)]
        total, offset = sum(counts), 0
        outs, image = [], region
        for count in counts:
            image = upscale_image(image, net, card.scale, self.tile,
                                  progress=lambda done, _t, base=offset: progress(base + done, total),
                                  cancelled=cancelled, device=self.device)
            outs.append(image)
            offset += count
        return outs
