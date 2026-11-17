"""Model cards: what a trained generator is, how it was made, and a hash of its weights
(GAN-FR29, edge case E10).

The review app lists and loads only models whose card is valid AND whose weights file
matches the card's SHA-256 -- checked *before* anything is unpickled, so a swapped or
corrupted file is never loaded. Every card declares its output synthetic.
"""
import hashlib
import json
import os
import re
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from magnigan.models import build_generator
from magnigan.weights import load_state_dict_bytes

CARD_FILE = "model_card.json"
DEFAULT_WEIGHTS_FILE = "generator_ema.pt"
INTENDED_USE = "research; generated images are synthetic and must never be presented as real captures"
MODEL_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
KNOWN_ARCHS = ("rrdbnet", "srvgg")
CARD_FORMAT_VERSION = 1
CARD_MODE = 0o644


class ModelCardError(ValueError):
    """A card is missing, malformed, or does not match its weights."""


@dataclass(frozen=True)
class ModelCard:
    model_id: str
    arch: dict
    scale: int
    transitions: list
    layers: list
    fold: str
    metrics: dict
    git_commit: str
    fast: bool = False
    weights_file: str = DEFAULT_WEIGHTS_FILE
    weights_sha256: str = ""
    intended_use: str = INTENDED_USE
    synthetic: bool = True
    created_at: str = ""
    provenance: dict = field(default_factory=dict)
    format_version: int = CARD_FORMAT_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.arch, dict):
            raise ValueError("arch must be an object")
        if not isinstance(self.model_id, str) or not MODEL_ID_PATTERN.fullmatch(self.model_id):
            raise ValueError(f"invalid model_id {self.model_id!r}")
        if self.arch.get("scale") != self.scale:
            raise ValueError(f"card scale {self.scale} does not match arch scale {self.arch.get('scale')}")
        if self.arch.get("name") not in KNOWN_ARCHS:
            raise ValueError(f"unknown generator architecture {self.arch.get('name')!r}")
        if self.synthetic is not True:
            raise ValueError("a model card must declare its output synthetic")

    def to_dict(self) -> dict:
        return asdict(self)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_model_card(folder: Path, card: ModelCard, weights_path: Path) -> ModelCard:
    """Write ``folder/model_card.json`` for weights inside ``folder``; returns the card as written."""
    folder, weights_path = Path(folder).resolve(), Path(weights_path).resolve()
    if weights_path.parent != folder:
        raise ModelCardError("the weights file must sit directly in the model folder")
    written = ModelCard(**{**card.to_dict(), "weights_file": weights_path.name,
                           "weights_sha256": _sha256(weights_path)})
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=f".{CARD_FILE}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(written.to_dict(), indent=2, sort_keys=True) + "\n")
        os.chmod(tmp, CARD_MODE)
        os.replace(tmp, folder / CARD_FILE)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return written


def read_model_card(folder: Path) -> ModelCard:
    path = Path(folder) / CARD_FILE
    if not path.is_file():
        raise ModelCardError("no model_card.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return ModelCard(**data)
    except (json.JSONDecodeError, TypeError, ValueError, AttributeError, OSError) as exc:
        raise ModelCardError(f"invalid model card: {exc}") from exc


def verified_weights_bytes(folder: Path, card: ModelCard) -> bytes:
    """The card's weights, read once and checked against its hash; the caller loads exactly
    these bytes, so the file cannot be swapped between check and load (review M4)."""
    root = Path(folder).resolve()
    path = (root / card.weights_file).resolve()
    if path.parent != root:
        raise ModelCardError("weights file is outside the model folder")
    if not path.is_file():
        raise ModelCardError(f"weights file {card.weights_file} is missing")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ModelCardError(f"weights file is unreadable: {exc}") from exc
    if hashlib.sha256(data).hexdigest() != card.weights_sha256:
        raise ModelCardError("weights sha256 does not match the model card")
    return data


def discover_models(models_root: Path) -> tuple[list[ModelCard], list[dict]]:
    """Valid models (sorted by id) and the skipped ones with reasons (also printed to stderr)."""
    cards, skipped = [], []
    root = Path(models_root)
    folders = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    for folder in folders:
        try:
            card = read_model_card(folder)
            verified_weights_bytes(folder, card)
            cards.append(card)
        except ModelCardError as exc:
            skipped.append({"model": folder.name, "reason": str(exc)})
            print(f"[models] skipped {folder.name}: {exc}", file=sys.stderr)
    return sorted(cards, key=lambda c: c.model_id), skipped


def load_generator(folder: Path) -> tuple[torch.nn.Module, ModelCard]:
    """Build the card's generator and load its verified weights (hash checked first)."""
    card = read_model_card(folder)
    data = verified_weights_bytes(folder, card)
    net = build_generator(card.arch)
    net.load_state_dict(load_state_dict_bytes(data))
    return net.eval(), card
