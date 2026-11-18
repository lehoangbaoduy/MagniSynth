"""Training checkpoints (GAN-FR26, edge cases E11, E12).

``ckpt-<step>.pt`` holds tensors and plain Python values only (state dicts, step, config,
RNG state as a tensor), so it loads with ``weights_only=True``. Each file is written to a
temporary name and renamed, then a ``.sha256`` sidecar is written; a checkpoint without a
matching sidecar is incomplete or corrupted and is skipped, so ``latest_valid`` always
returns the newest checkpoint that is whole. Only the newest ``keep`` are kept.
"""
import hashlib
import io
import os
import re
import tempfile
from pathlib import Path

import torch

PATTERN = re.compile(r"^ckpt-(\d{8})\.pt$")
SIDECAR = ".sha256"


def _atomic(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def save_checkpoint(run_dir: Path, step: int, payload: dict, keep: int) -> Path:
    buffer = io.BytesIO()
    torch.save({**payload, "step": step}, buffer)
    data = buffer.getvalue()
    path = Path(run_dir) / f"ckpt-{step:08d}.pt"
    _atomic(path, data)
    _atomic(path.with_name(path.name + SIDECAR), hashlib.sha256(data).hexdigest().encode())
    for old in _checkpoints(run_dir)[:-keep]:
        old.unlink(missing_ok=True)
        old.with_name(old.name + SIDECAR).unlink(missing_ok=True)
    return path


def _checkpoints(run_dir: Path) -> list[Path]:
    return sorted(p for p in Path(run_dir).glob("ckpt-*.pt") if PATTERN.match(p.name))


def load_checkpoint(path: Path) -> dict:
    data = Path(path).read_bytes()
    sidecar = path.with_name(path.name + SIDECAR)
    if not sidecar.is_file() or sidecar.read_text().strip() != hashlib.sha256(data).hexdigest():
        raise ValueError(f"{path.name}: missing or mismatched sha256 sidecar")
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def latest_valid(run_dir: Path) -> tuple[int, dict] | None:
    """(step, payload) of the newest whole checkpoint, or None."""
    for path in reversed(_checkpoints(run_dir)):
        try:
            payload = load_checkpoint(path)
        except Exception as exc:   # corrupted or partial: fall back to the previous one (E12)
            print(f"[checkpoint] skipping {path.name}: {type(exc).__name__}: {exc}")
            continue
        return int(payload["step"]), payload
    return None
