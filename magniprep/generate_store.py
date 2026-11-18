"""The generated store (GAN-FR40, GAN-FR47, PRD §9): generations and imported inputs, kept in
their own tree **outside the data root** so discovery can never mistake a generated "20x"
image for a real capture (GAN-NFR1).

    <generated_root>/o-<quoted object name>/<generation id>/{output.tif, preview.png, bicubic.png,
                                                           input.png, [intermediate.png], meta.json}
    <generated_root>/_imports/<generation id>/...          generations made from imported files
    <generated_root>/_inputs/<import id>/{input.<ext>, input_gray8.png, input.json}

Object folders are prefixed (``o-``) and percent-quoted, so no object name can reach another
group, the store root, or anything outside it. Ids are random and strictly shaped; a lookup
only ever accepts a well-formed id that resolves to a real folder inside the store (no
symlinks). Every write lands in a hidden temp folder first and is renamed into place, so a
reader never sees a half-written generation. Every ``meta.json`` says ``"synthetic": true``.
"""
import io
import json
import os
import re
import secrets
import shutil
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
import tifffile
from PIL import Image, PngImagePlugin

from magniprep.object_trash import move_to_trash

IMPORTS_GROUP = "_imports"          # the group label of generations made from an imported file
_IMPORTS_DIR = "_imports"
_INPUTS_DIR = "_inputs"
_TMP_DIR = ".tmp"
_OBJECT_PREFIX = "o-"
_ID_HEX = 20
_ID_RE = re.compile(rf"^[gi][0-9a-f]{{{_ID_HEX}}}$")
META = "meta.json"
IMPORT_RECORD = "input.json"
GRAY_INPUT = "input_gray8.png"
DOWNLOAD_FORMATS = ("png", "tif")
LABEL_BAND_FRACTION = 24            # label band height = image height / this (at least 14 px)
MIN_LABEL_BAND = 14
TRASH_PREFIX = "generated:"
MARKED_FILES = {"output.tif", "preview.png", "intermediate.png"}   # generated pixels: marked inside the file
STALE_TMP_SECONDS = 24 * 3600


class GenerateError(ValueError):
    """A refusal the client should see, with its HTTP status (and optional extra JSON)."""

    public = True           # its message is meant for the page (generate_jobs shows it as is)

    def __init__(self, status: int, message: str, extra: dict | None = None):
        super().__init__(message)
        self.status, self.extra = status, extra


def new_id(prefix: str) -> str:
    if prefix not in ("g", "i"):
        raise ValueError("prefix must be 'g' (generation) or 'i' (import)")
    return prefix + secrets.token_hex(_ID_HEX // 2)


def is_valid_id(value, prefix: str) -> bool:
    return isinstance(value, str) and bool(_ID_RE.fullmatch(value)) and value[0] == prefix


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _write_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"could not write {path.name}")


class GeneratedStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self._sweep_stale_tmp()

    def _sweep_stale_tmp(self) -> None:
        """Half-written items left by a crash (never visible: they were never renamed in)."""
        tmp = self.root / _TMP_DIR
        if not tmp.is_dir() or tmp.is_symlink():
            return
        now = datetime.now(timezone.utc).timestamp()
        for child in tmp.iterdir():
            try:
                if now - child.lstat().st_mtime > STALE_TMP_SECONDS:
                    shutil.rmtree(child) if child.is_dir() and not child.is_symlink() else child.unlink()
            except OSError:
                continue

    # ---- layout ----
    def _group_dir(self, object_name: str | None) -> Path:
        if object_name is None:
            return self.root / _IMPORTS_DIR
        return self.root / (_OBJECT_PREFIX + quote(object_name, safe=""))

    def _inside(self, folder: Path) -> Path | None:
        if folder.is_symlink() or not folder.is_dir():
            return None
        resolved = folder.resolve()
        return resolved if resolved.is_relative_to(self.root.resolve()) else None

    def _groups(self) -> list[Path]:
        if not self.root.is_dir():
            return []
        return [p for p in self.root.iterdir() if p.name not in (_INPUTS_DIR, _TMP_DIR) and self._inside(p)]

    def generation_dir(self, gid) -> Path | None:
        if not is_valid_id(gid, "g"):
            return None
        for group in self._groups():
            found = self._inside(group / gid)
            if found is not None:
                return found
        return None

    def import_dir(self, iid) -> Path | None:
        if not is_valid_id(iid, "i"):
            return None
        inputs = self.root / _INPUTS_DIR
        return self._inside(inputs / iid) if self._inside(inputs) else None

    # ---- writes (temp folder, then one rename) ----
    def _stage(self, item_id: str) -> Path:
        tmp = self.root / _TMP_DIR / item_id
        tmp.mkdir(parents=True)
        return tmp

    def _commit(self, tmp: Path, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.rename(tmp, dest)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise

    def save_generation(self, object_name: str | None, files: dict, meta: dict) -> str:
        """`files`: name -> uint8 array (written by extension) or bytes. Returns the new id."""
        gid = new_id("g")
        record = {**meta, "id": gid, "group": IMPORTS_GROUP if object_name is None else object_name,
                  "object": object_name, "created_at": _now(), "synthetic": True}
        tmp = self._stage(gid)
        try:
            for name, content in files.items():
                if Path(name).name != name or name == META:
                    raise ValueError(f"bad generation file name {name!r}")
                if isinstance(content, bytes):
                    (tmp / name).write_bytes(content)
                elif name in MARKED_FILES:      # review C8: the file itself says it is synthetic
                    (tmp / name).write_bytes(encode_marked(content, Path(name).suffix[1:], _description(record)))
                else:
                    _write_image(tmp / name, content)
            (tmp / META).write_text(json.dumps(record, indent=1), encoding="utf-8")
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        self._commit(tmp, self._group_dir(object_name) / gid)
        return gid

    def save_import(self, original: Path, ext: str, gray: np.ndarray, record: dict) -> str:
        """Keep the uploaded file unchanged as input<ext> beside the 8-bit gray copy the model sees."""
        ext = ext.lower()
        if not re.fullmatch(r"\.[a-z]{2,4}", ext):
            raise ValueError(f"bad extension {ext!r}")
        iid = new_id("i")
        tmp = self._stage(iid)
        try:
            shutil.copyfile(original, tmp / f"input{ext}")
            _write_image(tmp / GRAY_INPUT, gray)
            full = {**record, "import_id": iid, "width": int(gray.shape[1]), "height": int(gray.shape[0]),
                    "original_file": f"input{ext}", "created_at": _now()}
            (tmp / IMPORT_RECORD).write_text(json.dumps(full, indent=1), encoding="utf-8")
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        self._commit(tmp, self.root / _INPUTS_DIR / iid)
        return iid

    # ---- reads ----
    def read_meta(self, gid) -> dict | None:
        """None if there is no such generation; ValueError if its record is damaged."""
        folder = self.generation_dir(gid)
        if folder is None:
            return None
        try:
            return json.loads((folder / META).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"generation {gid} has a damaged record") from exc

    def read_import(self, iid) -> dict | None:
        folder = self.import_dir(iid)
        return json.loads((folder / IMPORT_RECORD).read_text(encoding="utf-8")) if folder else None

    def _records(self, folder: Path, prefix: str, file_name: str) -> list[dict]:
        if self._inside(folder) is None:
            return []
        out = []
        for child in folder.iterdir():
            if is_valid_id(child.name, prefix) and self._inside(child) and (child / file_name).is_file():
                try:
                    out.append(json.loads((child / file_name).read_text(encoding="utf-8")))
                except (OSError, json.JSONDecodeError):
                    continue        # a damaged record is skipped, not fatal for the list
        id_key = "id" if prefix == "g" else "import_id"
        return sorted(out, key=lambda r: (str(r.get("created_at", "")), str(r.get(id_key, ""))), reverse=True)

    def list_generations(self, object_name: str | None) -> list[dict]:
        return self._records(self._group_dir(object_name), "g", META)

    def list_imports(self) -> list[dict]:
        return self._records(self.root / _INPUTS_DIR, "i", IMPORT_RECORD)

    def delete_generation(self, gid, trash_root: Path, now: datetime) -> Path | None:
        """Move a generation to the trash (GAN-FR47); None if there is no such generation."""
        folder = self.generation_dir(gid)
        if folder is None:
            return None
        try:
            group = self.read_meta(gid).get("group", "unknown")
        except ValueError:
            group = "unknown"           # a damaged record must still be removable
        return move_to_trash(trash_root, f"{TRASH_PREFIX}{group}", folder, None, now)

    def delete_import(self, iid, trash_root: Path, now: datetime) -> Path | None:
        folder = self.import_dir(iid)
        if folder is None:
            return None
        return move_to_trash(trash_root, f"{TRASH_PREFIX}{IMPORTS_GROUP}-inputs", folder, None, now)


# ---- downloads (GAN-FR47) ----

def burn_label(image: np.ndarray, text: str) -> np.ndarray:
    """A copy with `text` in white on a black band along the bottom-left (ASCII only)."""
    out = image.copy()
    h, w = out.shape[:2]
    band = max(MIN_LABEL_BAND, h // LABEL_BAND_FRACTION)
    font, thickness = cv2.FONT_HERSHEY_SIMPLEX, max(1, band // 14)
    scale = band / 30.0
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    pad = max(2, band // 6)
    cv2.rectangle(out, (0, h - band), (min(w - 1, tw + 2 * pad), h - 1), 0, thickness=-1)
    cv2.putText(out, text, (pad, h - (band - th) // 2 - 1), font, scale, 255, thickness, cv2.LINE_AA)
    return out


def _description(meta: dict) -> str:
    return ("SYNTHETIC IMAGE (synthetic=true): generated by MagniGAN, not a real microscope capture. "
            f"model={meta.get('model_id')}; weights_sha256={meta.get('weights_sha256')}; "
            f"git_commit={meta.get('git_commit')}; generation={meta.get('id')}; "
            f"{meta.get('from_mag')}x->{meta.get('to_mag')}x; mode={meta.get('mode')}")


def _safe_part(text: str, limit: int = 60) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(text)).strip("-.")[:limit] or "x"


def encode_marked(image: np.ndarray, fmt: str, description: str) -> bytes:
    """PNG (tEXt Description) or TIFF (ImageDescription) bytes carrying `description`."""
    buffer = io.BytesIO()
    if fmt == "png":
        info = PngImagePlugin.PngInfo()
        info.add_text("Description", description)
        info.add_text("Software", "MagniSynth magnigan")
        Image.fromarray(np.ascontiguousarray(image), mode="L").save(buffer, format="PNG", pnginfo=info)
    elif fmt == "tif":
        tifffile.imwrite(buffer, np.ascontiguousarray(image), description=description, software="MagniSynth magnigan",
                         metadata=None)
    else:
        raise ValueError(f"format must be one of {DOWNLOAD_FORMATS}")
    return buffer.getvalue()


def render_download(output: np.ndarray, meta: dict, fmt: str, clean: bool) -> tuple[bytes, str]:
    """(file bytes, file name). Labelled by default; `clean` only drops the burned-in label --
    the synthetic metadata is always embedded."""
    if fmt not in DOWNLOAD_FORMATS:
        raise ValueError(f"format must be one of {DOWNLOAD_FORMATS}")
    image = output if clean else burn_label(output, f"GAN-generated - {meta.get('model_id')}")
    data = encode_marked(image, fmt, _description(meta))
    name = (f"GAN_{_safe_part(meta.get('group', ''))}_{_safe_part(meta.get('model_id', ''))}_"
            f"{_safe_part(meta.get('id', ''))}{'' if clean else '_labelled'}.{fmt}")
    return data, name
