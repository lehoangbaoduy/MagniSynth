"""Stand-alone imports for the Generate page (GAN-FR41 (b)): the upload stack's streaming,
length, header and decode limits, then **conversion with a warning** instead of refusal.

* RGB/RGBA -> luminance (``cv2.cvtColor`` BGR->GRAY, ITU-R BT.601); alpha is dropped.
* 16-bit -> linear rescale of the image's own min-max range to 0-255.
* Anything else (float, 32-bit, two channels, multi-page) -> 415, as uploads do.

The original file is kept unchanged; the converted copy is what the model sees, and the
conversion is recorded in ``input.json`` and in every generation made from it.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
import tifffile

from magniprep.decode_limiter import DecodeBusyError, DecodeLimiter
from magniprep.discovery import SUPPORTED_MAGNIFICATIONS, find_magnification_token
from magniprep.generate_store import GeneratedStore, GenerateError
from magniprep.image_header import ImageTooLargeError, UnreadableImageError, read_dimensions
from magniprep.object_names import validate_file_name
from magniprep.upload_config import UploadConfig
from magniprep.uploads import INCOMING_DIR, SpaceGuard, UploadError, check_length, receive

# a generation needs a higher level to aim at, so the top level cannot be an input
INPUT_MAGNIFICATIONS = tuple(m for m in SUPPORTED_MAGNIFICATIONS if m < max(SUPPORTED_MAGNIFICATIONS))
UINT16_MAX = 65535
WARNINGS = {
    "rgb->gray": "Converted from RGB to grayscale: the model was trained on grayscale images.",
    "rgba->gray": "Converted from RGBA to grayscale (transparency dropped): the model was trained on grayscale images.",
    "16-bit->8-bit": "Converted from 16-bit to 8-bit by stretching this image's own range: the model was trained "
                     "on 8-bit images.",
}


@dataclass(frozen=True)
class ImportContext:
    config: UploadConfig
    limiter: DecodeLimiter
    cache_root: Path
    space: SpaceGuard


def to_gray8(image: np.ndarray) -> tuple[np.ndarray, str | None]:
    """(8-bit gray image, conversion label or None). Raises GenerateError(415) for other formats."""
    steps = []
    if image.ndim == 3 and image.shape[2] in (3, 4) and image.dtype in (np.uint8, np.uint16):
        code = cv2.COLOR_BGR2GRAY if image.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
        steps.append("rgb->gray" if image.shape[2] == 3 else "rgba->gray")
        image = cv2.cvtColor(image, code)
    if image.ndim != 2:
        raise GenerateError(415, "only grayscale, RGB or RGBA images can be imported")
    if image.dtype == np.uint16:
        steps.append("16-bit->8-bit")
        low, high = int(image.min()), int(image.max())
        if high == low:
            image = np.zeros(image.shape, np.uint8)
        else:
            scaled = (image.astype(np.float32) - low) * (255.0 / (high - low))
            image = np.clip(np.rint(scaled), 0, 255).astype(np.uint8)
    elif image.dtype != np.uint8:
        raise GenerateError(415, "only 8-bit or 16-bit images can be imported; nothing was converted")
    return image, (",".join(steps) or None)


def warning_for(conversion: str | None) -> str | None:
    if not conversion:
        return None
    return " ".join(WARNINGS[step] for step in conversion.split(","))


def _parse_mag(mag, filename: str) -> int:
    if mag is None or mag == "":
        found = find_magnification_token(filename)
        if found is None:
            raise GenerateError(400, "say which magnification this image was taken at (no 5x/10x/20x in its name)")
        value = found
    else:
        text = str(mag).strip()
        if not (text.isascii() and text.isdigit()):
            raise GenerateError(400, "magnification must be a whole number")
        value = int(text)
    if value not in INPUT_MAGNIFICATIONS:
        raise GenerateError(400, f"input magnification must be one of {list(INPUT_MAGNIFICATIONS)}")
    return value


def _decode_gray8(path: Path, config: UploadConfig, limiter: DecodeLimiter) -> tuple[np.ndarray, str | None]:
    """Header limit, then page count, decode and conversion all inside one decode slot: a 16-bit
    RGBA conversion allocates as much as the decode itself (security review S1/S5)."""
    try:
        read_dimensions(path, config.max_upload_pixels)
    except ImageTooLargeError as exc:
        raise GenerateError(413, str(exc)) from exc
    except UnreadableImageError as exc:
        raise GenerateError(415, "not a readable BMP, TIFF, JPEG or PNG image") from exc
    with limiter.slot():
        try:
            with tifffile.TiffFile(path) as tif:      # cv2 would silently read only page 1
                if len(tif.pages) > 1:
                    raise GenerateError(415, "multi-page TIFF files cannot be imported; export one page")
        except GenerateError:
            raise
        except Exception:  # noqa: BLE001 - not a TIFF at all: OpenCV decides below
            pass
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise GenerateError(415, "the image could not be decoded")
        return to_gray8(image)


def import_upload(store: GeneratedStore, ctx: ImportContext, filename: str, mag, stream: BinaryIO,
                  content_length) -> dict:
    """Receive, check, convert and store one stand-alone image. Raises GenerateError."""
    try:
        validate_file_name(filename, ctx.config.max_file_name_length)
    except ValueError as exc:
        raise GenerateError(400, str(exc)) from exc
    magnification = _parse_mag(mag, filename)
    try:
        length = check_length(None if content_length is None else str(content_length), ctx.config)
        incoming_dir = Path(ctx.cache_root) / INCOMING_DIR
        incoming_dir.mkdir(parents=True, exist_ok=True)
        with ctx.space.reserve(incoming_dir, length):
            incoming = receive(stream, length, incoming_dir, ctx.config.upload_min_rate_bytes_per_second)
            try:
                gray, conversion = _decode_gray8(incoming.path, ctx.config, ctx.limiter)
                iid = store.save_import(incoming.path, Path(filename).suffix, gray,
                                        {"mag": magnification, "conversion": conversion, "original_name": filename,
                                         "sha256": incoming.sha256, "size_bytes": incoming.size_bytes})
            finally:
                incoming.path.unlink(missing_ok=True)
    except UploadError as exc:
        raise GenerateError(exc.status, str(exc)) from exc
    except DecodeBusyError as exc:
        raise GenerateError(503, str(exc)) from exc
    return {"import_id": iid, "width": int(gray.shape[1]), "height": int(gray.shape[0]), "mag": magnification,
            "conversion": conversion, "warning": warning_for(conversion)}
