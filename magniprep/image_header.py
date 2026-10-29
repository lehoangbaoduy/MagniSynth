"""Header-only image dimensions (upload_features_PRD UP-FR2, UP-FR13 step 2).

Pillow's `Image.open` parses only the header; pixel data is decoded lazily and
never touched here. That makes it the cheap way to show sizes on the object
page and, for uploads, to refuse a "decompression bomb" -- a small file whose
header claims billions of pixels -- before anything allocates memory for it.
Pillow raises its own DecompressionBombError for absurd sizes; that is
reported the same way as exceeding our own limit.
"""
import warnings
from pathlib import Path

from PIL import Image, UnidentifiedImageError

# Only the parsers for formats the project accepts (discovery.SUPPORTED_EXTENSIONS):
# every other Pillow decoder stays unreachable for hostile files.
ALLOWED_FORMATS = ("BMP", "TIFF", "JPEG", "PNG")


class UnreadableImageError(ValueError):
    """The file is missing or is not an image Pillow can identify."""


class ImageTooLargeError(ValueError):
    """The header claims more pixels than allowed."""


def read_dimensions(path: Path, max_pixels: int | None = None) -> tuple[int, int]:
    """(width, height) from the header alone."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path, formats=ALLOWED_FORMATS) as img:
                width, height = img.size
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageTooLargeError(f"image is too large to process: {exc}") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise UnreadableImageError(f"not a readable image: {Path(path).name}") from exc
    if max_pixels is not None and width * height > max_pixels:
        raise ImageTooLargeError(f"{width}x{height} is more than the {max_pixels:,}-pixel limit")
    return width, height
