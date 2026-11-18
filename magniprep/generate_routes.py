"""The Generate page's logic behind PRD §8 (GAN-FR41-49), kept free of HTTP like
object_routes.py: review_app.py only maps requests to these methods and a GenerateError to
its status.

The backend (PyTorch + magnigan) is loaded lazily on the first generate request
(GAN-FR49). Without it, or without any valid model card, every method raises 503 with
setup instructions, and nothing else in the app changes.

A generation is one FOV box: exactly (frame W / s) x (frame H / s) low-mag pixels (PRD §5.2),
clamped inside the input, upscaled to one camera frame. ``chain`` runs a x2 model twice for
a x4 transition (the intermediate image is kept, both steps recorded).
"""
import hashlib
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from magniprep.discovery import SUPPORTED_MAGNIFICATIONS, find_magnification_token
from magniprep.generate_import import ImportContext, import_upload
from magniprep.generate_jobs import JobBusyError, JobRunner
from magniprep.generate_store import (
    GRAY_INPUT,
    IMPORTS_GROUP,
    GeneratedStore,
    GenerateError,
    is_valid_id,
    render_download,
)
from magniprep.image_header import ImageTooLargeError, UnreadableImageError, read_dimensions
from magniprep.imaging import load_grayscale

DEFAULT_FRAME = (5120, 3840)        # (W, H) of one high-mag capture, PRD §5.2
DEFAULT_PREVIEW = 1600              # long side of preview.png
CHAIN_STEP = 2
INSTALL_HINT = ("Generation not installed: install requirements-gan.txt (PyTorch) in this environment and put "
                "a model folder (model_card.json + weights) under the models root, then restart the app. "
                "See plan/GAN_plan/osc_runbook.md section 8.")
IMAGE_KINDS = {"output": "output.tif", "preview": "preview.png", "bicubic": "bicubic.png", "input": "input.png",
               "intermediate": "intermediate.png"}


@dataclass(frozen=True)
class GenerateConfig:
    frame: tuple[int, int] = DEFAULT_FRAME
    preview_long_side: int = DEFAULT_PREVIEW

    def __post_init__(self) -> None:
        if len(self.frame) != 2 or min(self.frame) < 1 or self.preview_long_side < 1:
            raise ValueError("frame must be (W, H) > 0 and preview_long_side > 0")


def default_backend_loader(models_root: Path) -> Callable[[], object | None]:
    """Imports magnigan only when called; None when PyTorch/magnigan are not installed."""
    def load():
        try:
            from magnigan.backend import TorchBackend
        except ImportError:
            return None
        return TorchBackend(Path(models_root))
    return load


def _int(value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise GenerateError(400, f"{what} must be a whole number")
    return value


def path_magnification(path: str) -> int | None:
    """The magnification of an object image from its file name, else its nearest folder."""
    for part in reversed(PurePosixPath(path).parts):
        found = find_magnification_token(part)
        if found is not None:
            return found
    return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class GenerateService:
    def __init__(self, store: GeneratedStore, backend_loader: Callable[[], object | None],
                 resolve_object_image: Callable[[str, str], Path | None], trash_root: Path,
                 import_ctx: ImportContext, config: GenerateConfig = GenerateConfig(), jobs: JobRunner | None = None):
        self.store, self.trash_root, self.import_ctx, self.config = store, Path(trash_root), import_ctx, config
        self._loader, self._resolve = backend_loader, resolve_object_image
        self.jobs = jobs or JobRunner()
        self._backend, self._loaded, self._load_error = None, False, None
        self._load_lock = threading.Lock()

    # ---- availability (GAN-FR49) ----
    def _get_backend(self):
        """Loaded once, under a lock. Any failure (a broken PyTorch/CUDA install as much as a
        missing one) means "not installed", with the reason in the terminal (reviews C4/S4)."""
        with self._load_lock:
            if not self._loaded:
                try:
                    self._backend = self._loader()
                    if self._backend is not None:
                        self._backend.models()          # discover (and hash) once, here
                except Exception as exc:  # noqa: BLE001 - reported, never crashes the app
                    print(f"[generate] the generation backend could not be loaded: {exc!r}", file=sys.stderr)
                    self._backend, self._load_error = None, type(exc).__name__
                self._loaded = True
        return self._backend

    def installed(self) -> bool:
        backend = self._get_backend()
        return backend is not None and bool(backend.models())

    def require(self):
        """The backend, or GenerateError(503) with setup instructions (GAN-FR49)."""
        if not self.installed():
            if self._load_error:
                raise GenerateError(503, f"Generation could not be loaded ({self._load_error}; details in the "
                                         f"app's terminal). {INSTALL_HINT}")
            raise GenerateError(503, INSTALL_HINT)
        return self._backend

    def frame(self) -> list[int]:
        """(W, H) of one high-mag capture, so the page draws the same box the server checks."""
        return list(self.config.frame)

    def models(self) -> list[dict]:
        return self.require().models()

    # ---- import (GAN-FR41) ----
    def import_upload(self, filename, mag, stream, content_length) -> dict:
        self.require()
        return import_upload(self.store, self.import_ctx, filename or "", mag, stream, content_length)

    def list_imports(self) -> list[dict]:
        self.require()
        return self.store.list_imports()

    # ---- start (GAN-FR43-45) ----
    def _source(self, source) -> dict:
        if not isinstance(source, dict):
            raise GenerateError(400, "source must be {object, path} or {import_id}")
        keys = set(source)
        if keys == {"import_id"}:
            iid = source["import_id"]
            record = self.store.read_import(iid) if is_valid_id(iid, "i") else None
            if record is None:
                raise GenerateError(404, "no such imported image")
            path = self.store.import_dir(iid) / GRAY_INPUT
            return {"path": path, "object": None, "mag": record["mag"], "conversion": record.get("conversion"),
                    "input_sha256": record.get("sha256"), "record": {"import_id": iid}, "gray8_file": True}
        if keys == {"object", "path"} and all(isinstance(source[k], str) for k in keys):
            path = self._resolve(source["object"], source["path"])
            if path is None:
                raise GenerateError(404, "no such image in this object")
            return {"path": path, "object": source["object"], "mag": path_magnification(source["path"]),
                    "conversion": None, "input_sha256": None,
                    "record": {"object": source["object"], "path": source["path"]}, "gray8_file": False}
        raise GenerateError(400, "source must be {object, path} or {import_id}")

    def _plan(self, payload: dict, models: list[dict]) -> dict:
        from_mag, to_mag = _int(payload.get("from_mag"), "from_mag"), _int(payload.get("to_mag"), "to_mag")
        if from_mag not in SUPPORTED_MAGNIFICATIONS or to_mag not in SUPPORTED_MAGNIFICATIONS or to_mag <= from_mag:
            raise GenerateError(400, "from_mag and to_mag must be supported levels with to_mag > from_mag")
        if to_mag % from_mag or (to_mag // from_mag) not in (2, 4):
            raise GenerateError(400, "only x2 and x4 transitions are supported")
        ratio, mode = to_mag // from_mag, payload.get("mode", "direct")
        if mode not in ("direct", "chain"):
            raise GenerateError(400, "mode must be 'direct' or 'chain'")
        card = next((m for m in models if m["model_id"] == payload.get("model_id")), None)
        if card is None:
            raise GenerateError(400, "unknown model")
        transitions = [list(t) for t in card["transitions"]]
        if mode == "direct":
            hops = [[from_mag, to_mag]]
            if card["scale"] != ratio:
                raise GenerateError(400, f"{card['model_id']} is a x{card['scale']} model; this is a x{ratio} transition")
        else:
            if ratio != CHAIN_STEP ** 2 or card["scale"] != CHAIN_STEP:
                raise GenerateError(400, "chain mode runs a x2 model twice for a x4 transition")
            hops = [[from_mag, from_mag * CHAIN_STEP], [from_mag * CHAIN_STEP, to_mag]]
        if any(h not in transitions for h in hops):
            raise GenerateError(400, f"{card['model_id']} is not trained for {from_mag}x->{to_mag}x")
        box = payload.get("box")
        if not isinstance(box, dict):
            raise GenerateError(400, "box must be {x, y}")
        x, y = _int(box.get("x"), "box.x"), _int(box.get("y"), "box.y")
        w, h = self.config.frame[0] // ratio, self.config.frame[1] // ratio
        return {"from_mag": from_mag, "to_mag": to_mag, "ratio": ratio, "mode": mode, "card": card, "hops": hops,
                "box": {"x": x, "y": y, "w": w, "h": h}}

    def start(self, payload: dict) -> str:
        backend = self.require()
        if not isinstance(payload, dict):
            raise GenerateError(400, "expected a JSON object")
        plan = self._plan(payload, backend.models())
        source = self._source(payload.get("source"))
        if source["mag"] is None:
            raise GenerateError(400, "this image's magnification cannot be told from its name or folder")
        if source["mag"] != plan["from_mag"]:
            raise GenerateError(400, f"this image is {source['mag']}x, not {plan['from_mag']}x")
        try:
            width, height = read_dimensions(source["path"], self.import_ctx.config.max_upload_pixels)
        except (ImageTooLargeError, UnreadableImageError) as exc:
            raise GenerateError(415, f"the input image cannot be read: {exc}") from exc
        box = plan["box"]
        if width < box["w"] or height < box["h"]:
            raise GenerateError(400, f"the image ({width}x{height}) is smaller than one {box['w']}x{box['h']} field "
                                     "of view")
        if not (0 <= box["x"] <= width - box["w"] and 0 <= box["y"] <= height - box["h"]):
            raise GenerateError(400, f"the box must lie inside the image (x 0..{width - box['w']}, "
                                     f"y 0..{height - box['h']})")
        try:
            return self.jobs.start(lambda progress, cancelled: self._work(backend, plan, source, progress, cancelled))
        except JobBusyError as busy:
            raise GenerateError(409, str(busy), {"job_id": busy.job_id}) from busy

    def _work(self, backend, plan: dict, source: dict, progress, cancelled) -> str:
        with self.import_ctx.limiter.slot():
            if source["gray8_file"]:
                image = cv2.imread(str(source["path"]), cv2.IMREAD_UNCHANGED)
            else:
                try:
                    image = load_grayscale(source["path"])
                except ValueError as exc:
                    raise GenerateError(415, "this image is not 8-bit grayscale, so it cannot be used here; "
                                             "import a copy instead (it is converted with a warning)") from exc
        b = plan["box"]
        if image is None or image.ndim != 2 or image.shape[0] < b["y"] + b["h"] or image.shape[1] < b["x"] + b["w"]:
            raise GenerateError(400, "the image changed since the box was placed; reopen it")
        region = np.ascontiguousarray(image[b["y"]:b["y"] + b["h"], b["x"]:b["x"] + b["w"]])
        del image
        steps = len(plan["hops"])
        outs = backend.run(plan["card"]["model_id"], region, steps, progress, cancelled)
        if cancelled():
            raise RuntimeError("cancelled")
        output = outs[-1]
        bicubic = cv2.resize(region, (output.shape[1], output.shape[0]), interpolation=cv2.INTER_CUBIC)
        files = {"output.tif": output, "preview.png": self._preview(output), "bicubic.png": bicubic,
                 "input.png": region}
        if steps > 1:
            files["intermediate.png"] = outs[0]
        card = plan["card"]
        meta = {"model_id": card["model_id"], "weights_sha256": card.get("weights_sha256"),
                "git_commit": card.get("git_commit"), "layers": card.get("layers"), "fold": card.get("fold"),
                "from_mag": plan["from_mag"], "to_mag": plan["to_mag"], "mode": plan["mode"],
                "steps": [{"from_mag": a, "to_mag": z, "model_id": card["model_id"]} for a, z in plan["hops"]],
                "box": b, "source": source["record"], "conversion": source["conversion"],
                "input_sha256": source["input_sha256"] or _sha256(source["path"]),
                "output_size": [int(output.shape[1]), int(output.shape[0])]}
        return self.store.save_generation(source["object"], files, meta)

    def _preview(self, image: np.ndarray) -> np.ndarray:
        long_side = max(image.shape)
        if long_side <= self.config.preview_long_side:
            return image
        f = self.config.preview_long_side / long_side
        size = (max(1, round(image.shape[1] * f)), max(1, round(image.shape[0] * f)))
        return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    # ---- jobs ----
    def status(self, job_id) -> dict:
        self.require()
        found = self.jobs.status(job_id) if isinstance(job_id, str) else None
        if found is None:
            raise GenerateError(404, "no such job")
        return found

    def cancel(self, job_id) -> dict:
        self.require()
        if not isinstance(job_id, str) or not self.jobs.cancel(job_id):
            raise GenerateError(404, "no such job")
        return {"ok": True}

    # ---- history, views, downloads (GAN-FR46-47) ----
    def list_generations(self, group) -> list[dict]:
        self.require()
        if not isinstance(group, str) or not group:
            raise GenerateError(400, "object is required")
        return self.store.list_generations(None if group == IMPORTS_GROUP else group)

    def read_meta(self, gid) -> dict:
        self.require()
        try:
            meta = self.store.read_meta(gid)
        except ValueError as exc:
            raise GenerateError(500, "this generation's record is damaged; it can still be deleted") from exc
        if meta is None:
            raise GenerateError(404, "no such generation")
        return meta

    def image_path(self, item_id, kind) -> Path:
        self.require()
        if kind not in IMAGE_KINDS:
            raise GenerateError(400, f"kind must be one of {sorted(IMAGE_KINDS)}")
        if is_valid_id(item_id, "i"):
            folder = self.store.import_dir(item_id)
            if folder is None or kind != "input":
                raise GenerateError(404, "no such imported image")
            return folder / GRAY_INPUT
        folder = self.store.generation_dir(item_id)
        if folder is None or not (folder / IMAGE_KINDS[kind]).is_file():
            raise GenerateError(404, "no such generation image")
        return folder / IMAGE_KINDS[kind]

    def download(self, gid, fmt, clean) -> tuple[bytes, str]:
        meta = self.read_meta(gid)
        if fmt not in ("png", "tif"):
            raise GenerateError(400, "format must be png or tif")
        if clean not in ("0", "1"):
            raise GenerateError(400, "clean must be 0 or 1")
        with self.import_ctx.limiter.slot():
            output = cv2.imread(str(self.store.generation_dir(gid) / IMAGE_KINDS["output"]), cv2.IMREAD_UNCHANGED)
            if output is None:
                raise GenerateError(404, "the generated image is missing")
            return render_download(output, meta, fmt, clean == "1")

    def delete(self, item_id, now: datetime) -> dict:
        """Move a generation or an imported image to the trash (GAN-FR47; review S2)."""
        self.require()
        if is_valid_id(item_id, "i"):
            landed = self.store.delete_import(item_id, self.trash_root, now)
        else:
            landed = self.store.delete_generation(item_id, self.trash_root, now)
        if landed is None:
            raise GenerateError(404, "no such generation or imported image")
        return {"ok": True}
