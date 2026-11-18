"""Local review app: thin HTTP layer over magniprep.review_store (spec
MAGNI-DOM-006).

Not unit-tested with exhaustive HTTP-plumbing assertions -- the real
logic lives in review_store.py, which has full TDD coverage. This
module's own risk is almost entirely about correctly wiring store calls
to HTTP verbs/paths; tests/test_review_app.py's single smoke test (bind
on port 0, round-trip /api/queue and /api/review) is enough to catch a
mismatch there.

Security posture (this module is what actually touches the network):
- Binds to 127.0.0.1 by default -- a single local operator's tool, never
  intended to be reachable from another machine. `_request_allowed` also
  refuses any request whose Host/Origin isn't this server itself, closing
  the one way another origin's page could otherwise reach it (DNS
  rebinding / cross-site POST) even though it's loopback-only.
- Every served image is looked up server-side from a ReviewItem by
  pair_key (a sha256 hash the client cannot forge into an arbitrary
  path), and the resolved path is additionally checked to stay inside
  output_root/input_root before being opened, as defense in depth
  (`_safe_resolve`) -- EXCEPT for the three routes whose entire purpose is
  choosing a folder from anywhere on disk: `/api/browse` (unconfined
  directory listing, so "Choose folder" can navigate there), `/api/inspect-path`
  (inspecting a client-supplied absolute path), and the matching branch of
  `/api/run`. Those are intentionally unconfined (spec MAGNI-DOM-008
  follow-up: "not hardcoded" to one pre-configured root -- the same Browse
  panel as the in-root one, just not confined to it) -- safe only because
  Host/Origin already limits who can call them to this server's own page,
  i.e. the operator's own browser on the operator's own machine, which
  already has direct filesystem access. Do not add a containment check here
  without removing that carve-out's whole reason for existing.
- The page renders reviewer notes via `textContent`, never `innerHTML`,
  so a note containing HTML/script content displays as plain text rather
  than executing. The unconfined `/api/browse` carve-out above additionally
  depends on this for the Browse panel specifically: a folder name is now
  attacker-plantable filesystem content (an extracted archive, a mounted
  share) once browsing isn't confined to input_root, not just operator-owned
  content -- review_ui_setup.py's rendering of entry/breadcrumb names must
  keep using `textContent`, never `innerHTML`, or this carve-out stops being safe.
- POST bodies are capped at MAX_BODY_BYTES before being read at all.
"""
import json
import math
import os
import sys
import threading
from dataclasses import asdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2

from magniprep.chaining import ChainConfig
from magniprep.config import PipelineConfig
from magniprep.folder_browser import (
    browse_any, browse_within, inspect_absolute_folder, inspect_folder, relative_object_name,
)
from magniprep.generate_import import ImportContext
from magniprep.generate_routes import GenerateConfig, GenerateService, default_backend_loader
from magniprep.generate_store import GenerateError, GeneratedStore
from magniprep.hosted import (
    GENERATE_PATHS, HOSTED_DISABLED_PATHS, HOSTED_RESPONSE_HEADERS, HostedConfig, actor_from_headers, build_hosted_config,
    LOOPBACK_BIND_HOSTS, host_is_allowed, hosted_run_violation, origin_is_allowed, require_safe_bind,
)
from magniprep.login_page import LOGIN_HTML
from magniprep.passphrase_gate import (
    MAX_NAME_LENGTH, clean_identity, client_key, expired_session_cookie, session_cookie, session_token,
)
from magniprep.object_paths import load_registry, sample_root
from magniprep.pipeline import run_sample
from magniprep.registration import RegistrationConfig
from magniprep.decode_limiter import DecodeBusyError, DecodeLimiter
from magniprep.file_lock import LockTimeoutError, output_write_lock
from magniprep.maintenance import run_maintenance, start_maintenance
from magniprep.object_actions import (
    ActionContext, ObjectActionError, create_object, delete_image, delete_object, set_excluded, upload_image,
)
from magniprep.rate_limit import WriteBudget
from magniprep.uploads import SpaceGuard
from magniprep.image_header import ImageTooLargeError, UnreadableImageError, read_dimensions
from magniprep.object_routes import annotate_browse_states, object_view, raw_image_path
from magniprep.object_state import ObjectNotFoundError, object_status
from magniprep.review_ui_generate import GENERATE_CSS, GENERATE_HTML, GENERATE_JS
from magniprep.review_ui_object import OBJECT_CSS, OBJECT_HTML, OBJECT_JS
from magniprep.review_ui_setup import SETUP_CSS, SETUP_HTML, SETUP_JS
from magniprep.thumbnails import get_thumbnail
from magniprep.upload_config import UploadConfig, ensure_outside_data_root
from magniprep.run_manager import InvalidSelectionError, RunBusyError, RunManager
from magniprep.review_actions import (
    AnchorRequest, ManualAnchorRequest, ManualPlacementRequest, apply_manual_anchor, preview_manual_anchor, reprocess_flagged_pairs,
)
from magniprep.review_store import (
    DEFAULT_ACTOR,
    RESET_DECISION,
    ReviewItem,
    load_review_queue,
    read_decision_history,
    read_latest_decisions,
    reset_all_reviews,
    save_review,
)

DISPLAY_WIDTH = 700
MIN_REQUEST_WIDTH = 64
MAX_REQUEST_WIDTH = 8192
MAX_BODY_BYTES = 10_000
PASSPHRASE_ENV_VAR = "MAGNIPREP_PASSPHRASE"  # hosted passphrase mode reads the secret from here
JPEG_PARAMS = [cv2.IMWRITE_JPEG_QUALITY, 88]
WRITE_LOCK_WAIT_SECONDS = 10
# Every connection's socket times out after this long without data (headers included), so a
# client stalling mid-request cannot hold a server thread forever (security review UP-3).
REQUEST_TIMEOUT_SECONDS = 60
UPLOAD_LOG_NAME = "upload_log.jsonl"
# JSON mutation routes of the upload feature (upload_features_PRD §8); /api/upload streams separately.
OBJECT_ROUTES = frozenset({"/api/object/create", "/api/object/delete", "/api/object/delete-image", "/api/object/exclude"})


def _item_to_json_dict(item: ReviewItem) -> dict:
    return {
        "pair_key": item.pair_key,
        "sample": item.sample,
        "low_mag": item.low_mag,
        "high_mag": item.high_mag,
        "high_image": item.high_image,
        "low_image": item.low_image,
        "crop_box": asdict(item.crop_box) if item.crop_box is not None else None,
        "confidence": item.confidence,
        "status": item.status,
        "reason": item.reason,
        "run_id": item.run_id,
        "output_crop_path": item.output_crop_path,
        "intended_box": asdict(item.intended_box) if item.intended_box is not None else None,
        "layout_x": item.layout_x,
        "layout_y": item.layout_y,
        "layout_agreeing_tiles": item.layout_agreeing_tiles,
        "out_of_frame_overhang_x": item.out_of_frame_overhang_x,
        "out_of_frame_overhang_y": item.out_of_frame_overhang_y,
        "sift_agreement": item.sift_agreement,
        "sift_dx": item.sift_dx,
        "sift_dy": item.sift_dy,
        "sift_inliers": item.sift_inliers,
    }


def _manifest_record_to_json_dict(record) -> dict:
    return {
        "sample": record.sample, "low_mag": record.low_mag, "high_mag": record.high_mag,
        "low_image": record.low_image, "high_image": record.high_image,
        "status": record.status, "registration_method": record.registration_method,
        "crop_box": asdict(record.crop_box) if record.crop_box is not None else None,
        "confidence": record.confidence, "reason": record.reason,
        "output_crop_path": record.output_crop_path, "run_id": record.run_id,
    }


def _decision_to_json_dict(decision) -> dict:
    return {
        "pair_key": decision.pair_key,
        "decision": decision.decision,
        "notes": decision.notes,
        "reviewed_at": decision.reviewed_at,
        "reviewed_confidence": decision.reviewed_confidence,
        "reviewed_run_id": decision.reviewed_run_id,
        # "human" (a browser click) vs "claude-code" (the reprocess
        # convergence policy's auto manual_needed mark) -- exposed so
        # Phase 7 sign-off can tell which decisions were the stakeholder's
        # own without reading review_decisions.jsonl directly.
        "actor": decision.actor,
    }


def _resize_for_display(img, target_width: int = DISPLAY_WIDTH):
    h, w = img.shape[:2]
    if w == target_width:
        return img
    scale = target_width / w
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(img, (target_width, max(1, round(h * scale))), interpolation=interp)


def _safe_resolve_relative(base: Path, relative: str) -> Path | None:
    """For a path that is genuinely relative TO base -- an item's
    high_image, which is always sample-relative to input_root. Joins then
    confirms the resolved result stays inside base. Defense in depth:
    every caller here only ever passes a path taken from a ReviewItem the
    server itself computed from trusted manifest data, never a raw
    client-supplied path."""
    base = base.resolve()
    candidate = (base / relative).resolve()
    if not candidate.is_relative_to(base):
        return None
    return candidate


def _safe_resolve_contained(base: Path, path_str: str) -> Path | None:
    """For a path that is already complete in its own right -- an item's
    output_crop_path, which pipeline.py writes relative to whatever cwd
    the batch run itself used (pair_output_dir(output_root, ...) is never
    resolved to absolute), NOT relative to output_root. Joining it onto
    output_root here would double-prefix it and always 404. Resolved
    independently (respecting the same process cwd pipeline.py used),
    then checked to land inside base."""
    base = base.resolve()
    candidate = Path(path_str).resolve()
    if not candidate.is_relative_to(base):
        return None
    return candidate


def _run_id(prefix: str) -> str:
    return f"{prefix}-{datetime.now(timezone.utc).isoformat()}"


def make_handler(
    output_root: Path, input_root: Path, decisions_path: Path,
    config: PipelineConfig | None = None,
    registration_config: RegistrationConfig | None = None,
    chain_config: ChainConfig | None = None,
    run_manager: RunManager | None = None,
    hosted: HostedConfig | None = None,
    upload_config: UploadConfig | None = None,
    cache_root: Path | None = None,
    decode_limiter: DecodeLimiter | None = None,
    trash_root: Path | None = None,
    space_guard: SpaceGuard | None = None,
    generate_service: GenerateService | None = None,
    generated_root: Path | None = None,
    models_root: Path | None = None,
    generate_backend_loader=None,
    generate_frame: tuple[int, int] | None = None,
):
    output_root = Path(output_root)
    input_root = Path(input_root)
    decisions_path = Path(decisions_path)
    upload_config = upload_config or UploadConfig()
    cache_root = Path(cache_root) if cache_root is not None else output_root.parent / "cache"
    trash_root = Path(trash_root) if trash_root is not None else output_root.parent / "trash"
    decode_limiter = decode_limiter or DecodeLimiter(
        upload_config.max_concurrent_decodes, upload_config.decode_wait_seconds,
    )
    audit_path = decisions_path.parent / UPLOAD_LOG_NAME
    run_manager = run_manager or RunManager(
        input_root, output_root, decisions_path.parent / "backups", config, registration_config, chain_config,
        analyse_new_images=hosted is None,
    )
    # Read from run_manager (its own single source of truth), not
    # independently recomputed here -- a caller passing in a run_manager
    # built with a different backup_root convention would otherwise make
    # this handler's "already registered externally" checks silently read a
    # different file than the one run_manager.start() actually writes to.
    registry_path = run_manager.registry_path
    # Object mutations always act on the data root itself (never a registry
    # object outside it) and refuse objects the current analysis run is using.
    action_ctx = ActionContext(
        input_root=input_root, output_root=output_root, trash_root=trash_root, cache_root=cache_root,
        audit_path=audit_path, config=upload_config, limiter=decode_limiter,
        space=space_guard or SpaceGuard(upload_config.storage_reserve_bytes,
                                        max_in_flight=upload_config.max_concurrent_uploads),
        is_busy=lambda name: run_manager.is_busy(name),
        # Hosted guests get a per-client hourly budget; the local operator is unlimited.
        budget=(WriteBudget(upload_config.max_changes_per_hour, upload_config.max_upload_bytes_per_hour)
                if hosted is not None else None),
    )
    # Same defaults magniprep.cli's own batch entrypoint uses when no
    # explicit flags are passed -- reprocessing a pair should use the same
    # tunables the original run would have, absent any project mechanism
    # (out of scope here, YAGNI) for recalling which flags a specific past
    # run actually used.
    def resolve_object_image(name: str, path: str) -> Path | None:
        """An object's own listed image (same confinement as /images/raw), for the Generate page."""
        root = input_root
        if hosted is None:
            try:
                root = sample_root(input_root, name, registry_path)
            except ValueError:
                root = input_root
        return raw_image_path(root, output_root, name, path)

    if generate_service is None:
        # GAN-FR40/49: the store sits beside output/ (outside the data root, checked in run_server);
        # magnigan/PyTorch are imported only when a generate route is first used.
        generate_service = GenerateService(
            store=GeneratedStore(Path(generated_root) if generated_root else output_root.parent / "generated"),
            backend_loader=generate_backend_loader or default_backend_loader(
                Path(models_root) if models_root else output_root.parent / "models"),
            resolve_object_image=resolve_object_image, trash_root=trash_root,
            import_ctx=ImportContext(config=upload_config, limiter=decode_limiter, cache_root=cache_root,
                                     space=action_ctx.space),
            config=GenerateConfig(frame=tuple(generate_frame)) if generate_frame else GenerateConfig(),
        )

    config = config or PipelineConfig()
    registration_config = registration_config or RegistrationConfig()
    chain_config = chain_config or ChainConfig()
    # patch_manifest_record (and save_review's append) are plain
    # read-then-write file operations with no locking of their own, and
    # ThreadingHTTPServer runs every connection on its own thread -- one
    # shared lock around each write-handling POST route serializes every
    # write this app makes, so two requests touching the same manifest.json
    # (e.g. a manual anchor and a reprocess on the same sample) can never
    # interleave and silently lose one write. A single lock (not
    # per-pair-dir) is a deliberate simplification: this is a local
    # single-operator tool, not a throughput-sensitive service.
    write_lock = threading.Lock()

    gate = hosted.gate if hosted is not None else None

    class ReviewHandler(BaseHTTPRequestHandler):
        timeout = REQUEST_TIMEOUT_SECONDS

        def _rate_key(self) -> str | None:
            """Who a hosted write budget is charged to: the client address (guest names are
            self-declared). None locally, which is never limited."""
            if hosted is None:
                return None
            return client_key(self.headers, self.client_address[0], gate.client_ip_header if gate else None)

        def end_headers(self) -> None:
            if hosted is not None:
                for name, value in HOSTED_RESPONSE_HEADERS:
                    self.send_header(name, value)
            super().end_headers()

        def log_message(self, format, *args):
            pass  # single local operator -- the default stderr access log is just noise

        def _queue_with_decisions(self, sample: str | None = None) -> list[dict]:
            items = [i for i in load_review_queue(output_root) if sample is None or i.sample == sample]
            latest = read_latest_decisions(decisions_path)
            out = []
            for item in items:
                d = _item_to_json_dict(item)
                decision = latest.get(item.pair_key)
                d["decision"] = decision.decision if decision else None
                d["notes"] = decision.notes if decision else None
                d["reviewed_at"] = decision.reviewed_at if decision else None
                d["actor"] = decision.actor if decision else None
                out.append(d)
            return out

        def _find_item(self, pair_key: str | None) -> ReviewItem | None:
            if not pair_key:
                return None
            for item in load_review_queue(output_root):
                if item.pair_key == pair_key:
                    return item
            return None

        def _item_input_root(self, item: ReviewItem) -> Path:
            """`item.low_image`/`item.high_image` are relative to the root the
            sample was actually discovered under (pipeline.run_sample writes
            them from `discovered.relative_path`), which is `input_root`
            itself unless the sample was chosen via the native folder picker
            from elsewhere on disk -- the same root run_manager/reprocess use
            (magniprep.object_paths.sample_root), so images and manual
            anchors resolve the exact folder the operator actually picked."""
            return sample_root(input_root, item.sample, registry_path)

        def _send_json(self, payload, status: int = 200, extra_headers: dict[str, str] | None = None) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for name, value in (extra_headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _send_login_page(self) -> None:
            body = LOGIN_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _serve_index(self) -> None:
            body = _INDEX_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _requested_width(self, query: dict) -> int | None | str:
            """Width the client asked for: DISPLAY_WIDTH by default, None for
            native resolution (`full=1`, used by the modal viewer), or the
            string "bad" for an unusable `width`."""
            if query.get("full", [""])[0] == "1":
                return None
            raw = query.get("width", [None])[0]
            if raw is None:
                return DISPLAY_WIDTH
            try:
                width = int(raw)
            except ValueError:
                return "bad"
            return width if MIN_REQUEST_WIDTH <= width <= MAX_REQUEST_WIDTH else "bad"

        def _serve_resolved_image(self, resolved: Path | None, query: dict | None = None) -> None:
            width = self._requested_width(query or {})
            if width == "bad":
                self.send_error(400, "width must be an integer between %d and %d" % (MIN_REQUEST_WIDTH, MAX_REQUEST_WIDTH))
                return
            if resolved is None or not resolved.is_file():
                self.send_error(404)
                return
            try:
                # The limiter caps how MANY decodes run, not how big one is: refuse an
                # absurd header before allocating anything for it.
                read_dimensions(resolved, upload_config.max_upload_pixels)
            except ImageTooLargeError:
                self.send_error(413, "image is too large to display")
                return
            except UnreadableImageError:
                self.send_error(404)
                return
            try:
                # UP-NFR2: decode, resize AND encode inside the slot, so the full-size array
                # is gone before the (possibly slow) socket write starts.
                with decode_limiter.slot():
                    body = self._encode_jpeg(resolved, width)
            except DecodeBusyError as busy:
                self._send_busy(busy)
                return
            if body is None:
                self.send_error(404)
                return
            self._send_jpeg_bytes(body)

        def _encode_jpeg(self, path: Path, width: int | None) -> bytes | None:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                return None
            ok, buf = cv2.imencode(".jpg", img if width is None else _resize_for_display(img, width), JPEG_PARAMS)
            return buf.tobytes() if ok else None

        def _send_jpeg_bytes(self, body: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-cache")  # a manual anchor rewrites a crop in place
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_busy(self, busy: DecodeBusyError) -> None:
            body = json.dumps({"error": str(busy)}).encode("utf-8")
            self.send_response(503)
            self.send_header("Retry-After", str(busy.retry_after_seconds))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _object_root(self, name: str) -> Path:
            """Hosted visitors only ever see the data root; locally an object
            chosen from elsewhere on disk resolves through the registry."""
            if hosted is not None:
                return input_root
            try:
                return sample_root(input_root, name, registry_path)
            except ValueError:  # e.g. a name that resolves to the data root itself
                return input_root  # object_status then refuses it as not found

        def _handle_object(self, query: dict) -> None:
            name = query.get("name", [""])[0]
            try:
                view = object_view(self._object_root(name), output_root, name, audit_path)
            except ObjectNotFoundError:
                self._send_json({"error": f"no object named {name!r}"}, 404)
                return
            self._send_json(view)

        def _handle_raw_image(self, query: dict) -> None:
            name, path = query.get("object", [""])[0], query.get("path", [""])[0]
            # Raw images come only as the cached thumbnail (the default) or the full image:
            # arbitrary widths would be an uncached full decode per request (security review UP-2).
            width = self._requested_width(query) if "width" in query or "full" in query else None
            if width is None and query.get("full", [""])[0] != "1":
                width = upload_config.thumbnail_long_side
            if width == "bad":
                self.send_error(400, "width must be an integer between %d and %d" % (MIN_REQUEST_WIDTH, MAX_REQUEST_WIDTH))
                return
            if width is not None and width > upload_config.thumbnail_long_side:
                self.send_error(400, "raw images are served as a thumbnail (width <= %d) or full=1"
                                % upload_config.thumbnail_long_side)
                return
            resolved = raw_image_path(self._object_root(name), output_root, name, path)
            if resolved is None or width is None:
                self._serve_resolved_image(resolved, query)
                return
            try:
                data = get_thumbnail(cache_root, resolved, upload_config.thumbnail_long_side,
                                     upload_config.thumbnail_jpeg_quality, decode_limiter,
                                     max_pixels=upload_config.max_upload_pixels)
            except DecodeBusyError as busy:
                self._send_busy(busy)
                return
            except ImageTooLargeError:
                self.send_error(413, "image is too large to display")
                return
            except (ValueError, OSError):
                self.send_error(404)
                return
            self._send_jpeg_bytes(data)

        def _request_allowed(self, check_origin: bool = False) -> bool:
            """DNS-rebinding guard: only answer requests addressed to this
            local server (Host), and for writes only from its own page (Origin)."""
            port = self.server.server_port
            names = {"127.0.0.1", "localhost", "[::1]", str(self.server.server_address[0])}
            allowed = {f"{n}:{port}" for n in names}
            host = self.headers.get("Host", "")
            if host not in allowed and not (hosted and host_is_allowed(host, hosted)):
                self.send_error(403, "unexpected Host header")
                return False
            origin = self.headers.get("Origin")
            if check_origin and origin is not None:
                local_origin = origin in {f"http://{h}" for h in allowed}
                if not local_origin and not (hosted and origin_is_allowed(origin, hosted)):
                    self.send_error(403, "cross-origin request refused")
                    return False
            return True

        def _route_disabled(self, path: str) -> bool:
            """Hosted mode switches off the unconfined and destructive routes."""
            if hosted is not None and path in HOSTED_DISABLED_PATHS:
                self.send_error(403, "disabled in hosted mode")
                return True
            return False

        def _write_actor(self) -> str | None:
            """Who a write is attributed to; None means refuse it (hosted mode, no identity)."""
            if hosted is None:
                return DEFAULT_ACTOR
            if gate is not None:
                name = self._gate_user()
                if name is None:
                    self.send_error(401, "sign in required")
                    return None
                return f"guest:{name}"  # self-declared, so never presented as a verified identity
            actor = actor_from_headers(self.headers, hosted)
            if actor is None:
                self.send_error(401, "reviewer identity header missing")
            return actor

        def _gate_user(self) -> str | None:
            """The self-declared name of the signed-in visitor, or None."""
            return gate.sessions.lookup(session_token(self.headers.get("Cookie")))

        def _gate_refuses(self, path: str) -> bool:
            """Passphrase gate: True (response already sent) when this request has no
            valid session. The sign-in page stands in for the app at "/"."""
            if gate is None or self._gate_user() is not None:
                return False
            if self.command == "GET" and path == "/":
                self._send_login_page()
            else:
                self._send_json({"error": "sign in required"}, 401, {"Cache-Control": "no-store"})
            return True

        def _handle_login(self) -> None:
            payload = self._read_json_body()
            if payload is None:
                return
            key = client_key(self.headers, self.client_address[0], gate.client_ip_header)
            wait = gate.limiter.retry_after(key)
            if wait:
                self._send_json(
                    {"error": "too many attempts", "retry_after": wait}, 429,
                    {"Retry-After": str(wait), "Cache-Control": "no-store"},
                )
                return
            name = clean_identity(payload.get("name"), MAX_NAME_LENGTH)
            if name is None:
                self._send_json({"error": "a name is required"}, 400, {"Cache-Control": "no-store"})
                return
            if not gate.verifier.verify(payload.get("passphrase")):
                gate.limiter.record_failure(key)
                self._send_json({"error": "wrong passphrase"}, 401, {"Cache-Control": "no-store"})
                return
            gate.limiter.record_success(key)
            token = gate.sessions.create(name)
            self._send_json(
                {"ok": True}, 200,
                {"Set-Cookie": session_cookie(token, int(gate.sessions.ttl_seconds)), "Cache-Control": "no-store"},
            )

        def _handle_logout(self) -> None:
            if self._read_json_body() is None:
                return
            gate.sessions.revoke(session_token(self.headers.get("Cookie")))
            self._send_json({"ok": True}, 200, {"Set-Cookie": expired_session_cookie(), "Cache-Control": "no-store"})

        def do_GET(self) -> None:
            if not self._request_allowed():
                return
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            if self._route_disabled(parsed.path):
                return
            if self._gate_refuses(parsed.path):
                return
            if parsed.path == "/":
                self._serve_index()
            elif parsed.path == "/api/queue":
                self._send_json(self._queue_with_decisions(query.get("sample", [None])[0]))
            elif parsed.path == "/api/browse":
                self._handle_browse(query)
            elif parsed.path == "/api/object":
                self._handle_object(query)
            elif parsed.path == "/images/raw":
                self._handle_raw_image(query)
            elif parsed.path == "/api/inspect":
                self._handle_inspect(query)
            elif parsed.path == "/api/run/status":
                self._send_json(run_manager.status())
            elif parsed.path == "/api/session":
                session = {
                    "objects": run_manager.session_objects(),
                    "run": run_manager.status(),
                    "input_root": input_root.name,
                    "hosted": hosted is not None,
                    "gated": gate is not None,
                }
                if gate is not None:
                    session["user"] = self._gate_user()
                self._send_json(session)
            elif parsed.path == "/api/history":
                pair_key = query.get("pair_key", [None])[0]
                history = read_decision_history(decisions_path, pair_key=pair_key)
                self._send_json([_decision_to_json_dict(h) for h in history])
            elif parsed.path == "/images/crop":
                item = self._find_item(query.get("key", [None])[0])
                resolved = (
                    _safe_resolve_contained(output_root, item.output_crop_path)
                    if item and item.output_crop_path else None
                )
                self._serve_resolved_image(resolved, query)
            elif parsed.path == "/images/high":
                item = self._find_item(query.get("key", [None])[0])
                resolved = _safe_resolve_relative(self._item_input_root(item), item.high_image) if item else None
                self._serve_resolved_image(resolved, query)
            elif parsed.path in GENERATE_PATHS:
                self._handle_generate_get(parsed.path, query)
            elif parsed.path == "/images/low":
                item = self._find_item(query.get("key", [None])[0])
                resolved = (
                    _safe_resolve_relative(self._item_input_root(item), item.low_image)
                    if item and item.low_image else None
                )
                self._serve_resolved_image(resolved, query)
            else:
                self.send_error(404)

        def _handle_browse(self, query: dict) -> None:
            raw_path = query.get("path", [""])[0]
            try:
                if hosted is not None:
                    listing = browse_within(input_root, raw_path, run_manager.processed_names())
                else:
                    listing = browse_any(
                        input_root, raw_path, run_manager.processed_names(), load_registry(registry_path),
                    )
            except ValueError as exc:
                self._send_json({"error": str(exc)}, 400)
                return
            self._send_json(annotate_browse_states(listing, input_root, output_root))

        def _with_new_count(self, report: dict) -> dict:
            """An analysed object with new images is analysed again (incrementally,
            UP-FR25) locally, so the confirm screen must not call it "reused"."""
            if report.get("already_processed") and not report.get("external"):
                try:
                    report["new_count"] = object_status(input_root, output_root, report["name"]).new_count
                except (ValueError, OSError):
                    report["new_count"] = 0
            return report

        def _handle_inspect(self, query: dict) -> None:
            rel = query.get("path", [None])[0]
            if not rel:
                self._send_json({"error": "path is required"}, 400)
                return
            try:
                report = inspect_folder(input_root, rel, run_manager.processed_names())
            except ValueError as exc:
                self._send_json({"error": str(exc)}, 400)
                return
            self._send_json(self._with_new_count(report))

        def _handle_inspect_path(self) -> None:
            payload = self._read_json_body()
            if payload is None:
                return
            raw_path = payload.get("path")
            if not isinstance(raw_path, str) or not raw_path:
                self._send_json({"error": "path is required"}, 400)
                return
            try:
                if hosted is not None:
                    name = relative_object_name(input_root, raw_path)
                    report = inspect_folder(input_root, name, run_manager.processed_names())
                else:
                    report = inspect_absolute_folder(
                        input_root, raw_path, run_manager.processed_names(), load_registry(registry_path),
                    )
            except ValueError as exc:
                self._send_json({"error": str(exc)}, 400)
                return
            self._send_json(self._with_new_count(report))

        def _handle_run(self) -> None:
            payload = self._read_json_body()
            if payload is None:
                return
            objects, rerun = payload.get("objects"), payload.get("rerun", [])
            if not all(isinstance(v, list) and all(isinstance(x, str) for x in v) for v in (objects, rerun)):
                self._send_json({"error": "objects and rerun must be lists of folder paths"}, 400)
                return
            if hosted is not None:
                refusal = hosted_run_violation(input_root, run_manager.processed_names(), objects, rerun)
                if refusal is not None:
                    self._send_json({"error": refusal}, 400)
                    return
                # Normalise to root-relative names so nothing client-shaped reaches the run.
                objects = [relative_object_name(input_root, raw) for raw in objects]
            try:
                # Under the write lock, so an upload/delete/exclude that checked "not busy"
                # can never interleave with this object becoming queued (UP-FR27).
                with output_write_lock(output_root, timeout=WRITE_LOCK_WAIT_SECONDS):
                    self._send_json(run_manager.start(objects, rerun))
            except LockTimeoutError:
                self._send_json({"error": "another change is in progress; try again in a moment"}, 503,
                                {"Retry-After": str(int(WRITE_LOCK_WAIT_SECONDS))})
            except InvalidSelectionError as exc:
                self._send_json({"error": str(exc), "reports": exc.reports}, 400)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, 400)
            except RunBusyError as exc:
                self._send_json({"error": str(exc)}, 409)

        def _read_json_body(self) -> dict | None:
            """Shared by every POST route: enforces application/json (closes
            a cross-origin blind-write path -- a plain HTML form with
            enctype="text/plain" skips CORS preflight and cannot set this
            header), a sane Content-Length, and a JSON object body. Sends
            the error response itself and returns None on any failure, so
            callers just need to check for None."""
            content_type = self.headers.get("Content-Type", "")
            if not content_type.startswith("application/json"):
                self.send_error(400, "Content-Type must be application/json")
                return None
            try:
                length = int(self.headers.get("Content-Length", 0) or 0)
            except ValueError:
                self.send_error(400, "invalid Content-Length header")
                return None
            if length <= 0 or length > MAX_BODY_BYTES:
                self.send_error(400, "invalid request body")
                return None
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                self.send_error(400, "malformed request body")
                return None
            if not isinstance(payload, dict):
                self.send_error(400, "request body must be a JSON object")
                return None
            return payload

        def _handle_review(self) -> None:
            actor = self._write_actor()
            if actor is None:
                return
            payload = self._read_json_body()
            if payload is None:
                return
            try:
                pair_key = payload["pair_key"]
                decision = payload["decision"]
                notes = payload.get("notes")
            except (KeyError, TypeError):
                self.send_error(400, "malformed request body")
                return
            item = self._find_item(pair_key)
            if item is None:
                self.send_error(404, "unknown pair_key")
                return
            if decision == RESET_DECISION:
                self.send_error(400, "use /api/reset to reset reviews")
                return
            try:
                record = save_review(decisions_path, item, decision, notes=notes, actor=actor)
            except ValueError as e:
                self.send_error(400, str(e))
                return
            self._send_json(_decision_to_json_dict(record))

        def _read_anchor_request(self) -> tuple[str, AnchorRequest] | None:
            """Shared by the anchor apply and preview routes. Accepts either
            two clicks (low/high) or a dragged tile origin (`x_min`/`y_min`).
            Sends the error response itself and returns None on any failure."""
            payload = self._read_json_body()
            if payload is None:
                return None
            try:
                if "x_min" in payload or "y_min" in payload:
                    request: AnchorRequest = ManualPlacementRequest(
                        x_min=float(payload["x_min"]), y_min=float(payload["y_min"]),
                    )
                else:
                    request = ManualAnchorRequest(
                        low_click_x=float(payload["low_click_x"]),
                        low_click_y=float(payload["low_click_y"]),
                        low_display_width=float(payload["low_display_width"]),
                        low_display_height=float(payload["low_display_height"]),
                        high_click_x=float(payload["high_click_x"]),
                        high_click_y=float(payload["high_click_y"]),
                        high_display_width=float(payload["high_display_width"]),
                        high_display_height=float(payload["high_display_height"]),
                    )
                # json.loads and float() both accept NaN/Infinity, which
                # would otherwise blow up deep in the box math.
                if not all(math.isfinite(v) for v in vars(request).values()):
                    raise ValueError("non-finite coordinate")
                return payload["pair_key"], request
            except (KeyError, TypeError, ValueError):
                self.send_error(400, "malformed request body")
                return None

        def _handle_manual_anchor_preview(self) -> None:
            parsed_request = self._read_anchor_request()
            if parsed_request is None:
                return
            pair_key, request = parsed_request
            item = self._find_item(pair_key)
            if item is None:
                self.send_error(404, "unknown pair_key")
                return
            try:
                with decode_limiter.slot():  # loads two full captures (UP-NFR2)
                    preview = preview_manual_anchor(item, request, self._item_input_root(item))
            except DecodeBusyError as busy:
                self._send_busy(busy)
                return
            except (ValueError, OSError, OverflowError) as e:
                self.send_error(400, str(e))
                return
            self._send_json({
                "in_bounds": preview.in_bounds,
                "box": {
                    "x_min": preview.box.x_min, "y_min": preview.box.y_min,
                    "x_max": preview.box.x_max, "y_max": preview.box.y_max,
                },
                "low_width": preview.low_width, "low_height": preview.low_height,
                "applicable": preview.applicable, "visible_fraction": preview.visible_fraction,
                "overflow": {
                    "left": preview.overflow_left, "top": preview.overflow_top,
                    "right": preview.overflow_right, "bottom": preview.overflow_bottom,
                },
            })

        def _handle_manual_anchor(self) -> None:
            actor = self._write_actor()
            if actor is None:
                return
            parsed_request = self._read_anchor_request()
            if parsed_request is None:
                return
            pair_key, request = parsed_request
            item = self._find_item(pair_key)
            if item is None:
                self.send_error(404, "unknown pair_key")
                return
            try:
                with decode_limiter.slot():  # loads two full captures (UP-NFR2)
                    updated = apply_manual_anchor(
                        item=item, request=request, input_root=self._item_input_root(item), output_root=output_root,
                        decisions_path=decisions_path, run_id=_run_id("manual-anchor"),
                        pipeline_version=config.pipeline_version, actor=actor,
                        background_fill_value=config.background_fill_value,
                    )
            except DecodeBusyError as busy:
                self._send_busy(busy)
                return
            except (ValueError, OSError, OverflowError) as e:
                self.send_error(400, str(e))
                return
            self._send_json(_manifest_record_to_json_dict(updated))

        def _handle_reset(self) -> None:
            payload = self._read_json_body()
            if payload is None:
                return
            sample = payload.get("sample")
            if sample is not None and not isinstance(sample, str):
                self._send_json({"error": "sample must be a string"}, 400)
                return
            self._send_json({"reset_count": reset_all_reviews(output_root, decisions_path, sample=sample)})

        def _handle_reprocess(self) -> None:
            # A POST with no meaningful body today (the client sends {}) --
            # reads it anyway via _read_json_body for consistency with the
            # other two POST routes and so a future filter parameter (e.g.
            # "just this one sample") has somewhere to land without a
            # breaking change.
            payload = self._read_json_body()
            if payload is None:
                return
            sample = payload.get("sample")
            if sample is not None and not isinstance(sample, str):
                self._send_json({"error": "sample must be a string"}, 400)
                return
            try:
                # Loads every image of each flagged object; local-only (disabled when hosted).
                with decode_limiter.slot():
                    outcomes = reprocess_flagged_pairs(
                        output_root=output_root, input_root=input_root, decisions_path=decisions_path,
                        config=config, registration_config=registration_config, chain_config=chain_config,
                        run_id=_run_id("reprocess"), sample=sample,
                    )
            except DecodeBusyError as busy:
                self._send_busy(busy)
                return
            auto_marked = 0
            for outcome in outcomes:
                if outcome.error is not None:
                    # A failed pair has new_record=None -- nothing to read
                    # a fresh status from, and nothing was actually
                    # (re)confirmed unchanged, so it must NOT be treated
                    # like a successful-but-unchanged result below. It
                    # stays "regenerate" and was already logged to stderr
                    # by reprocess_flagged_pairs itself.
                    continue
                if not outcome.changed:
                    # Registration is deterministic: an unchanged result
                    # means the algorithm cannot do better on its own, so
                    # this pair genuinely needs a human's manual anchor --
                    # without this, the flagged set never shrinks and
                    # "Reprocess" becomes an infinite, costly no-op loop.
                    # Attributed to "claude-code" (not "human") so Phase 7
                    # sign-off can still tell this apart from a decision
                    # the stakeholder actually made themselves.
                    reprocessed_item = ReviewItem(
                        pair_key=outcome.pair_key, sample=outcome.new_record.sample,
                        low_mag=outcome.new_record.low_mag, high_mag=outcome.new_record.high_mag,
                        high_image=outcome.new_record.high_image, low_image=outcome.new_record.low_image,
                        output_crop_path=outcome.new_record.output_crop_path,
                        crop_box=outcome.new_record.crop_box, confidence=outcome.new_record.confidence,
                        status=outcome.new_record.status, reason=outcome.new_record.reason,
                        run_id=outcome.new_record.run_id,
                    )
                    save_review(
                        decisions_path, reprocessed_item, decision="manual_needed", actor="claude-code",
                        notes=f"reprocessed ({outcome.new_record.run_id}); result identical -- "
                              "registration is deterministic, this pair needs a manual anchor",
                    )
                    auto_marked += 1
            self._send_json({
                "reprocessed_count": len(outcomes),
                "changed_count": sum(1 for o in outcomes if o.error is None and o.changed),
                "error_count": sum(1 for o in outcomes if o.error is not None),
                "auto_marked_manual_needed": auto_marked,
            })

        def do_POST(self) -> None:
            if not self._request_allowed(check_origin=True):
                return
            parsed = urlparse(self.path)
            if self._route_disabled(parsed.path):
                return
            if gate is not None:
                if parsed.path == "/api/login":
                    self._handle_login()
                    return
                if parsed.path == "/api/logout":
                    self._handle_logout()
                    return
                if self._gate_refuses(parsed.path):
                    return
            if parsed.path == "/api/manual-anchor/preview":
                # Read-only (no manifest/decision writes), so it does not
                # need write_lock and must not queue behind a slow Reprocess.
                self._handle_manual_anchor_preview()
                return
            if parsed.path == "/api/run":
                # Only starts a background worker; must not queue behind write_lock.
                self._handle_run()
                return
            if parsed.path == "/api/inspect-path":
                self._handle_inspect_path()
                return
            if parsed.path == "/api/upload":
                # Streams the body: must never queue behind write_lock (Fly idle timeout);
                # the action takes the cross-process lock only for the final placement.
                self._handle_upload(parse_qs(parsed.query))
                return
            if parsed.path in GENERATE_PATHS:
                # Own store, own lock-free writes (never manifests/decisions): no write_lock.
                self._handle_generate_post(parsed.path, parse_qs(parsed.query))
                return
            if parsed.path in OBJECT_ROUTES:
                self._handle_object_action(parsed.path)
                return
            if parsed.path not in ("/api/review", "/api/manual-anchor", "/api/reprocess", "/api/reset"):
                self.send_error(404)
                return
            # Every POST route ends up reading-then-writing manifest.json
            # and/or decisions_path -- see write_lock's own comment above
            # for why this needs to serialize across all three, not just
            # within one. The file lock extends that to other processes
            # (CLI, refresh_layout, sync_apply; UP-NFR6).
            try:
                with write_lock, output_write_lock(output_root, timeout=WRITE_LOCK_WAIT_SECONDS):
                    if parsed.path == "/api/review":
                        self._handle_review()
                    elif parsed.path == "/api/manual-anchor":
                        self._handle_manual_anchor()
                    elif parsed.path == "/api/reset":
                        self._handle_reset()
                    else:
                        self._handle_reprocess()
            except LockTimeoutError:
                self._send_json({"error": "another change is in progress; try again in a moment"}, 503,
                                {"Retry-After": str(int(WRITE_LOCK_WAIT_SECONDS))})

        # ---- Generate page (GAN-FR40-50, PRD §8) ----
        def _send_generate_error(self, err: GenerateError) -> None:
            self._send_json({"error": str(err), **(err.extra or {})}, err.status)

        def _handle_generate_get(self, path: str, query: dict) -> None:
            arg = lambda key: query.get(key, [None])[0]  # noqa: E731
            try:
                if path == "/api/generate/models":
                    self._send_json({"models": generate_service.models(), "frame": generate_service.frame()})
                elif path == "/api/generate/status":
                    self._send_json(generate_service.status(arg("job_id")))
                elif path == "/api/generate/list":
                    self._send_json({"generations": generate_service.list_generations(arg("object"))})
                elif path == "/api/generate/imports":
                    self._send_json({"imports": generate_service.list_imports()})
                elif path == "/images/generated":
                    self._serve_resolved_image(generate_service.image_path(arg("id"), arg("kind")), query)
                elif path == "/api/generate/download":
                    body, name = generate_service.download(arg("id"), arg("format"), arg("clean"))
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png" if name.endswith(".png") else "image/tiff")
                    self.send_header("Content-Disposition", f'attachment; filename="{name}"')
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_error(405)
            except GenerateError as err:
                self._send_generate_error(err)
            except DecodeBusyError as busy:
                self._send_busy(busy)
            except (OSError, ValueError) as exc:     # a damaged store file: answer, never drop the connection
                print(f"[generate] {path} failed: {exc!r}", file=sys.stderr)
                self._send_json({"error": "the generated store could not be read (details in the terminal)"}, 500)

        def _handle_generate_post(self, path: str, query: dict) -> None:
            if self._write_actor() is None:
                return
            try:
                generate_service.require()
                if path == "/api/generate/import":
                    self._handle_generate_import(query)
                    return
                payload = self._read_json_body()
                if payload is None:
                    return
                if path == "/api/generate/start":
                    self._send_json({"job_id": generate_service.start(payload)}, 202)
                elif path == "/api/generate/cancel":
                    self._send_json(generate_service.cancel(payload.get("job_id")))
                elif path == "/api/generate/delete":
                    self._send_json(generate_service.delete(payload.get("id"), datetime.now(timezone.utc)))
                else:
                    self.send_error(405)
            except GenerateError as err:
                self._send_generate_error(err)
            except DecodeBusyError as busy:
                self._send_busy(busy)
            except (OSError, ValueError) as exc:
                print(f"[generate] {path} failed: {exc!r}", file=sys.stderr)
                self._send_json({"error": "the generated store could not be written (details in the terminal)"}, 500)

        def _handle_generate_import(self, query: dict) -> None:
            if not self.headers.get("Content-Type", "").startswith("application/octet-stream"):
                self._send_json({"error": "imports must be sent as application/octet-stream"}, 400)
                return
            arg = lambda key: query.get(key, [None])[0]  # noqa: E731
            previous_timeout = self.connection.gettimeout()
            self.connection.settimeout(upload_config.upload_read_timeout_seconds)
            try:
                result = generate_service.import_upload(arg("filename"), arg("mag"), self.rfile,
                                                        self.headers.get("Content-Length"))
            finally:
                self.connection.settimeout(previous_timeout)
            self._send_json(result, 201)

        def _send_action_error(self, err: ObjectActionError) -> None:
            extra = None
            if err.status in (429, 503):
                extra = {"Retry-After": str(err.retry_after_seconds or 5)}
            self._send_json({"error": str(err)}, err.status, extra)

        def _handle_upload(self, query: dict) -> None:
            actor = self._write_actor()
            if actor is None:
                return
            if not self.headers.get("Content-Type", "").startswith("application/octet-stream"):
                self._send_json({"error": "uploads must be sent as application/octet-stream"}, 400)
                return
            arg = lambda key: query.get(key, [None])[0]  # noqa: E731
            previous_timeout = self.connection.gettimeout()
            self.connection.settimeout(upload_config.upload_read_timeout_seconds)  # UP-NFR3a
            try:
                result = upload_image(
                    action_ctx, arg("object"), arg("level"), arg("role"), arg("filename") or "",
                    self.rfile, self.headers.get("Content-Length"), actor, self._rate_key(),
                )
            except ObjectActionError as err:
                self._send_action_error(err)
                return
            finally:
                self.connection.settimeout(previous_timeout)
            self._send_json(result, 201)

        def _handle_object_action(self, path: str) -> None:
            actor = self._write_actor()
            if actor is None:
                return
            payload = self._read_json_body()
            if payload is None:
                return
            name, target = payload.get("object", payload.get("name")), payload.get("path")
            try:
                if not isinstance(name, str):
                    raise ObjectActionError(400, "an object name is required")
                if path == "/api/object/create":
                    self._send_json({"name": create_object(action_ctx, name, actor, self._rate_key())}, 201)
                    return
                if path == "/api/object/delete":
                    delete_object(action_ctx, name, payload.get("confirm_name"), actor, self._rate_key())
                    self._send_json({"ok": True})
                    return
                if not isinstance(target, str):
                    raise ObjectActionError(400, "an image path is required")
                if path == "/api/object/delete-image":
                    delete_image(action_ctx, name, target, actor, self._rate_key())
                    self._send_json({"ok": True})
                    return
                excluded = payload.get("excluded")
                if not isinstance(excluded, bool):
                    raise ObjectActionError(400, "excluded must be true or false")
                self._send_json({"path": set_excluded(action_ctx, name, target, excluded, actor, self._rate_key())})
            except ObjectActionError as err:
                self._send_action_error(err)

    ReviewHandler.run_manager = run_manager
    ReviewHandler.generate_service = generate_service
    return ReviewHandler


def run_server(
    output_root: Path, input_root: Path, decisions_path: Path, host: str = "127.0.0.1", port: int = 0,
    config: PipelineConfig | None = None,
    registration_config: RegistrationConfig | None = None,
    chain_config: ChainConfig | None = None,
    runner=run_sample,
    hosted: HostedConfig | None = None,
    upload_config: UploadConfig | None = None,
    cache_root: Path | None = None,
    trash_root: Path | None = None,
    generated_root: Path | None = None,
    models_root: Path | None = None,
    generate_backend_loader=None,
    generate_frame: tuple[int, int] | None = None,
) -> ThreadingHTTPServer:
    if hosted is not None:
        require_safe_bind(host, hosted)
    upload_config = upload_config or UploadConfig()
    # Side folders default to siblings of output/ and must never sit inside the data
    # root, where discovery would treat their contents as objects (PRD §9.1).
    cache_root = Path(cache_root) if cache_root is not None else Path(output_root).parent / "cache"
    trash_root = Path(trash_root) if trash_root is not None else Path(output_root).parent / "trash"
    generated_root = Path(generated_root) if generated_root is not None else Path(output_root).parent / "generated"
    # GAN-FR40: generated images inside the data root would be discovered as real captures.
    ensure_outside_data_root(input_root, cache_root=cache_root, trash_root=trash_root, generated_root=generated_root)
    limiter = DecodeLimiter(upload_config.max_concurrent_decodes, upload_config.decode_wait_seconds)
    space_guard = SpaceGuard(upload_config.storage_reserve_bytes, max_in_flight=upload_config.max_concurrent_uploads)
    manager = RunManager(
        input_root, output_root, Path(decisions_path).parent / "backups",
        config, registration_config, chain_config, runner=runner, analyse_new_images=hosted is None,
    )
    handler_cls = make_handler(
        output_root, input_root, decisions_path, config, registration_config, chain_config, run_manager=manager,
        hosted=hosted, upload_config=upload_config, cache_root=cache_root, decode_limiter=limiter,
        trash_root=trash_root, space_guard=space_guard, generated_root=generated_root, models_root=models_root,
        generate_backend_loader=generate_backend_loader, generate_frame=generate_frame,
    )
    server = ThreadingHTTPServer((host, port), handler_cls)
    server.generate_service = handler_cls.generate_service
    server.run_manager = manager
    server.decode_limiter = limiter
    server.space_guard = space_guard
    server.cache_root, server.trash_root = cache_root, trash_root
    # Trash purge, stale-upload sweep and thumbnail pruning: now (an auto-stopped
    # machine may only ever run briefly) and then on the configured interval.
    audit_path = Path(decisions_path).parent / UPLOAD_LOG_NAME
    server.maintenance_stop = threading.Event()
    start_maintenance(
        lambda: run_maintenance(trash_root, cache_root, audit_path, upload_config, datetime.now(timezone.utc),
                                output_root=output_root),
        upload_config.maintenance_interval_seconds, server.maintenance_stop,
    )
    serve_shutdown = server.shutdown

    def shutdown() -> None:
        server.maintenance_stop.set()  # the housekeeping thread ends with the server
        serve_shutdown()

    server.shutdown = shutdown
    return server


_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>MagniSynth Crop Review</title>
<style>
  :root { color-scheme: light dark; }
  body { font-family: system-ui, sans-serif; margin: 0; padding: 1.5rem; background: #14161a; color: #e8e8ea; }
  h1 { font-size: 1.1rem; font-weight: 600; margin: 0 0 1rem; }
  .filters { display: flex; gap: .5rem; margin-bottom: 1rem; }
  .filters button { background: #24262c; border: 1px solid #3a3d44; color: #c8c8cc; padding: .35rem .75rem;
    border-radius: 6px; cursor: pointer; font-size: .85rem; }
  .filters button.active { background: #3a5bd0; border-color: #3a5bd0; color: white; }
  .card { background: #1c1e23; border: 1px solid #2c2f36; border-radius: 10px; padding: 1rem; margin-bottom: 1rem;
    transition: background-color 0.7s ease, border-color 0.7s ease; }
  .card.flash-accept { background-color: #1c2f22; border-color: #3fae6a; }
  .card.flash-regenerate { background-color: #2f1c1c; border-color: #ae3f3f; }
  .card.flash-manual { background-color: #2f2a1c; border-color: #aea23f; }
  .card button:disabled { opacity: 0.6; cursor: default; }
  .verify-badge { display: inline-block; padding: .1rem .5rem; border-radius: 999px; font-size: .75rem;
    margin-left: .5rem; }
  .verify-badge.disagree { background: #40241e; color: #f2a08b; }
  .verify-badge.agree { background: #1e3a30; color: #7fd6a6; }
  .verify-badge.out_of_frame { background: #402f1e; color: #e0b878; }
  .verify-badge.padded { background: #26303a; color: #8fb4d6; }
  .no-crop { display: flex; align-items: center; justify-content: center; text-align: center; min-height: 12rem;
    padding: 1rem; border: 1px dashed #5a4a2c; border-radius: 6px; background: #1d1b17; color: #e0b878;
    font-size: .85rem; }
  .card h2 { font-size: .95rem; margin: 0 0 .25rem; }
  .meta { font-size: .8rem; color: #9a9ca3; margin-bottom: .75rem; }
  /* Both figures of a pair share one frame (the tile's aspect ratio) so they
     always render at equal size. Frames have a fixed CSS width (--img-w):
     sized as a share of the window they would never change on screen when
     the browser zooms, because zoom just changes the window's CSS width.
     The card scrolls sideways when the images are wider than the window. */
  .image-frame img { cursor: zoom-in; }
  .image-modal { position: fixed; inset: 0; z-index: 50; display: flex; flex-direction: column;
    background: rgba(8,9,11,.98); }
  .image-modal[hidden] { display: none; }
  .image-modal-bar { display: flex; align-items: center; gap: .5rem; padding: .6rem 1rem; flex-wrap: wrap; }
  .image-modal-bar button { background: #24262c; border: 1px solid #3a3d44; color: #c8c8cc; border-radius: 6px;
    padding: .3rem .75rem; cursor: pointer; font-size: .85rem; }
  .image-modal-bar button.active { background: #1e2f40; border-color: #2f4f6b; color: #78b8e0; }
  .image-modal-bar .modal-size { font-size: .8rem; color: #9a9ca3; margin-left: .5rem; }
  .image-modal-bar .modal-close { margin-left: auto; }
  .image-modal-body { flex: 1; min-height: 0; overflow: auto; display: flex; padding: 0 1rem 1rem; }
  .image-modal-body img { margin: auto; max-width: 100%; max-height: 100%; object-fit: contain; cursor: zoom-in;
    border-radius: 4px; }
  .image-modal-body img.actual { max-width: none; max-height: none; cursor: zoom-out; }
  .images-scroll { overflow-x: auto; scrollbar-color: #3a3d44 #1c1e23; }
  .images { display: grid; grid-template-columns: repeat(2, var(--img-w, 640px)); gap: 1rem; width: max-content; }
  .images figure { margin: 0; min-width: 0; }
  .image-frame { box-sizing: border-box; position: relative; width: 100%; aspect-ratio: var(--tile-ar, 4 / 3); background: #0d0e10;
    border: 1px solid #2c2f36; border-radius: 6px; overflow: hidden; }
  .image-frame img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; display: block; }
  .image-frame .no-crop { position: absolute; inset: 0; min-height: 0; border: 0; border-radius: 0; }
  .images figcaption { font-size: .75rem; color: #9a9ca3; margin-top: .25rem; }
  .status { display: inline-block; padding: .1rem .5rem; border-radius: 999px; font-size: .75rem; margin-left: .5rem; }
  .status.accept { background: #1e4030; color: #6fdc9a; }
  .status.regenerate { background: #402424; color: #f28b8b; }
  .status.manual_needed { background: #402f1e; color: #e0b878; }
  .status.pending { background: #33352f; color: #d8c878; }
  .decision-row { margin-top: .75rem; display: flex; gap: .5rem; align-items: flex-start; }
  .notes-col { flex: 1; display: flex; flex-direction: column; gap: .3rem; min-width: 0; }
  textarea { min-height: 2.5rem; background: #14161a; border: 1px solid #3a3d44; color: #e8e8ea;
    border-radius: 6px; padding: .5rem; font-family: inherit; font-size: .85rem; resize: vertical; }
  textarea.input-error { border-color: #e05a5a; box-shadow: 0 0 0 1px #e05a5a; }
  .notes-error { font-size: .78rem; color: #f28b8b; }
  .decision-row .btns { display: flex; flex-direction: column; gap: .35rem; }
  button.accept-btn { background: #1e4030; border: 1px solid #2f6b4a; color: #6fdc9a; }
  button.regen-btn { background: #402424; border: 1px solid #6b2f2f; color: #f28b8b; }
  button.manual-btn { background: #402f1e; border: 1px solid #6b4f2f; color: #e0b878; }
  button.anchor-toggle-btn { background: #1e2f40; border: 1px solid #2f4f6b; color: #78b8e0; }
  .decision-row button { border-radius: 6px; padding: .4rem .75rem; cursor: pointer; font-size: .8rem; }
  .notes-log { font-size: .78rem; color: #9a9ca3; margin-top: .5rem; }
  .notes-log div { margin-bottom: .2rem; }
  .anchor-panel { margin-top: .75rem; padding: .75rem; background: #14161a; border: 1px solid #2c2f36;
    border-radius: 8px; }
  .anchor-instructions { font-size: .8rem; color: #9a9ca3; margin-bottom: .5rem; }
  .anchor-panel { overflow-x: auto; }
  .anchor-images { display: grid; grid-template-columns: repeat(2, var(--img-w, 640px)); gap: 1rem; width: max-content; }
  .anchor-image-wrap { position: relative; min-width: 0; }
  .anchor-image { display: block; width: 100%; height: auto; border-radius: 6px; border: 1px solid #2c2f36;
    cursor: crosshair; }
  .anchor-marker { position: absolute; width: 18px; height: 18px; margin-left: -9px; margin-top: -9px;
    border: 2px solid #ff5050; border-radius: 50%; pointer-events: none; box-shadow: 0 0 0 2px rgba(0,0,0,.5); }
  .anchor-caption { font-size: .75rem; color: #9a9ca3; margin-top: .25rem; }
  .anchor-box-overlay { position: absolute; pointer-events: none; box-sizing: border-box;
    border: 2px solid #3fae6a; background: rgba(63,174,106,.15); }
  .anchor-box-overlay.partial { border: 2px dashed #e0b45a; background: rgba(224,180,90,.15); }
  .anchor-box-overlay.clipped { border: 2px dashed #e05a5a; background: rgba(224,90,90,.15); }
  .anchor-mode-bar { display: flex; gap: .5rem; margin-bottom: .6rem; }
  .anchor-mode-bar button { background: #1a1d22; border: 1px solid #2c2f36; color: #9a9ca3; border-radius: 6px;
    padding: .3rem .7rem; cursor: pointer; font-size: .8rem; }
  .anchor-mode-bar button.active { background: #1e2f40; border-color: #2f4f6b; color: #78b8e0; }
  .anchor-stage { position: relative; overflow: hidden; border-radius: 6px; border: 1px solid #2c2f36;
    cursor: grab; touch-action: none; outline: none; }
  .anchor-stage:focus-visible { border-color: #78b8e0; }
  .anchor-stage.dragging { cursor: grabbing; }
  .anchor-stage img.anchor-base { display: block; width: 100%; height: auto; user-select: none; }
  .anchor-tile-overlay { position: absolute; pointer-events: none; user-select: none; box-sizing: border-box;
    border: 2px solid #e0b45a; opacity: .5; }
  .anchor-crop-canvas { display: block; width: 100%; height: auto; border-radius: 6px; border: 1px solid #2c2f36;
    background: #0d0e10; margin-top: .5rem; }
  .anchor-controls { display: flex; align-items: center; gap: .75rem; font-size: .8rem; color: #9a9ca3;
    margin-bottom: .5rem; flex-wrap: wrap; }
  .anchor-status { margin-top: .5rem; font-size: .8rem; color: #9a9ca3; min-height: 1.1rem; }
  .anchor-status.ok { color: #6fdc9a; }
  .anchor-status.error { color: #f28b8b; }
  .anchor-apply-btn { margin-top: .75rem; background: #1e2f40; border: 1px solid #2f4f6b; color: #78b8e0;
    border-radius: 6px; padding: .4rem .75rem; cursor: pointer; font-size: .8rem; }
  .anchor-apply-btn:disabled { opacity: .5; cursor: default; }
  .reprocess-bar { display: flex; align-items: center; gap: .75rem; margin-bottom: 1rem; }
  #reprocessBtn { background: #24262c; border: 1px solid #3a3d44; color: #c8c8cc; padding: .4rem .85rem;
    border-radius: 6px; cursor: pointer; font-size: .85rem; }
  #reprocessBtn:disabled { opacity: .6; cursor: default; }
  #reprocessStatus, #resetStatus { font-size: .8rem; color: #9a9ca3; }
  #resetBtn { background: #24262c; border: 1px solid #3a3d44; color: #c8c8cc; padding: .4rem .85rem;
    border-radius: 6px; cursor: pointer; font-size: .85rem; }
  #resetBtn.confirming { background: #402424; border-color: #6b2f2f; color: #f28b8b; }
  #imgFit { background: #24262c; border: 1px solid #3a3d44; color: #c8c8cc; border-radius: 6px;
    padding: .2rem .55rem; cursor: pointer; font-size: .8rem; }
  .size-control { font-size: .8rem; color: #9a9ca3; display: flex; align-items: center; gap: .4rem; margin-left: auto; }
  @media (max-width: 820px) {
  }
</style>
</head>
<body>
<h1>MagniSynth Crop Review</h1>
<div class="reprocess-bar">
  <button id="reprocessBtn">Reprocess flagged pairs</button>
  <span id="reprocessStatus"></span>
  <button id="resetBtn">Reset this object…</button>
  <span id="resetStatus"></span>
  <label class="size-control" for="imgWidth">Image size
    <input type="range" id="imgWidth" min="320" max="1600" step="10" value="640">
    <span id="imgWidthLabel"></span>
    <button id="imgFit" type="button">Fit</button></label>
</div>
<div class="filters" id="filters"></div>
<div id="cards"></div>
<script>
const FILTERS = ["all", "pending", "accept", "regenerate", "manual_needed"];
let currentFilter = "all";
let queue = [];
let activeObject = null;  // the object tab being reviewed (null = every object)
let workspaceObjects = [];

function statusLabel(d) {
  if (!d) return "pending";
  return d;
}

async function loadQueue() {
  const res = await fetch(activeObject ? "/api/queue?sample=" + encodeURIComponent(activeObject) : "/api/queue");
  queue = await res.json();
  render();
  refreshTabCounts();  // reset/reprocess/anchor all reload the queue; keep the tab badges in step
}

function makeFilters() {
  const el = document.getElementById("filters");
  el.innerHTML = "";
  for (const f of FILTERS) {
    const btn = document.createElement("button");
    btn.textContent = f;
    if (f === currentFilter) btn.classList.add("active");
    btn.onclick = () => { currentFilter = f; render(); };
    el.appendChild(btn);
  }
}

// Pairs where an independent SIFT fit disagrees with the template-matching
// position are the likeliest wrong crops, so they surface first. Array
// sort is stable, so order within each group is unchanged.
function sortDisagreementsFirst(items) {
  const rank = i => (i.sift_agreement === "disagree" ? 0 : 1);
  return items.slice().sort((a, b) => rank(a) - rank(b));
}

function describeOverhang(item) {
  const parts = [];
  const x = item.out_of_frame_overhang_x || 0;
  const y = item.out_of_frame_overhang_y || 0;
  if (x) parts.push(`${Math.abs(x)}px past the ${x > 0 ? "right" : "left"} edge`);
  if (y) parts.push(`${Math.abs(y)}px past the ${y > 0 ? "bottom" : "top"} edge`);
  return parts.join(", ") || "past the frame edge";
}

function verifyBadge(item) {
  let cls = null;
  let text = "";
  if (item.status === "out_of_frame") {
    cls = "out_of_frame";
    text = `out of frame: ${describeOverhang(item)}`;
  } else if (item.sift_agreement === "disagree" || item.sift_agreement === "agree") {
    cls = item.sift_agreement;
    const verb = item.sift_agreement === "agree" ? "agrees" : "disagrees";
    text = `SIFT ${verb} (dx ${item.sift_dx}, dy ${item.sift_dy} px, ${item.sift_inliers} inliers)`;
  }
  if (!cls) return null;
  const badge = document.createElement("span");
  badge.className = "verify-badge " + cls;
  badge.textContent = text;
  return badge;
}

// Unit O: where the neighbour-tile layout says this tile sits on the low-mag
// frame. A suggestion only -- compared with the current crop so a large
// disagreement is visible at a glance.
const LAYOUT_AGREE_PX = 40;

function currentOrigin(item) {
  const box = item.intended_box || item.crop_box;
  return box ? { x: box.x_min, y: box.y_min } : null;
}

function layoutBadge(item) {
  if (item.layout_x === null || item.layout_x === undefined) return null;
  const badge = document.createElement("span");
  const here = currentOrigin(item);
  const dist = here ? Math.hypot(item.layout_x - here.x, item.layout_y - here.y) : null;
  if (dist !== null && dist <= LAYOUT_AGREE_PX) {
    badge.className = "verify-badge agree";
    badge.textContent = `Layout agrees (${Math.round(dist)}px)`;
  } else {
    badge.className = "verify-badge disagree";
    badge.textContent = dist === null
      ? `Layout suggests (${item.layout_x}, ${item.layout_y})`
      : `Layout suggests (${item.layout_x}, ${item.layout_y}), ${Math.round(dist)}px from this crop`;
  }
  badge.title = `Placed from how neighbouring tiles overlap; ${item.layout_agreeing_tiles} in-frame tiles vouch for it. Open Manual anchor to start from it.`;
  return badge;
}

function noCropFigure(item) {
  const fig = document.createElement("figure");
  const box = document.createElement("div");
  box.className = "no-crop";
  // Unit U: a FRESH out_of_frame or skipped_out_of_bounds record now
  // always gets a (padded) crop, so this function is reached only for
  // "error" (no box was ever computed), a no_plausible_match box with no
  // overlap with the low-mag image at all, or a legacy out_of_frame
  // record still on disk from a run before Unit U existed (review_store's
  // load_review_queue keeps those in the queue on purpose -- see its own
  // comment -- even though they have no crop file).
  box.textContent = item.status === "error"
    ? "No crop: the pipeline could not compute a crop box for this tile at all. Place it by hand with Manual anchor, or leave it out."
    : item.status === "out_of_frame"
      ? "No crop: this tile extends past the low-mag frame (" + describeOverhang(item) + "), from a run before padded crops existed. Place it by hand with Manual anchor, or reprocess this pair to get a padded crop."
      : "No crop: the computed box doesn't overlap the low-mag image at all, so there is nothing to show. Place it by hand with Manual anchor, or leave it out.";
  const frame = document.createElement("div");
  frame.className = "image-frame";
  frame.appendChild(box);
  fig.appendChild(frame);
  const cap = document.createElement("figcaption");
  cap.textContent = "algorithm crop";
  fig.appendChild(cap);
  return fig;
}

function render() {
  makeFilters();
  const container = document.getElementById("cards");
  container.innerHTML = "";
  const items = sortDisagreementsFirst(
    queue.filter(i => currentFilter === "all" || statusLabel(i.decision) === currentFilter)
  );
  for (const item of items) {
    container.appendChild(renderCard(item));
  }
}

function renderCard(item) {
  const card = document.createElement("div");
  card.className = "card";
  card.dataset.pairKey = item.pair_key;  // lets submitDecision find and flash this exact card after render()

  const h2 = document.createElement("h2");
  h2.textContent = `${item.sample} — ${item.low_mag}x → ${item.high_mag}x`;
  const badge = document.createElement("span");
  badge.className = "status " + statusLabel(item.decision);
  badge.textContent = statusLabel(item.decision);
  h2.appendChild(badge);
  const verify = verifyBadge(item);
  if (verify) h2.appendChild(verify);
  const layout = layoutBadge(item);
  if (layout) h2.appendChild(layout);
  const padded = paddedBadge(item);
  if (padded) h2.appendChild(padded);
  card.appendChild(h2);

  const meta = document.createElement("div");
  meta.className = "meta";
  meta.textContent = `${item.high_image}  ·  confidence ${item.confidence?.toFixed(3) ?? "n/a"}  ·  ${item.status}`;
  card.appendChild(meta);

  const images = document.createElement("div");
  images.className = "images";
  const cropSrc = `/images/crop?key=${encodeURIComponent(item.pair_key)}&v=${encodeURIComponent(item.run_id || "")}`;
  const highSrc = `/images/high?key=${encodeURIComponent(item.pair_key)}`;
  const views = [];
  if (item.output_crop_path) views.push({ label: "Algorithm crop", src: cropSrc });
  views.push({ label: "Real high-mag capture", src: highSrc });
  images.appendChild(
    item.output_crop_path
      ? imgFigure(cropSrc, "algorithm crop", partialPlacement(item), () => openImageModal(views, 0))
      : noCropFigure(item)
  );
  const highFigure = imgFigure(highSrc, "real high-mag capture", null, () => openImageModal(views, views.length - 1));
  // The real capture's own proportions set the frame both figures share.
  const highImg = highFigure.querySelector("img");
  highImg.addEventListener("load", () => {
    if (highImg.naturalWidth) images.style.setProperty("--tile-ar", `${highImg.naturalWidth} / ${highImg.naturalHeight}`);
  });
  images.appendChild(highFigure);
  const scroller = document.createElement("div");
  scroller.className = "images-scroll";
  scroller.appendChild(images);
  card.appendChild(scroller);

  if (item.notes) {
    const notesLog = document.createElement("div");
    notesLog.className = "notes-log";
    const label = document.createElement("div");
    label.textContent = "Last note:";
    notesLog.appendChild(label);
    const noteText = document.createElement("div");
    noteText.textContent = item.notes;  // textContent, never innerHTML -- notes are untrusted free text
    notesLog.appendChild(noteText);
    card.appendChild(notesLog);
  }

  const row = document.createElement("div");
  row.className = "decision-row";

  const notesCol = document.createElement("div");
  notesCol.className = "notes-col";
  const textarea = document.createElement("textarea");
  textarea.placeholder = "Notes (required for Regenerate / Manual needed)";
  notesCol.appendChild(textarea);
  const notesError = document.createElement("div");
  notesError.className = "notes-error";
  notesError.hidden = true;
  notesCol.appendChild(notesError);
  textarea.addEventListener("input", () => clearNotesRequired(textarea, notesError));
  row.appendChild(notesCol);

  const btns = document.createElement("div");
  btns.className = "btns";
  const allBtns = [];
  const acceptBtn = document.createElement("button");
  acceptBtn.className = "accept-btn";
  acceptBtn.textContent = "Accept";
  acceptBtn.onclick = () => submitDecision(item, "accept", textarea.value, allBtns);
  const regenBtn = document.createElement("button");
  regenBtn.className = "regen-btn";
  regenBtn.textContent = "Regenerate";
  regenBtn.onclick = () => {
    if (!textarea.value.trim()) {
      showNotesRequired(textarea, notesError, "Notes required before Regenerate — why did this fail?");
      return;
    }
    submitDecision(item, "regenerate", textarea.value, allBtns);
  };
  const manualBtn = document.createElement("button");
  manualBtn.className = "manual-btn";
  manualBtn.textContent = "Manual needed";
  manualBtn.onclick = () => {
    if (!textarea.value.trim()) {
      showNotesRequired(textarea, notesError, "Notes required before Manual needed — what does it need?");
      return;
    }
    submitDecision(item, "manual_needed", textarea.value, allBtns);
  };
  // A pair with no algorithm crop at all (error, or a no_plausible_match
  // box with no overlap with the frame) has nothing to Accept or
  // Regenerate -- only "Manual needed" applies, plus the manual anchor
  // button below. Every other status, including out_of_frame and
  // skipped_out_of_bounds, now always has a (possibly padded) crop (Unit
  // U), so those actions apply normally again.
  const actionable = item.output_crop_path ? [acceptBtn, regenBtn, manualBtn] : [manualBtn];
  allBtns.push(...actionable);
  for (const b of actionable) btns.appendChild(b);
  row.appendChild(btns);
  card.appendChild(row);

  const anchorToggleBtn = document.createElement("button");
  anchorToggleBtn.className = "anchor-toggle-btn";
  anchorToggleBtn.textContent = "Manual anchor…";
  anchorToggleBtn.onclick = () => toggleAnchorPanel(item, card);
  card.appendChild(anchorToggleBtn);

  return card;
}

function showNotesRequired(textarea, notesError, message) {
  // A placeholder-text swap alone is invisible once the box has any
  // content and easy to miss even when it's empty -- this is the actual
  // fix for "clicking Manual needed did nothing": a persistent, visibly
  // colored inline message plus a highlighted textarea border, cleared
  // only once the operator starts typing (clearNotesRequired below).
  notesError.textContent = message;
  notesError.hidden = false;
  textarea.classList.add("input-error");
  textarea.focus();
}

function clearNotesRequired(textarea, notesError) {
  notesError.hidden = true;
  textarea.classList.remove("input-error");
}

// Every figure is a frame of the same height as its partner. A partial crop
// is shown WHOLE (never padded or stretched): its frame is narrower by the
// share of the tile that exists, so it stays at the same scale as the tile.
function imgFigure(src, caption, partial, onOpen) {
  const fig = document.createElement("figure");
  const frame = document.createElement("div");
  frame.className = "image-frame";
  if (partial && !partial.isPadded) {
    frame.classList.add("partial-crop");
    frame.style.width = `${partial.widthPct}%`;
    frame.style.aspectRatio = partial.aspect;
  }
  const img = document.createElement("img");
  img.src = src;
  img.loading = "lazy";
  img.alt = caption;
  if (onOpen) img.addEventListener("click", onOpen);
  frame.appendChild(img);
  fig.appendChild(frame);
  const cap = document.createElement("figcaption");
  cap.textContent = !partial
    ? caption
    : partial.isPadded
      ? `${caption} (includes background padding)`
      : `${caption} (partial: ${Math.round(partial.areaPct)}% of the tile exists)`;
  fig.appendChild(cap);
  return fig;
}

// --- Full-resolution image viewer ---------------------------------------
// Clicking an image opens it at native resolution (?full=1) in a modal that
// fits the screen; clicking the image toggles 100% (scroll to pan). Left/
// Right (or the tabs) switch between the pair's images; Esc or a click on
// the backdrop closes and returns focus to where it was.
let imageModal = null;

function buildImageModal() {
  const root = document.createElement("div");
  root.className = "image-modal";
  root.hidden = true;
  root.setAttribute("role", "dialog");
  root.setAttribute("aria-modal", "true");
  root.setAttribute("aria-label", "Image viewer");
  const bar = document.createElement("div");
  bar.className = "image-modal-bar";
  const tabs = document.createElement("span");
  const size = document.createElement("span");
  size.className = "modal-size";
  const closeBtn = document.createElement("button");
  closeBtn.className = "modal-close";
  closeBtn.textContent = "Close (Esc)";
  bar.appendChild(tabs);
  bar.appendChild(size);
  bar.appendChild(closeBtn);
  const body = document.createElement("div");
  body.className = "image-modal-body";
  const img = document.createElement("img");
  body.appendChild(img);
  root.appendChild(bar);
  root.appendChild(body);
  document.body.appendChild(root);

  const state = { views: [], index: 0, returnFocus: null };
  const show = index => {
    state.index = (index + state.views.length) % state.views.length;
    const view = state.views[state.index];
    img.classList.remove("actual");
    size.textContent = "Loading…";
    img.src = view.src + "&full=1";
    img.alt = view.label;
    [...tabs.children].forEach((btn, i) => btn.classList.toggle("active", i === state.index));
  };
  img.addEventListener("load", () => {
    size.textContent = `${img.naturalWidth}×${img.naturalHeight} px · click the image for 100%`;
  });
  img.addEventListener("click", () => img.classList.toggle("actual"));
  body.addEventListener("click", e => { if (e.target === body) closeImageModal(); });
  closeBtn.addEventListener("click", closeImageModal);
  document.addEventListener("keydown", e => {
    if (root.hidden) return;
    if (e.key === "Escape") closeImageModal();
    else if (e.key === "ArrowLeft") show(state.index - 1);
    else if (e.key === "ArrowRight") show(state.index + 1);
  });
  root.open = (views, index) => {
    state.views = views;
    state.returnFocus = document.activeElement;
    tabs.innerHTML = "";
    views.forEach((view, i) => {
      const btn = document.createElement("button");
      btn.textContent = view.label;
      btn.onclick = () => show(i);
      tabs.appendChild(btn);
    });
    root.hidden = false;
    show(index);
    closeBtn.focus();
  };
  root.close = () => {
    root.hidden = true;
    img.removeAttribute("src");
    if (state.returnFocus && state.returnFocus.focus) state.returnFocus.focus();
  };
  return root;
}

function openImageModal(views, index) {
  if (!imageModal) imageModal = buildImageModal();
  imageModal.open(views, index);
}

function closeImageModal() {
  if (imageModal) imageModal.close();
}

// Unit U: whenever a crop includes synthetic background-fill pixels,
// its crop_box is written at exactly intended_box's size (the missing
// part is filled in, not cropped away). A record from before Unit U
// existed instead has a crop_box genuinely narrower than intended_box
// (the overhanging part was never written at all) -- isPaddedCrop tells
// the two apart so the UI can show "padded" vs. narrow the frame.
function isPaddedCrop(item) {
  const tile = item.intended_box;
  const crop = item.crop_box;
  if (!tile || !crop) return false;
  return crop.x_max - crop.x_min === tile.x_max - tile.x_min
    && crop.y_max - crop.y_min === tile.y_max - tile.y_min;
}

function paddedBadge(item) {
  if (!isPaddedCrop(item)) return null;
  const badge = document.createElement("span");
  badge.className = "verify-badge padded";
  badge.textContent = "Padded";
  badge.title = "Part of this crop is synthetic background fill -- the real tile extends past the low-mag image's edge here.";
  return badge;
}

// Share of the full tile a partial crop covers, for sizing its frame --
// only meaningful for a legacy (pre-Unit-U) narrower crop_box; a padded
// crop is always the tile's full size (widthPct/areaPct 100) and renders
// in the normal shared frame instead.
function partialPlacement(item) {
  const tile = item.intended_box;
  const crop = item.crop_box;
  if (!tile || !crop) return null;
  const tw = tile.x_max - tile.x_min + 1;
  const th = tile.y_max - tile.y_min + 1;
  const cw = crop.x_max - crop.x_min + 1;
  const ch = crop.y_max - crop.y_min + 1;
  return {
    widthPct: cw / tw * 100, aspect: `${cw} / ${ch}`, areaPct: (cw * ch) / (tw * th) * 100,
    isPadded: isPaddedCrop(item),
  };
}

async function submitDecision(item, decision, notes, allBtns) {
  // Immediate feedback before the network round-trip even starts -- with
  // ~140 items on the page, waiting for a full re-render with no signal
  // in between is exactly what made this feel like "nothing happened".
  const clickedBtn = allBtns.find(b =>
    (decision === "accept" && b.classList.contains("accept-btn")) ||
    (decision === "regenerate" && b.classList.contains("regen-btn")) ||
    (decision === "manual_needed" && b.classList.contains("manual-btn"))
  );
  const originalText = clickedBtn.textContent;
  for (const b of allBtns) b.disabled = true;
  clickedBtn.textContent = "Saving…";

  try {
    const res = await fetch("/api/review", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pair_key: item.pair_key, decision, notes: notes || null }),
    });
    if (!res.ok) {
      throw new Error(`server responded ${res.status}`);
    }
    const saved = await res.json();
    // Update this one item in place rather than re-fetching the whole
    // queue and rebuilding every card -- avoids tearing down ~140 cards
    // (and their images) for a single click, and lets flashCard find the
    // card again immediately after render() without a network round-trip.
    const idx = queue.findIndex(q => q.pair_key === item.pair_key);
    if (idx !== -1) {
      queue[idx] = { ...queue[idx], decision: saved.decision, notes: saved.notes, reviewed_at: saved.reviewed_at };
    }
    render();
    flashCard(item.pair_key, decision);
    refreshTabCounts();
  } catch (err) {
    alert("Could not save this decision -- is the review app still running?\\n\\n" + err.message);
    for (const b of allBtns) b.disabled = false;
    clickedBtn.textContent = originalText;
  }
}

function flashCard(pairKey, decision) {
  const el = document.querySelector(`[data-pair-key="${CSS.escape(pairKey)}"]`);
  if (!el) return;
  el.scrollIntoView({ behavior: "smooth", block: "nearest" });
  const flashClass = decision === "regenerate" ? "flash-regenerate"
    : decision === "manual_needed" ? "flash-manual"
    : "flash-accept";
  el.classList.add(flashClass);
  setTimeout(() => el.classList.remove(flashClass), 900);
}

// --- Manual anchor override --------------------------------------------
// Two clicks (low-mag image, then high-mag image) on the SAME real-world
// point, same idea as the MATLAB reference script's ginput(1)-twice
// workflow. Coordinates are computed from getBoundingClientRect() -- the
// actual on-screen rendered box -- never the event target's own natural
// pixel size: CSS (width:100% here) can stretch the server-resized
// preview past its own intrinsic pixel size, and a child-element offset
// is unreliable when the click event's target isn't exactly the <img>
// element itself.

function toggleAnchorPanel(item, card) {
  const existing = card.querySelector(".anchor-panel");
  if (existing) {
    existing.remove();
    return;
  }
  // Keep the UI simple: only one anchor panel open across the whole page.
  document.querySelectorAll(".anchor-panel").forEach(el => el.remove());

  const panel = document.createElement("div");
  panel.className = "anchor-panel";

  const clickBody = document.createElement("div");
  const instructions = document.createElement("div");
  instructions.className = "anchor-instructions";
  instructions.textContent =
    "Click the SAME real-world point on both images -- low-mag first, then high-mag. " +
    "The box shows the crop this pair of clicks would produce.";
  clickBody.appendChild(instructions);

  const state = { low: null, high: null };
  const applyBtn = document.createElement("button");
  applyBtn.className = "anchor-apply-btn";
  applyBtn.textContent = "Apply anchor";
  applyBtn.disabled = true;

  const status = document.createElement("div");
  status.className = "anchor-status";
  status.textContent = "Click a point on each image.";

  // Only the newest preview request may update the UI: a slow earlier
  // response arriving after a later click must not overwrite it.
  let previewSeq = 0;
  let lastPreview = null;

  const imagesRow = document.createElement("div");
  imagesRow.className = "anchor-images";
  const lowWrap = makeAnchorImage(
    `/images/low?key=${encodeURIComponent(item.pair_key)}`, "low-mag (click 1)",
    click => { state.low = click; refreshPreview(); },
  );
  const highWrap = makeAnchorImage(
    `/images/high?key=${encodeURIComponent(item.pair_key)}`, "high-mag (click 2)",
    click => { state.high = click; refreshPreview(); },
  );
  imagesRow.appendChild(lowWrap);
  imagesRow.appendChild(highWrap);
  clickBody.appendChild(imagesRow);
  clickBody.appendChild(status);

  function setStatus(text, kind) {
    status.textContent = text;
    status.className = "anchor-status" + (kind ? " " + kind : "");
  }

  async function refreshPreview() {
    lowWrap.hideBox();
    lastPreview = null;
    applyBtn.disabled = true;
    if (!(state.low && state.high)) {
      setStatus("Click the same point on the other image.", "");
      return;
    }
    const seq = ++previewSeq;
    setStatus("Checking crop box…", "");
    try {
      const res = await fetch("/api/manual-anchor/preview", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(anchorPayload(item, state)),
      });
      if (!res.ok) throw new Error((await res.text()) || `server responded ${res.status}`);
      const preview = await res.json();
      if (seq !== previewSeq) return;
      lastPreview = preview;
      lowWrap.showBox(preview);
      applyBtn.disabled = !renderPreviewStatus(preview, setStatus);
    } catch (err) {
      if (seq !== previewSeq) return;
      setStatus("Could not check this crop box: " + err.message, "error");
    }
  }

  const onResize = () => {
    if (!panel.isConnected) {
      window.removeEventListener("resize", onResize);
      return;
    }
    if (lastPreview) lowWrap.showBox(lastPreview);
  };
  window.addEventListener("resize", onResize);

  // After a failed Apply the button may only come back if the CURRENT
  // preview is still in bounds -- the operator can have re-clicked while
  // the request was in flight.
  const canApply = () => Boolean(lastPreview && lastPreview.applicable);
  applyBtn.onclick = () => submitManualAnchor(() => anchorPayload(item, state), item, panel, applyBtn, setStatus, canApply);
  clickBody.appendChild(applyBtn);

  const dragBody = buildDragAnchor(item, panel);
  const modeBar = document.createElement("div");
  modeBar.className = "anchor-mode-bar";
  const modes = [["Drag overlay", dragBody], ["Click two points", clickBody]];
  const modeButtons = modes.map(([label, body]) => {
    const btn = document.createElement("button");
    btn.textContent = label;
    btn.onclick = () => {
      modeButtons.forEach(b => b.classList.toggle("active", b === btn));
      modes.forEach(([, other]) => { other.hidden = other !== body; });
      if (body === dragBody) dragBody.start();
    };
    modeBar.appendChild(btn);
    return btn;
  });
  panel.appendChild(modeBar);
  panel.appendChild(dragBody);
  panel.appendChild(clickBody);
  modeButtons[0].click();

  card.appendChild(panel);
}

function describeOverflow(overflow) {
  const parts = [];
  if (overflow.left) parts.push(`${overflow.left}px past the left edge`);
  if (overflow.top) parts.push(`${overflow.top}px past the top edge`);
  if (overflow.right) parts.push(`${overflow.right}px past the right edge`);
  if (overflow.bottom) parts.push(`${overflow.bottom}px past the bottom edge`);
  return parts.join(", ");
}

// Writes the server's verdict on a proposed crop into the status line and
// returns whether Apply may be enabled. Shared by both anchor modes.
function renderPreviewStatus(preview, setStatus) {
  if (preview.in_bounds) {
    const w = preview.box.x_max - preview.box.x_min + 1;
    const h = preview.box.y_max - preview.box.y_min + 1;
    setStatus(`Crop fits: ${w}×${h} px at (${preview.box.x_min}, ${preview.box.y_min}). Ready to apply.`, "ok");
    return true;
  }
  if (preview.applicable) {
    const pct = Math.round(preview.visible_fraction * 100);
    setStatus(
      `Partial crop: the tile runs ${describeOverflow(preview.overflow)}, so only ${pct}% of it ` +
      "exists in the low-mag image. Apply will still produce the tile's full-size crop, filling the " +
      "rest with background padding.", "ok");
    return true;
  }
  setStatus(
    `Too little of the tile is inside the low-mag image (${Math.round(preview.visible_fraction * 100)}%; ` +
    `it runs ${describeOverflow(preview.overflow)}). At least 10% must be visible.`, "error");
  return false;
}

// --- Drag-to-align mode (Unit Q) ------------------------------------------
// The real high-mag image is drawn at tile size (high x scale) over the
// low-mag image. The operator drags it until features line up; it may hang
// past any edge (only the part inside the frame is cropped). Position is
// kept in low-mag SOURCE pixels; display pixels are converted with the
// stage's current on-screen size, so resizing the window keeps it aligned.
const DRAG_KEY_STEP_PX = 1;
const DRAG_SHIFT_MULTIPLIER = 10;
const DRAG_PREVIEW_DEBOUNCE_MS = 120;

function buildDragAnchor(item, panel) {
  const body = document.createElement("div");
  const instructions = document.createElement("div");
  instructions.className = "anchor-instructions";
  instructions.textContent =
    "Drag the translucent high-mag tile over the low-mag image until the features line up. " +
    "Click the image first, then use the arrow keys to nudge (Shift = x10). " +
    "The tile may hang past an edge; only the part inside the frame is cropped.";
  body.appendChild(instructions);

  const controls = document.createElement("div");
  controls.className = "anchor-controls";
  const opacityLabel = document.createElement("label");
  opacityLabel.textContent = "Overlay opacity ";
  const opacity = document.createElement("input");
  opacity.type = "range";
  opacity.className = "anchor-opacity";
  opacity.id = "opacity-" + item.pair_key.slice(0, 12);
  opacity.min = "10";
  opacity.max = "100";
  opacity.value = "50";
  opacityLabel.appendChild(opacity);
  const readout = document.createElement("span");
  const startNote = document.createElement("span");
  controls.appendChild(opacityLabel);
  controls.appendChild(readout);
  controls.appendChild(startNote);
  body.appendChild(controls);

  const row = document.createElement("div");
  row.className = "anchor-images";
  const leftCol = document.createElement("div");
  const rightCol = document.createElement("div");
  leftCol.style.minWidth = "0";
  rightCol.style.minWidth = "0";
  row.appendChild(leftCol);
  row.appendChild(rightCol);

  const stage = document.createElement("div");
  stage.className = "anchor-stage";
  stage.tabIndex = 0;
  const baseImg = document.createElement("img");
  baseImg.className = "anchor-base";
  baseImg.draggable = false;
  baseImg.alt = "low-mag";
  baseImg.src = `/images/low?key=${encodeURIComponent(item.pair_key)}`;
  const tile = document.createElement("img");
  tile.className = "anchor-tile-overlay";
  tile.draggable = false;
  tile.alt = "high-mag tile";
  tile.src = `/images/high?key=${encodeURIComponent(item.pair_key)}`;
  stage.appendChild(baseImg);
  stage.appendChild(tile);
  const leftCap = document.createElement("div");
  leftCap.className = "anchor-caption";
  leftCap.textContent = "low-mag with the high-mag tile overlaid (drag it)";
  leftCol.appendChild(stage);
  leftCol.appendChild(leftCap);

  const refImg = document.createElement("img");
  refImg.className = "anchor-image";
  refImg.style.cursor = "default";
  refImg.alt = "real high-mag capture";
  refImg.src = `/images/high?key=${encodeURIComponent(item.pair_key)}`;
  const cropCanvas = document.createElement("canvas");
  cropCanvas.className = "anchor-crop-canvas";
  const rightCap = document.createElement("div");
  rightCap.className = "anchor-caption";
  rightCap.textContent = "real high-mag capture (top) vs. the low-mag region under the tile (bottom)";
  rightCol.appendChild(refImg);
  rightCol.appendChild(cropCanvas);
  rightCol.appendChild(rightCap);
  body.appendChild(row);

  const status = document.createElement("div");
  status.className = "anchor-status";
  const applyBtn = document.createElement("button");
  applyBtn.className = "anchor-apply-btn";
  applyBtn.textContent = "Apply placement";
  applyBtn.disabled = true;
  body.appendChild(status);
  body.appendChild(applyBtn);

  function setStatus(text, kind) {
    status.textContent = text;
    status.className = "anchor-status" + (kind ? " " + kind : "");
  }

  // state: origin in low-mag source pixels plus the sizes the server reported.
  const state = { x: null, y: null, lowW: 0, lowH: 0, tileW: 0, tileH: 0 };
  let started = false;
  let previewSeq = 0;
  let previewTimer = null;
  let lastPreview = null;

  const scaleX = () => baseImg.getBoundingClientRect().width / state.lowW;
  const scaleY = () => baseImg.getBoundingClientRect().height / state.lowH;

  function drawCrop() {
    const ctx = cropCanvas.getContext("2d");
    const nw = baseImg.naturalWidth;
    const nh = baseImg.naturalHeight;
    if (!ctx || !nw || !state.tileW) return;
    // The image element may be a resized copy of the source, so map source
    // pixels to natural pixels before sampling.
    const kx = nw / state.lowW;
    const ky = nh / state.lowH;
    cropCanvas.width = Math.max(1, Math.round(state.tileW * kx));
    cropCanvas.height = Math.max(1, Math.round(state.tileH * ky));
    ctx.fillStyle = "#0d0e10";
    ctx.fillRect(0, 0, cropCanvas.width, cropCanvas.height);
    const sx0 = Math.max(0, state.x);
    const sy0 = Math.max(0, state.y);
    const sx1 = Math.min(state.lowW, state.x + state.tileW);
    const sy1 = Math.min(state.lowH, state.y + state.tileH);
    if (sx1 <= sx0 || sy1 <= sy0) return;
    ctx.drawImage(
      baseImg, sx0 * kx, sy0 * ky, (sx1 - sx0) * kx, (sy1 - sy0) * ky,
      (sx0 - state.x) * kx, (sy0 - state.y) * ky, (sx1 - sx0) * kx, (sy1 - sy0) * ky);
  }

  function place(x, y) {
    state.x = Math.round(x);
    state.y = Math.round(y);
    const kx = scaleX();
    const ky = scaleY();
    tile.style.left = `${state.x * kx}px`;
    tile.style.top = `${state.y * ky}px`;
    tile.style.width = `${state.tileW * kx}px`;
    tile.style.height = `${state.tileH * ky}px`;
    readout.textContent = `tile origin (${state.x}, ${state.y}) in low-mag pixels`;
    drawCrop();
    schedulePreview();
  }

  function schedulePreview() {
    previewSeq++;  // any request already in flight is now stale
    applyBtn.disabled = true;
    lastPreview = null;
    clearTimeout(previewTimer);
    previewTimer = setTimeout(refreshPreview, DRAG_PREVIEW_DEBOUNCE_MS);
  }

  async function fetchPreview(x, y) {
    const res = await fetch("/api/manual-anchor/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pair_key: item.pair_key, x_min: x, y_min: y }),
    });
    if (!res.ok) throw new Error((await res.text()) || `server responded ${res.status}`);
    return res.json();
  }

  async function refreshPreview() {
    const seq = ++previewSeq;
    try {
      const preview = await fetchPreview(state.x, state.y);
      if (seq !== previewSeq) return;
      lastPreview = preview;
      applyBtn.disabled = !renderPreviewStatus(preview, setStatus);
    } catch (err) {
      if (seq !== previewSeq) return;
      setStatus("Could not check this placement: " + err.message, "error");
    }
  }

  // First use: ask the server for the tile/low sizes (a placement at the
  // origin is a harmless read-only preview), then start from the algorithm's
  // own box when it has one, else the frame centre.
  body.start = async () => {
    if (started) {
      // Re-shown after the other mode: sizes may have changed while hidden.
      if (state.x !== null) place(state.x, state.y);
      return;
    }
    started = true;
    setStatus("Loading…", "");
    try {
      const first = await fetchPreview(0, 0);
      state.lowW = first.low_width;
      state.lowH = first.low_height;
      state.tileW = first.box.x_max - first.box.x_min + 1;
      state.tileH = first.box.y_max - first.box.y_min + 1;
      if (!baseImg.complete) await new Promise(resolve => { baseImg.onload = resolve; baseImg.onerror = resolve; });
      // Start from the neighbour-tile layout suggestion when there is one,
      // else the algorithm's own box, else the frame centre.
      const hasLayout = item.layout_x !== null && item.layout_x !== undefined;
      const guess = item.crop_box;
      startNote.textContent = hasLayout ? "started at the layout suggestion"
        : guess ? "started at the algorithm's crop" : "started at the frame centre";
      place(
        hasLayout ? item.layout_x : guess ? guess.x_min : (state.lowW - state.tileW) / 2,
        hasLayout ? item.layout_y : guess ? guess.y_min : (state.lowH - state.tileH) / 2);
    } catch (err) {
      started = false;
      setStatus("Could not load this pair: " + err.message, "error");
    }
  };

  opacity.oninput = () => { tile.style.opacity = String(Number(opacity.value) / 100); };

  let drag = null;
  stage.addEventListener("pointerdown", e => {
    if (!started || state.x === null) return;
    stage.setPointerCapture(e.pointerId);
    stage.classList.add("dragging");
    stage.focus();
    drag = { px: e.clientX, py: e.clientY, x: state.x, y: state.y };
    e.preventDefault();
  });
  stage.addEventListener("pointermove", e => {
    if (!drag) return;
    place(drag.x + (e.clientX - drag.px) / scaleX(), drag.y + (e.clientY - drag.py) / scaleY());
  });
  const endDrag = () => { drag = null; stage.classList.remove("dragging"); };
  stage.addEventListener("pointerup", endDrag);
  stage.addEventListener("pointercancel", endDrag);
  stage.addEventListener("keydown", e => {
    const dir = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!dir || state.x === null) return;
    const step = DRAG_KEY_STEP_PX * (e.shiftKey ? DRAG_SHIFT_MULTIPLIER : 1) * Math.max(1, Math.round(1 / scaleX()));
    place(state.x + dir[0] * step, state.y + dir[1] * step);
    e.preventDefault();
  });
  const onResize = () => {
    if (!panel.isConnected) {
      window.removeEventListener("resize", onResize);
      return;
    }
    // A hidden stage measures 0x0; re-placing then would collapse the tile.
    if (state.x !== null && baseImg.getBoundingClientRect().width > 0) place(state.x, state.y);
  };
  window.addEventListener("resize", onResize);
  baseImg.addEventListener("load", () => { if (state.x !== null) drawCrop(); });

  const canApply = () => Boolean(lastPreview && lastPreview.applicable);
  applyBtn.onclick = () => submitManualAnchor(
    () => ({ pair_key: item.pair_key, x_min: state.x, y_min: state.y }), item, panel, applyBtn, setStatus, canApply);
  return body;
}

function anchorPayload(item, state) {
  return {
    pair_key: item.pair_key,
    low_click_x: state.low.x, low_click_y: state.low.y,
    low_display_width: state.low.width, low_display_height: state.low.height,
    high_click_x: state.high.x, high_click_y: state.high.y,
    high_display_width: state.high.width, high_display_height: state.high.height,
  };
}

function makeAnchorImage(src, caption, onClick) {
  const wrap = document.createElement("div");
  wrap.className = "anchor-image-wrap";
  const img = document.createElement("img");
  img.className = "anchor-image";
  img.src = src;
  img.alt = caption;
  const marker = document.createElement("div");
  marker.className = "anchor-marker";
  marker.hidden = true;
  const overlay = document.createElement("div");
  overlay.className = "anchor-box-overlay";
  overlay.hidden = true;
  img.addEventListener("click", e => {
    const rect = img.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    marker.style.left = `${x}px`;
    marker.style.top = `${y}px`;
    marker.hidden = false;
    onClick({ x, y, width: rect.width, height: rect.height });
  });
  wrap.appendChild(img);
  wrap.appendChild(overlay);
  wrap.appendChild(marker);
  const cap = document.createElement("div");
  cap.className = "anchor-caption";
  cap.textContent = caption;
  wrap.appendChild(cap);
  // Draws a source-pixel crop box over the image, converted to the image's
  // current on-screen size and clamped to the visible image so a box that
  // runs past an edge still shows where it lands.
  wrap.showBox = preview => {
    const rect = img.getBoundingClientRect();
    const sx = rect.width / preview.low_width;
    const sy = rect.height / preview.low_height;
    const left = Math.max(0, preview.box.x_min * sx);
    const top = Math.max(0, preview.box.y_min * sy);
    const right = Math.min(rect.width, (preview.box.x_max + 1) * sx);
    const bottom = Math.min(rect.height, (preview.box.y_max + 1) * sy);
    overlay.style.left = `${left}px`;
    overlay.style.top = `${top}px`;
    overlay.style.width = `${Math.max(0, right - left)}px`;
    overlay.style.height = `${Math.max(0, bottom - top)}px`;
    overlay.classList.toggle("partial", !preview.in_bounds && preview.applicable);
    overlay.classList.toggle("clipped", !preview.applicable);
    overlay.hidden = false;
  };
  wrap.hideBox = () => { overlay.hidden = true; };
  return wrap;
}

async function submitManualAnchor(getPayload, item, panel, applyBtn, setStatus, canApply) {
  applyBtn.disabled = true;
  const originalText = applyBtn.textContent;
  applyBtn.textContent = "Applying…";
  try {
    const res = await fetch("/api/manual-anchor", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getPayload()),
    });
    if (!res.ok) {
      const detail = await res.text();
      throw new Error(detail || `server responded ${res.status}`);
    }
    panel.remove();
    await loadQueue();
    flashCard(item.pair_key);
  } catch (err) {
    // If the operator re-clicked mid-request, the newer preview's message
    // (e.g. why the crop clips) is the relevant one -- don't overwrite it.
    if (canApply()) setStatus("Could not apply this anchor: " + err.message, "error");
    applyBtn.disabled = !canApply();
    applyBtn.textContent = originalText;
  }
}

// --- Reprocess flagged (Regenerate) pairs -------------------------------

async function runReprocess() {
  const btn = document.getElementById("reprocessBtn");
  const status = document.getElementById("reprocessStatus");
  const originalText = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Reprocessing…";
  status.textContent = "";
  try {
    const res = await fetch("/api/reprocess", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(activeObject ? { sample: activeObject } : {}),
    });
    if (!res.ok) {
      throw new Error(`server responded ${res.status}`);
    }
    const summary = await res.json();
    status.textContent = summary.reprocessed_count === 0
      ? "No pairs are currently flagged Regenerate."
      : `Reprocessed ${summary.reprocessed_count} pair(s): ${summary.changed_count} changed, ` +
        `${summary.auto_marked_manual_needed} unchanged (registration is deterministic) and marked Manual needed.`;
    await loadQueue();
  } catch (err) {
    status.textContent = "Reprocess failed -- is the review app still running?";
  } finally {
    btn.disabled = false;
    btn.textContent = originalText;
  }
}

// Reset every pair to pending. Two-step (click, then confirm within a few
// seconds) with inline feedback instead of a modal; history is kept.
const RESET_CONFIRM_MS = 5000;
let resetConfirmTimer = null;

async function runReset() {
  const btn = document.getElementById("resetBtn");
  const status = document.getElementById("resetStatus");
  if (!btn.classList.contains("confirming")) {
    btn.classList.add("confirming");
    btn.textContent = "Click again to confirm";
    status.textContent = "This returns every reviewed pair of this object to pending (crops are kept).";
    resetConfirmTimer = setTimeout(() => {
      btn.classList.remove("confirming");
      btn.textContent = "Reset this object…";
      status.textContent = "";
    }, RESET_CONFIRM_MS);
    return;
  }
  clearTimeout(resetConfirmTimer);
  btn.classList.remove("confirming");
  btn.disabled = true;
  btn.textContent = "Resetting…";
  try {
    const res = await fetch("/api/reset", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(activeObject ? { sample: activeObject } : {}),
    });
    if (!res.ok) throw new Error(`server responded ${res.status}`);
    const { reset_count } = await res.json();
    status.textContent = reset_count === 0 ? "Nothing to reset: every pair is already pending."
      : `Reset ${reset_count} pair(s) to pending.`;
    await loadQueue();
  } catch (err) {
    status.textContent = "Reset failed: " + err.message;
  } finally {
    btn.disabled = false;
    btn.textContent = "Reset this object…";
  }
}

document.getElementById("resetBtn").onclick = runReset;

// Image size: the CSS width of each image column. The default fills the
// window once at load (two columns side by side); after that the width is a
// fixed CSS size, so browser zoom scales it like any other element. A moved
// slider is remembered per browser when storage allows; "Fit" re-fits.
const IMG_W_MIN = 320;
const IMG_W_MAX = 1600;
// Card padding + border + the gap between the two columns + room for the
// vertical scrollbar (absent while the page is still empty at load).
const CARD_CHROME_PX = 72;
const widthInput = document.getElementById("imgWidth");
function applyImageWidth(value) {
  widthInput.value = String(value);
  document.documentElement.style.setProperty("--img-w", `${value}px`);
  document.getElementById("imgWidthLabel").textContent = `${Math.round(value)}px`;
}
function fitImageWidth() {
  const available = document.getElementById("cards").clientWidth - CARD_CHROME_PX;
  return Math.max(IMG_W_MIN, Math.min(IMG_W_MAX, Math.floor(available / 2)));
}
let savedWidth = 0;
try { savedWidth = Number(localStorage.getItem("imgWidth")); } catch (err) { /* storage unavailable */ }
applyImageWidth(savedWidth >= IMG_W_MIN && savedWidth <= IMG_W_MAX ? savedWidth : fitImageWidth());
widthInput.oninput = () => {
  applyImageWidth(widthInput.value);
  try { localStorage.setItem("imgWidth", widthInput.value); } catch (err) { /* ignore */ }
};
document.getElementById("imgFit").onclick = () => {
  applyImageWidth(fitImageWidth());
  try { localStorage.removeItem("imgWidth"); } catch (err) { /* ignore */ }
};

document.getElementById("reprocessBtn").onclick = runReprocess;
loadQueue();
</script>
</body>
</html>
"""

# Workspace screen: one tab per chosen object (Unit T).
WORKSPACE_JS = r"""
async function refreshTabCounts() {
  const res = await fetch("/api/queue");
  if (!res.ok) return;
  const all = await res.json();
  const pending = {};
  for (const item of all) if (!item.decision) pending[item.sample] = (pending[item.sample] || 0) + 1;
  document.querySelectorAll("#objectTabs .tab").forEach(tab => {
    const n = pending[tab.dataset.object] || 0;
    tab.querySelector(".count").textContent = n ? n + " pending" : "done";
  });
}

function renderObjectTabs() {
  const tabs = document.getElementById("objectTabs");
  tabs.innerHTML = "";
  for (const name of workspaceObjects) {
    const selected = name === activeObject;
    const tab = document.createElement("button");
    tab.type = "button";
    tab.className = "tab";
    tab.setAttribute("role", "tab");
    tab.setAttribute("aria-selected", selected ? "true" : "false");
    tab.dataset.object = name;
    tab.appendChild(document.createTextNode(name));
    const count = document.createElement("span");
    count.className = "count";
    tab.appendChild(count);
    tab.onclick = () => selectObject(name);
    tabs.appendChild(tab);
  }
}

async function selectObject(name) {
  activeObject = name;
  currentFilter = "all";
  document.getElementById("reprocessStatus").textContent = "";
  document.getElementById("resetStatus").textContent = "";
  renderObjectTabs();
  await loadQueue();
}

async function enterWorkspace(objects) {
  showScreen("workspace");
  document.getElementById("changeFolders").onclick = showSetup;
  // The workspace is hidden at load, so the fit measured 0 wide; redo it now.
  if (!(savedWidth >= IMG_W_MIN && savedWidth <= IMG_W_MAX)) applyImageWidth(fitImageWidth());
  workspaceObjects = objects;
  await selectObject(objects.includes(activeObject) ? activeObject : objects[0]);
}
"""


def _splice_setup_flow(page: str) -> str:
    """Wrap the review cards as the 'workspace' screen and put the Unit S/T
    landing flow (review_ui_setup) in front of it."""
    anchors = {
        "css": "</style>",
        "head": "<h1>MagniSynth Crop Review</h1>",
        "cards": '<div id="cards"></div>',
        "boot": "loadQueue();\n</script>",
    }
    for name, needle in anchors.items():
        if page.count(needle) != 1:
            raise RuntimeError(f"review page anchor {name!r} not found exactly once")
    page = page.replace(anchors["css"], SETUP_CSS + OBJECT_CSS + GENERATE_CSS + anchors["css"])
    page = page.replace(
        anchors["head"],
        SETUP_HTML + OBJECT_HTML + GENERATE_HTML + '<div id="screen-workspace" hidden>\n'
        '<div class="workspace-bar"><h1>MagniSynth Crop Review</h1>'
        '<button class="s-btn" id="changeFolders" type="button">Change folders</button>'
        '<button class="s-btn" id="signOut" type="button">Sign out</button></div>\n'
        '<div class="tabs" id="objectTabs" role="tablist" aria-label="Objects"></div>',
    )
    page = page.replace(anchors["cards"], anchors["cards"] + "\n</div>")
    return page.replace(anchors["boot"], SETUP_JS + OBJECT_JS + GENERATE_JS + WORKSPACE_JS + "startApp();\n</script>")


_INDEX_HTML = _splice_setup_flow(_INDEX_HTML)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MagniSynth crop review app (local, single-operator)")
    parser.add_argument("output_root")
    parser.add_argument("input_root")
    parser.add_argument(
        "--decisions-path", default=None,
        help="Defaults to a 'reviews/review_decisions.jsonl' sibling of output_root, "
             "deliberately outside it so review history survives an output_root rerun.",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--bind", default="127.0.0.1", metavar="ADDRESS",
        help="Address to listen on. Anything but loopback is accepted only in passphrase mode "
             "(container platforms forward to the machine's own interface).",
    )
    parser.add_argument(
        "--hosted-host", action="append", default=[], metavar="HOSTNAME",
        help="Hosted mode: public hostname an authenticating reverse proxy forwards to this app "
             "(repeatable). Needs MAGNIPREP_PASSPHRASE in the environment or --actor-header.",
    )
    parser.add_argument(
        "--client-ip-header", default=None, metavar="HEADER",
        help="Passphrase mode: header your proxy sets to the real client address (e.g. X-Forwarded-For), "
             "used to rate-limit wrong guesses per client. Without it all clients share one limit.",
    )
    parser.add_argument(
        "--actor-header", default=None, metavar="HEADER",
        help="Hosted mode: request header the proxy sets to the signed-in reviewer "
             "(e.g. Cf-Access-Authenticated-User-Email). Every decision is attributed to it.",
    )
    parser.add_argument(
        "--cache-root", default=None, metavar="DIR",
        help="Thumbnail/upload-temp cache (default: a 'cache' sibling of output_root). Must be outside the data root.",
    )
    parser.add_argument(
        "--trash-root", default=None, metavar="DIR",
        help="Where deleted objects/images go (default: a 'trash' sibling of output_root). Must be outside the data root.",
    )
    parser.add_argument(
        "--generated-root", default=None, metavar="DIR",
        help="Generate page store (default: a 'generated' sibling of output_root). Must be outside the data root.",
    )
    parser.add_argument(
        "--models-root", default=None, metavar="DIR",
        help="Installed GAN models, one folder per model_card.json (default: a 'models' sibling of output_root).",
    )
    args = parser.parse_args()
    # The passphrase comes from the environment, never an argument (visible in `ps`).
    passphrase = os.environ.get(PASSPHRASE_ENV_VAR) if args.hosted_host else None
    try:
        hosted_config = build_hosted_config(args.hosted_host, args.actor_header, passphrase, args.client_ip_header)
    except ValueError as exc:
        parser.error(str(exc))

    output_root_path = Path(args.output_root)
    decisions_path_arg = (
        Path(args.decisions_path) if args.decisions_path
        else output_root_path.parent / "reviews" / "review_decisions.jsonl"
    )
    if hosted_config is None and args.bind not in LOOPBACK_BIND_HOSTS:
        parser.error("the local app has no login: --bind other than loopback needs hosted mode")
    try:
        server = run_server(
            output_root_path, Path(args.input_root), decisions_path_arg, host=args.bind, port=args.port,
            hosted=hosted_config, cache_root=args.cache_root, trash_root=args.trash_root,
            generated_root=args.generated_root, models_root=args.models_root,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(f"MagniSynth review app running at http://{args.bind}:{server.server_port}/  (Ctrl+C to stop)")
    print(f"Review decisions: {decisions_path_arg}")
    if hosted_config:
        who = "passphrase sign-in" if hosted_config.gate else f"reviewer from header {hosted_config.actor_header!r}"
        print(f"HOSTED mode: serving {sorted(hosted_config.allowed_hosts)}, {who}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

