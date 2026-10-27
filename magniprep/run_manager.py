"""Background analysis run over the folders the user chose (spec MAGNI-DOM-008, Unit S).

One run at a time. `start` validates every chosen folder with the structure
check, de-duplicates them into DISTINCT objects, then runs the pipeline for
each on a worker thread while `status` can be polled for progress.

Objects that already have results under `output_root` are REUSED, not
re-run: `run_sample` overwrites manifests, which would silently destroy manual
anchors and layout data. An explicit `rerun` is honoured, but the old
manifests are copied to `backup_root` first. An object with results AND new
images runs the incremental runner instead, which only appends
(upload_features_PRD UP-FR25).
"""
import shutil
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from magniprep.chaining import ChainConfig
from magniprep.config import PipelineConfig
from magniprep.folder_browser import inspect_absolute_folder, inspect_folder
from magniprep.incremental import run_sample_incremental
from magniprep.object_paths import (
    REGISTRY_FILENAME,
    load_registry,
    register_external_object,
    resolve_sample,
    sample_root,
)
from magniprep.object_state import NEW_IMAGES, object_status
from magniprep.pipeline import run_sample
from magniprep.registration import RegistrationConfig

QUEUED, RUNNING, DONE, REUSED, FAILED = "queued", "running", "done", "reused", "failed"
_FINISHED = (DONE, REUSED, FAILED)
MAX_OBJECTS_PER_RUN = 200


class InvalidSelectionError(ValueError):
    """The selection cannot be run; `reports` holds the failing structure checks by object name."""

    def __init__(self, message: str, reports: dict[str, dict] | None = None):
        super().__init__(message)
        self.reports = reports or {}


class RunBusyError(RuntimeError):
    """An analysis run is already in progress."""


class RunManager:
    def __init__(
        self,
        input_root: Path,
        output_root: Path,
        backup_root: Path,
        config: PipelineConfig | None = None,
        registration_config: RegistrationConfig | None = None,
        chain_config: ChainConfig | None = None,
        runner: Callable = run_sample,
        incremental_runner: Callable = run_sample_incremental,
        analyse_new_images: bool = True,
    ):
        self._input_root = Path(input_root)
        self._output_root = Path(output_root)
        self._backup_root = Path(backup_root)
        # A sibling of backup_root, not inside it, so a backup_root cleanup
        # never takes the name->path registry with it.
        self._registry_path = Path(backup_root).parent / REGISTRY_FILENAME
        self._config = config or PipelineConfig()
        self._registration_config = registration_config or RegistrationConfig()
        self._chain_config = chain_config or ChainConfig()
        self._runner = runner
        self._incremental_runner = incremental_runner
        # False on the hosted app, which never runs the pipeline (UP-FR26).
        self._analyse_new_images = analyse_new_images
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._state = "idle"
        self._objects: list[dict] = []
        self._started = 0.0
        self._finished: float | None = None

    @property
    def registry_path(self) -> Path:
        """The external-objects registry this manager reads/writes -- a
        single source of truth so a caller (e.g. review_app.make_handler)
        never has to independently recompute it from backup_root/
        decisions_path and risk the two silently diverging."""
        return self._registry_path

    def processed_names(self) -> frozenset[str]:
        """Names of objects that already have a manifest under the output root."""
        if not self._output_root.is_dir():
            return frozenset()
        return frozenset(
            p.parent.parent.relative_to(self._output_root).as_posix()
            for p in self._output_root.glob("**/manifest.json")
        )

    def _inspect_selector(self, selector: str, processed: frozenset[str], known_external: dict[str, str]) -> dict:
        """A selector is either a path relative to input_root (the in-app
        browser) or an absolute path (the native "Choose folder" picker,
        which may point anywhere on disk)."""
        if Path(selector).is_absolute():
            return inspect_absolute_folder(self._input_root, selector, processed, known_external)
        return inspect_folder(self._input_root, selector, processed)

    def start(self, objects: list[str], rerun: list[str] | tuple[str, ...] = ()) -> dict:
        """Validating, registering any external objects, and launching the
        worker all happen under one lock -- not just the state flip at the
        end -- so two concurrent start() calls (e.g. a double-clicked Run,
        or two browser tabs) can never both pass the "not running" check and
        then race on the same registry file's read-then-write."""
        if len(objects) > MAX_OBJECTS_PER_RUN:
            raise InvalidSelectionError(f"too many folders chosen (limit {MAX_OBJECTS_PER_RUN})")
        if len(rerun) > MAX_OBJECTS_PER_RUN:
            raise InvalidSelectionError(f"too many re-run selections (limit {MAX_OBJECTS_PER_RUN})")
        with self._lock:
            if self._state == "running":
                raise RunBusyError("an analysis run is already in progress")
            processed = self.processed_names()
            known_external = load_registry(self._registry_path)
            reports: dict[str, dict] = {}
            for rel in objects:
                report = self._inspect_selector(rel, processed, known_external)
                reports.setdefault(report["name"], report)
                if report.get("external") and report["ok"]:
                    known_external[report["name"]] = report["absolute_path"]
            if not reports:
                raise InvalidSelectionError("no folders were chosen")
            invalid = {name: r for name, r in reports.items() if not r["ok"]}
            if invalid:
                raise InvalidSelectionError(
                    f"{len(invalid)} chosen folder(s) do not match the expected layout: " + ", ".join(invalid),
                    invalid,
                )
            for name, report in reports.items():
                if report.get("external"):
                    register_external_object(self._registry_path, name, Path(report["absolute_path"]))
            # A rerun selector must resolve AND pass its own structure check
            # to count -- otherwise its bare `name` (which may coincide with
            # an unrelated, validly-chosen object, e.g. two different
            # folders both named "A") could mark that OTHER object for
            # rerun even though the selector actually meant to name never
            # validated at all.
            rerun_names = set()
            for rel in rerun:
                try:
                    rerun_report = self._inspect_selector(rel, processed, known_external)
                except ValueError:
                    continue
                if rerun_report["ok"]:
                    rerun_names.add(rerun_report["name"])
            rerun_names &= set(reports)
            entries = []
            for name in reports:
                incremental = name in processed and name not in rerun_names and self._has_new_images(name)
                reused = name in processed and name not in rerun_names and not incremental
                entries.append({"name": name, "state": REUSED if reused else QUEUED, "error": None,
                                "rerun": name in rerun_names, "incremental": incremental})
            first = next((e for e in entries if e["state"] == QUEUED), None)
            if first is not None:
                first["state"] = RUNNING
            self._objects = entries
            self._started = time.monotonic()
            self._finished = None
            self._state = "running"
            self._thread = threading.Thread(target=self._work, name="magniprep-run", daemon=True)
            self._thread.start()
        return self.status()

    def status(self) -> dict:
        with self._lock:
            if self._state == "idle":
                return {"state": "idle", "total": 0, "completed": 0, "current": None,
                        "elapsed_seconds": 0.0, "objects": []}
            end = self._finished if self._finished is not None else time.monotonic()
            return {
                "state": self._state,
                "total": len(self._objects),
                "completed": sum(1 for o in self._objects if o["state"] in _FINISHED),
                "current": next((o["name"] for o in self._objects if o["state"] == RUNNING), None),
                "elapsed_seconds": round(end - self._started, 1),
                "objects": [{"name": o["name"], "state": o["state"], "error": o["error"]} for o in self._objects],
            }

    def is_busy(self, name: str) -> bool:
        """True while `name` is queued or running in the current analysis run
        (upload_features_PRD UP-FR27: its files must not change under it)."""
        with self._lock:
            return any(o["name"] == name and o["state"] in (QUEUED, RUNNING) for o in self._objects)

    def session_objects(self) -> list[str]:
        """Objects of the latest run that have results, in the order they were chosen."""
        with self._lock:
            return [o["name"] for o in self._objects if o["state"] in (DONE, REUSED)]

    def wait(self, timeout: float | None = None) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(timeout)

    def _set(self, entry: dict, state: str, error: str | None = None) -> None:
        with self._lock:
            entry["state"] = state
            entry["error"] = error

    def _work(self) -> None:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        try:
            for entry in list(self._objects):
                if entry["state"] in (QUEUED, RUNNING):
                    self._run_entry(entry, run_id)
        finally:
            # Always leave a terminal state, or every later start() would be refused as "busy".
            with self._lock:
                for o in self._objects:
                    if o["state"] in (QUEUED, RUNNING):
                        o["state"], o["error"] = FAILED, "run was interrupted"
                runnable = [o for o in self._objects if o["state"] in (DONE, FAILED)]
                all_failed = bool(runnable) and all(o["state"] == FAILED for o in runnable)
                self._state = "failed" if all_failed else "done"
                self._finished = time.monotonic()

    def _run_entry(self, entry: dict, run_id: str) -> None:
        self._set(entry, RUNNING)
        try:
            if entry["rerun"]:
                self._backup_manifests(entry["name"], run_id)
            sample = resolve_sample(self._input_root, entry["name"], self._registry_path)
            if sample is None:
                raise RuntimeError("folder no longer contains recognisable images")
            # The runner reads `<this root>/relative_path` for every image
            # (pipeline.run_sample), and relative_path is only relative to
            # input_root for a sample discovered there -- an external one
            # (chosen via the native folder picker) needs its own parent.
            run_root = sample_root(self._input_root, entry["name"], self._registry_path)
            runner = self._incremental_runner if entry["incremental"] else self._runner
            runner(
                sample, run_root, self._output_root,
                self._config, self._registration_config, self._chain_config, run_id,
            )
        except Exception as exc:  # isolate: one bad object must not stop the rest
            # Full detail stays in the server log; the UI gets no server paths.
            print(f"[run_manager] {entry['name']} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            self._set(entry, FAILED, f"{type(exc).__name__} — see the server log for details")
        else:
            self._set(entry, DONE)

    def _has_new_images(self, name: str) -> bool:
        """Only objects inside the data root can have uploads; any doubt (an
        external object, unreadable results) keeps the safe REUSED answer."""
        if not self._analyse_new_images or name in load_registry(self._registry_path):
            return False
        try:
            return object_status(self._input_root, self._output_root, name).state == NEW_IMAGES
        except (ValueError, OSError):
            return False

    def _backup_manifests(self, name: str, run_id: str) -> None:
        source = self._output_root / name
        for manifest in source.glob("*/manifest.json"):
            target_dir = self._backup_root / run_id / name / manifest.parent.name
            target_dir.mkdir(parents=True, exist_ok=True)
            for filename in ("manifest.json", "manifest_summary.csv"):
                if (manifest.parent / filename).is_file():
                    shutil.copy2(manifest.parent / filename, target_dir / filename)
