"""Background analysis run over the folders the user chose (spec MAGNI-DOM-008, Unit S).

One run at a time. `start` validates every chosen folder with the structure
check, de-duplicates them into DISTINCT objects, then runs the pipeline for
each on a worker thread while `status` can be polled for progress.

Objects that already have results under `output_root` are REUSED, not
re-run: `run_sample` overwrites manifests, which would silently destroy manual
anchors and layout data. An explicit `rerun` is honoured, but the old
manifests are copied to `backup_root` first.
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
from magniprep.discovery import find_sample
from magniprep.folder_browser import inspect_folder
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
    ):
        self._input_root = Path(input_root)
        self._output_root = Path(output_root)
        self._backup_root = Path(backup_root)
        self._config = config or PipelineConfig()
        self._registration_config = registration_config or RegistrationConfig()
        self._chain_config = chain_config or ChainConfig()
        self._runner = runner
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._state = "idle"
        self._objects: list[dict] = []
        self._started = 0.0
        self._finished: float | None = None

    def processed_names(self) -> frozenset[str]:
        """Names of objects that already have a manifest under the output root."""
        if not self._output_root.is_dir():
            return frozenset()
        return frozenset(
            p.parent.parent.relative_to(self._output_root).as_posix()
            for p in self._output_root.glob("**/manifest.json")
        )

    def start(self, objects: list[str], rerun: list[str] | tuple[str, ...] = ()) -> dict:
        with self._lock:
            if self._state == "running":
                raise RunBusyError("an analysis run is already in progress")
        if len(objects) > MAX_OBJECTS_PER_RUN:
            raise InvalidSelectionError(f"too many folders chosen (limit {MAX_OBJECTS_PER_RUN})")
        processed = self.processed_names()
        reports: dict[str, dict] = {}
        for rel in objects:
            report = inspect_folder(self._input_root, rel, processed)
            reports.setdefault(report["name"], report)
        if not reports:
            raise InvalidSelectionError("no folders were chosen")
        invalid = {name: r for name, r in reports.items() if not r["ok"]}
        if invalid:
            raise InvalidSelectionError(
                f"{len(invalid)} chosen folder(s) do not match the expected layout: " + ", ".join(invalid), invalid
            )
        rerun_names = {inspect_folder(self._input_root, rel, processed)["name"] for rel in rerun} & set(reports)
        entries = [
            {"name": name, "state": REUSED if name in processed and name not in rerun_names else QUEUED,
             "error": None, "rerun": name in rerun_names}
            for name in reports
        ]
        with self._lock:
            if self._state == "running":
                raise RunBusyError("an analysis run is already in progress")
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
            sample = find_sample(self._input_root, entry["name"])
            if sample is None:
                raise RuntimeError("folder no longer contains recognisable images")
            self._runner(
                sample, self._input_root, self._output_root,
                self._config, self._registration_config, self._chain_config, run_id,
            )
        except Exception as exc:  # isolate: one bad object must not stop the rest
            # Full detail stays in the server log; the UI gets no server paths.
            print(f"[run_manager] {entry['name']} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            self._set(entry, FAILED, f"{type(exc).__name__} — see the server log for details")
        else:
            self._set(entry, DONE)

    def _backup_manifests(self, name: str, run_id: str) -> None:
        source = self._output_root / name
        for manifest in source.glob("*/manifest.json"):
            target_dir = self._backup_root / run_id / name / manifest.parent.name
            target_dir.mkdir(parents=True, exist_ok=True)
            for filename in ("manifest.json", "manifest_summary.csv"):
                if (manifest.parent / filename).is_file():
                    shutil.copy2(manifest.parent / filename, target_dir / filename)
