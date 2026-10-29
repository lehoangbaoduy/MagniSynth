"""Tests for magniprep.run_manager (Unit S, MAGNI-DOM-008): the background
analysis run over the folders the user chose.

Real pipeline runs take minutes, so the runner is injected; these tests use a
fake that can be held open to observe progress mid-run.
"""
import threading

import pytest

from magniprep.folder_browser import PathOutsideRootError
from magniprep.manifest import ManifestRecord, pair_output_dir, write_manifest_json
from magniprep.run_manager import InvalidSelectionError, RunBusyError, RunManager


def _touch(root, *rels):
    for rel in rels:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")


class FakeRunner:
    def __init__(self, fail=(), gate=None):
        self.calls = []
        self.fail = set(fail)
        self.gate = gate

    def __call__(self, sample, input_root, output_root, config, registration_config, chain_config, run_id):
        self.calls.append(sample.name)
        if self.gate is not None:
            assert self.gate.wait(5), "test gate never released"
        if sample.name in self.fail:
            raise RuntimeError(f"boom in {sample.name}")
        write_manifest_json([], pair_output_dir(output_root, sample.name, 5, 10) / "manifest.json")
        return []


@pytest.fixture
def env(tmp_path):
    root = tmp_path / "data"
    for name in ("A", "B", "nested/C"):
        _touch(root, f"{name}/5x.bmp", f"{name}/10x/10x_1.bmp")
    _touch(root, "Bad/notes.txt")
    return root, tmp_path / "output", tmp_path / "backups"


def _manager(env, runner):
    root, out, backups = env
    return RunManager(root, out, backups, runner=runner)


class TestStartValidation:
    def test_an_object_that_fails_the_structure_check_starts_nothing(self, env):
        runner = FakeRunner()
        mgr = _manager(env, runner)
        with pytest.raises(InvalidSelectionError) as err:
            mgr.start(["A", "Bad"])
        assert set(err.value.reports) == {"Bad"} and err.value.reports["Bad"]["ok"] is False
        assert runner.calls == [] and mgr.status()["state"] == "idle"

    def test_a_path_outside_the_data_root_is_refused(self, env):
        with pytest.raises(PathOutsideRootError):
            _manager(env, FakeRunner()).start(["../elsewhere"])

    def test_an_empty_selection_is_refused(self, env):
        with pytest.raises(InvalidSelectionError):
            _manager(env, FakeRunner()).start([])

    def test_duplicate_choices_count_as_one_distinct_object(self, env):
        runner = FakeRunner()
        mgr = _manager(env, runner)
        assert mgr.start(["A", "A", "B"])["total"] == 2
        mgr.wait(5)
        assert sorted(runner.calls) == ["A", "B"]


class TestRunProgress:
    def test_status_before_any_run_is_idle(self, env):
        assert _manager(env, FakeRunner()).status() == {
            "state": "idle", "total": 0, "completed": 0, "current": None, "elapsed_seconds": 0.0, "objects": [],
        }

    def test_progress_is_visible_while_running_and_complete_afterwards(self, env):
        gate = threading.Event()
        mgr = _manager(env, FakeRunner(gate=gate))
        started = mgr.start(["A", "B"])
        assert started["state"] == "running" and started["total"] == 2
        live = mgr.status()
        assert live["completed"] == 0 and live["current"] == "A"
        assert [o["state"] for o in live["objects"]] == ["running", "queued"] or [o["state"] for o in live["objects"]] == ["queued", "queued"]
        gate.set()
        mgr.wait(5)
        done = mgr.status()
        assert done["state"] == "done" and done["completed"] == 2 and done["current"] is None
        assert [o["state"] for o in done["objects"]] == ["done", "done"]
        assert done["elapsed_seconds"] >= 0

    def test_a_second_start_while_running_is_refused(self, env):
        gate = threading.Event()
        mgr = _manager(env, FakeRunner(gate=gate))
        mgr.start(["A"])
        with pytest.raises(RunBusyError):
            mgr.start(["B"])
        gate.set()
        mgr.wait(5)

    def test_a_failing_object_does_not_stop_the_others(self, env):
        mgr = _manager(env, FakeRunner(fail={"A"}))
        mgr.start(["A", "B"])
        mgr.wait(5)
        status = mgr.status()
        assert status["state"] == "done"
        states = {o["name"]: o for o in status["objects"]}
        assert states["A"]["state"] == "failed" and "RuntimeError" in states["A"]["error"]
        assert "boom in A" not in states["A"]["error"]  # detail goes to the server log, not to the client
        assert states["B"]["state"] == "done" and states["B"]["error"] is None
        assert mgr.session_objects() == ["B"]

    def test_the_run_is_failed_when_every_object_fails(self, env):
        mgr = _manager(env, FakeRunner(fail={"A", "B"}))
        mgr.start(["A", "B"])
        mgr.wait(5)
        assert mgr.status()["state"] == "failed" and mgr.session_objects() == []

    def test_a_new_run_can_start_after_the_previous_one_finished(self, env):
        mgr = _manager(env, FakeRunner())
        mgr.start(["A"])
        mgr.wait(5)
        assert mgr.start(["B"])["state"] == "running"
        mgr.wait(5)
        assert mgr.session_objects() == ["B"]

    def test_a_nested_object_is_run_under_its_path_name(self, env):
        runner = FakeRunner()
        mgr = _manager(env, runner)
        mgr.start(["nested/C"])
        mgr.wait(5)
        assert runner.calls == ["nested/C"] and mgr.session_objects() == ["nested/C"]


class TestReuseAndRerun:
    def _existing(self, env, name="A"):
        _, out, _ = env
        write_manifest_json([], pair_output_dir(out, name, 5, 10) / "manifest.json")

    def test_an_object_with_results_is_reused_not_re_run(self, env):
        self._existing(env)
        runner = FakeRunner()
        mgr = _manager(env, runner)
        mgr.start(["A", "B"])
        mgr.wait(5)
        assert runner.calls == ["B"]
        assert {o["name"]: o["state"] for o in mgr.status()["objects"]} == {"A": "reused", "B": "done"}
        assert mgr.session_objects() == ["A", "B"]

    def test_a_selection_of_only_reused_objects_finishes_immediately(self, env):
        self._existing(env)
        runner = FakeRunner()
        mgr = _manager(env, runner)
        mgr.start(["A"])
        mgr.wait(5)
        assert runner.calls == [] and mgr.status()["state"] == "done" and mgr.session_objects() == ["A"]

    def test_an_explicit_rerun_runs_again_and_backs_up_the_old_manifests_first(self, env):
        self._existing(env)
        _, out, backups = env
        runner = FakeRunner()
        mgr = _manager(env, runner)
        mgr.start(["A"], rerun=["A"])
        mgr.wait(5)
        assert runner.calls == ["A"]
        saved = list(backups.glob("*/A/5x_to_10x/manifest.json"))
        assert len(saved) == 1

    def test_rerun_of_an_object_not_in_the_selection_is_ignored(self, env):
        runner = FakeRunner()
        mgr = _manager(env, runner)
        mgr.start(["B"], rerun=["A"])
        mgr.wait(5)
        assert runner.calls == ["B"]


class TestRobustness:
    @pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
    def test_a_worker_killed_by_a_non_exception_error_still_ends_the_run(self, env):
        class Fatal(BaseException):
            pass

        def runner(*args):
            raise Fatal()

        mgr = _manager(env, runner)
        mgr.start(["A"])
        mgr.wait(5)
        assert mgr.status()["state"] != "running"
        assert mgr.start(["B"])["total"] == 1  # not stuck busy forever
        mgr.wait(5)

    def test_the_rerun_backup_also_keeps_the_summary_csv(self, env):
        _, out, backups = env
        pair = pair_output_dir(out, "A", 5, 10)
        write_manifest_json([], pair / "manifest.json")
        (pair / "manifest_summary.csv").write_text("x")
        mgr = _manager(env, FakeRunner())
        mgr.start(["A"], rerun=["A"])
        mgr.wait(5)
        assert len(list(backups.glob("*/A/5x_to_10x/manifest_summary.csv"))) == 1


class TestAbsolutePathSelectors:
    """Unit S follow-up: an object can also be chosen by absolute path (the
    native 'Choose folder' picker), not only by a name relative to input_root."""

    def test_an_absolute_selector_outside_the_root_is_named_by_its_basename(self, tmp_path, env):
        _, out, _ = env
        external = tmp_path / "elsewhere" / "Gadget"
        _touch(external, "5x.bmp", "10x/10x_1.bmp")
        runner = FakeRunner()
        mgr = _manager(env, runner)
        mgr.start([str(external)])
        mgr.wait(5)
        assert runner.calls == ["Gadget"]
        assert mgr.session_objects() == ["Gadget"]

    def test_an_external_object_is_registered_so_it_can_be_resolved_later(self, tmp_path, env):
        from magniprep.object_paths import load_registry

        _, out, _ = env
        external = tmp_path / "elsewhere" / "Gadget"
        _touch(external, "5x.bmp", "10x/10x_1.bmp")
        mgr = _manager(env, FakeRunner())
        mgr.start([str(external)])
        mgr.wait(5)
        registry = load_registry(mgr._registry_path)
        assert registry["Gadget"] == str(external.resolve())

    def test_a_conflicting_external_name_is_refused(self, tmp_path, env):
        _, out, _ = env
        first = tmp_path / "a" / "Gadget"
        second = tmp_path / "b" / "Gadget"
        _touch(first, "5x.bmp", "10x/10x_1.bmp")
        _touch(second, "5x.bmp", "10x/10x_1.bmp")
        mgr = _manager(env, FakeRunner())
        mgr.start([str(first)])
        mgr.wait(5)
        with pytest.raises(InvalidSelectionError):
            mgr.start([str(second)])

    def test_an_external_object_already_analysed_is_reused(self, tmp_path, env):
        _, out, _ = env
        external = tmp_path / "elsewhere" / "Gadget"
        _touch(external, "5x.bmp", "10x/10x_1.bmp")
        write_manifest_json([], pair_output_dir(out, "Gadget", 5, 10) / "manifest.json")
        runner = FakeRunner()
        mgr = _manager(env, runner)
        mgr.start([str(external)])
        mgr.wait(5)
        assert runner.calls == []
        assert {o["name"]: o["state"] for o in mgr.status()["objects"]} == {"Gadget": "reused"}

    def test_a_mix_of_relative_and_absolute_selectors_works_in_one_run(self, tmp_path, env):
        root, out, _ = env
        external = tmp_path / "elsewhere" / "Gadget"
        _touch(external, "5x.bmp", "10x/10x_1.bmp")
        runner = FakeRunner()
        mgr = _manager(env, runner)
        mgr.start(["A", str(external)])
        mgr.wait(5)
        assert sorted(runner.calls) == ["A", "Gadget"]

    def test_an_external_rerun_backs_up_its_manifest_by_its_registered_name(self, tmp_path, env):
        _, out, backups = env
        external = tmp_path / "elsewhere" / "Gadget"
        _touch(external, "5x.bmp", "10x/10x_1.bmp")
        write_manifest_json([], pair_output_dir(out, "Gadget", 5, 10) / "manifest.json")
        mgr = _manager(env, FakeRunner())
        mgr.start([str(external)], rerun=[str(external)])
        mgr.wait(5)
        assert len(list(backups.glob("*/Gadget/5x_to_10x/manifest.json"))) == 1

    def test_an_absolute_selector_inside_the_root_is_treated_as_in_root_not_external(self, tmp_path, env):
        """The unconfined Browse panel always sends absolute paths now, even
        for a folder inside input_root -- it must still resolve exactly as
        the relative-selector flow does, and must NOT write a registry entry
        (that registry only exists to resolve names outside input_root)."""
        from magniprep.object_paths import load_registry

        root, out, _ = env
        runner = FakeRunner()
        mgr = _manager(env, runner)
        mgr.start([str((root / "A").resolve())])
        mgr.wait(5)
        assert runner.calls == ["A"]
        assert mgr.session_objects() == ["A"]
        assert load_registry(mgr._registry_path) == {}


class TestRerunSelectorSafety:
    def test_an_invalid_rerun_selector_does_not_accidentally_rerun_a_same_named_valid_object(self, tmp_path, env):
        """A `rerun` selector that itself fails the structure check must
        never be treated as a valid rerun request for a DIFFERENT, validly
        chosen object that happens to share its name."""
        root, out, backups = env
        conflicting_external = tmp_path / "elsewhere" / "A"
        # No recognisable images -- this external "A" fails inspection.
        (conflicting_external).mkdir(parents=True)
        write_manifest_json([], pair_output_dir(out, "A", 5, 10) / "manifest.json")
        mgr = _manager(env, FakeRunner())
        mgr.start(["A"], rerun=[str(conflicting_external)])
        mgr.wait(5)
        assert not list(backups.glob("*/A/**/manifest.json"))
        assert {o["name"]: o["state"] for o in mgr.status()["objects"]} == {"A": "reused"}

    def test_too_many_rerun_selectors_are_refused(self, env):
        from magniprep.run_manager import MAX_OBJECTS_PER_RUN

        mgr = _manager(env, FakeRunner())
        with pytest.raises(InvalidSelectionError):
            mgr.start(["A"], rerun=[f"x{i}" for i in range(MAX_OBJECTS_PER_RUN + 1)])


class TestIncrementalRun:
    """upload_features_PRD UP-FR25: an object with new images runs the incremental
    runner (appending only), never the full one, and needs no Re-run tick."""

    def _analysed(self, env, name="A"):
        _, out, _ = env
        record = ManifestRecord(
            sample=name, low_mag=5, high_mag=10, low_image=f"{name}/5x.bmp", high_image=f"{name}/10x/10x_1.bmp",
            pair_kind="adjacent", status="matched", crop_box=None, scale=0.5, confidence=0.9,
            confidence_threshold_used=None, registration_method="pyramid", chain_hops=(),
            chain_intermediate_images=(), reason=None, output_crop_path=None, run_id="r", pipeline_version="v",
        )
        write_manifest_json([record], pair_output_dir(out, name, 5, 10) / "manifest.json")

    def _manager(self, env, full, incremental):
        root, out, backups = env
        return RunManager(root, out, backups, runner=full, incremental_runner=incremental)

    def test_an_object_with_new_images_runs_incrementally(self, env):
        self._analysed(env)
        _touch(env[0], "A/10x/10x_2.bmp")
        full, incremental = FakeRunner(), FakeRunner()
        mgr = self._manager(env, full, incremental)
        mgr.start(["A"])
        mgr.wait(5)
        assert incremental.calls == ["A"] and full.calls == []
        assert {o["name"]: o["state"] for o in mgr.status()["objects"]} == {"A": "done"}

    def test_an_analysed_object_without_new_images_is_still_reused(self, env):
        self._analysed(env)
        full, incremental = FakeRunner(), FakeRunner()
        mgr = self._manager(env, full, incremental)
        mgr.start(["A"])
        mgr.wait(5)
        assert incremental.calls == [] and full.calls == []
        assert mgr.status()["objects"][0]["state"] == "reused"

    def test_an_explicit_rerun_still_uses_the_full_runner(self, env):
        self._analysed(env)
        _touch(env[0], "A/10x/10x_2.bmp")
        full, incremental = FakeRunner(), FakeRunner()
        mgr = self._manager(env, full, incremental)
        mgr.start(["A"], rerun=["A"])
        mgr.wait(5)
        assert full.calls == ["A"] and incremental.calls == []

    def test_unreadable_results_are_reused_never_run_incrementally(self, env):
        _, out, _ = env
        pair = pair_output_dir(out, "A", 5, 10)
        pair.mkdir(parents=True)
        (pair / "manifest.json").write_text("{broken")
        _touch(env[0], "A/10x/10x_2.bmp")
        full, incremental = FakeRunner(), FakeRunner()
        mgr = self._manager(env, full, incremental)
        mgr.start(["A"])
        mgr.wait(5)
        assert incremental.calls == [] and full.calls == []

    def test_a_manager_that_may_not_analyse_new_images_reuses_them(self, env):
        self._analysed(env)
        _touch(env[0], "A/10x/10x_2.bmp")
        root, out, backups = env
        full, incremental = FakeRunner(), FakeRunner()
        mgr = RunManager(root, out, backups, runner=full, incremental_runner=incremental, analyse_new_images=False)
        mgr.start(["A"])
        mgr.wait(5)
        assert incremental.calls == [] and full.calls == []
        assert mgr.status()["objects"][0]["state"] == "reused"

    def test_an_external_object_never_takes_the_state_of_a_same_named_data_folder(self, tmp_path, env):
        from magniprep.object_paths import register_external_object
        root, _, _ = env
        self._analysed(env)
        _touch(root, "A/10x/10x_2.bmp")  # the data-root "A" has new images; the external "A" is another folder
        _touch(tmp_path / "elsewhere", "A/5x.bmp", "A/10x/10x_1.bmp")
        mgr = self._manager(env, FakeRunner(), FakeRunner())
        register_external_object(mgr.registry_path, "A", tmp_path / "elsewhere" / "A")
        assert mgr._has_new_images("A") is False
