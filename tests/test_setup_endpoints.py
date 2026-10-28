"""HTTP wiring for Unit S (MAGNI-DOM-008): folder browsing, structure check,
analysis run and session routes, plus the setup-screen markup.

The pipeline itself is replaced by a fake runner; run_manager/folder_browser
have their own unit tests, so this covers routing, status codes and
path-safety at the HTTP boundary.
"""
import json
import threading
import urllib.error
import urllib.parse
import urllib.request

import pytest

from magniprep.manifest import pair_output_dir, write_manifest_json
from magniprep.review_app import _INDEX_HTML, run_server


def _touch(root, *rels):
    for rel in rels:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")


def _fake_runner(gate=None):
    def run(sample, input_root, output_root, config, registration_config, chain_config, run_id):
        if gate is not None:
            assert gate.wait(5)
        write_manifest_json([], pair_output_dir(output_root, sample.name, 5, 10) / "manifest.json")
        return []
    return run


class _Server:
    def __init__(self, tmp_path, gate=None):
        self.input_root = tmp_path / "input"
        self.output_root = tmp_path / "output"
        _touch(self.input_root, "Bee/5x.bmp", "Bee/10x/10x_1.bmp", "Hydrilla/5x.bmp", "Hydrilla/10x/10x_1.bmp",
               "Junk/notes.txt")
        self.server = run_server(self.output_root, self.input_root, tmp_path / "reviews" / "d.jsonl",
                                 runner=_fake_runner(gate))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def get(self, path):
        return self._open(urllib.request.Request(self.base + path))

    def post(self, path, payload):
        body = json.dumps(payload).encode()
        return self._open(urllib.request.Request(
            self.base + path, data=body, headers={"Content-Type": "application/json"}, method="POST"))

    def _open(self, req):
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as err:
            raw = err.read()
            try:
                return err.code, json.loads(raw)
            except ValueError:
                return err.code, raw.decode()

    def wait_done(self):
        self.server.run_manager.wait(5)

    def close(self):
        self.server.shutdown()
        self.thread.join(timeout=5)


@pytest.fixture
def srv(tmp_path):
    s = _Server(tmp_path)
    yield s
    s.close()


class TestBrowseAndInspectRoutes:
    def test_browse_lists_the_folders_under_the_data_root(self, srv):
        status, body = srv.get("/api/browse")
        assert status == 200
        assert [(e["name"], e["looks_like_object"]) for e in body["entries"]] == [
            ("Bee", True), ("Hydrilla", True), ("Junk", False)]
        assert body["is_data_root"] is True

    def test_browse_refuses_a_non_absolute_non_empty_path(self, srv):
        # A relative path is refused -- not resolved against the server's own
        # cwd -- while an absolute one is intentionally allowed (below):
        # "Choose folder" (spec MAGNI-DOM-008 follow-up) is deliberately not
        # confined to the data root, same carve-out as /api/inspect-path.
        for bad in ("..", "../..", "relative/path"):
            status, _ = srv.get(f"/api/browse?path={bad}")
            assert status == 400

    def test_browse_can_list_a_folder_outside_the_data_root(self, srv, tmp_path):
        outside = tmp_path / "elsewhere"
        (outside / "Widget").mkdir(parents=True)
        status, body = srv.get(f"/api/browse?path={urllib.parse.quote(str(outside))}")
        assert status == 200
        assert [e["name"] for e in body["entries"]] == ["Widget"]
        assert body["is_data_root"] is False

    def test_the_data_root_itself_is_flagged_when_browsing_its_parent(self, srv):
        status, body = srv.get(f"/api/browse?path={urllib.parse.quote(str(srv.input_root.parent))}")
        assert status == 200
        entry = next(e for e in body["entries"] if e["name"] == srv.input_root.name)
        assert entry["is_data_root"] is True

    def test_inspect_returns_the_structure_report(self, srv):
        status, body = srv.get("/api/inspect?path=Bee")
        assert status == 200 and body["ok"] is True and body["name"] == "Bee"
        assert [l["magnification"] for l in body["levels"]] == [5, 10]

    def test_inspect_reports_a_bad_folder_as_not_ok_rather_than_an_error(self, srv):
        status, body = srv.get("/api/inspect?path=Junk")
        assert status == 200 and body["ok"] is False and body["problems"][0]["code"] == "no_levels"

    def test_inspect_refuses_outside_the_root_missing_params_and_the_root_itself(self, srv):
        assert srv.get("/api/inspect?path=../x")[0] == 400
        assert srv.get("/api/inspect")[0] == 400
        assert srv.get("/api/inspect?path=")[0] == 400
        assert srv.get("/api/inspect?path=nope")[0] == 400


class TestRunRoutes:
    def test_the_session_is_empty_before_any_run(self, srv):
        status, body = srv.get("/api/session")
        assert status == 200 and body["objects"] == [] and body["run"]["state"] == "idle"
        assert srv.get("/api/run/status")[1]["state"] == "idle"

    def test_a_valid_run_starts_reports_progress_and_opens_a_session(self, srv):
        status, body = srv.post("/api/run", {"objects": ["Bee", "Hydrilla", "Bee"]})
        assert status == 200 and body["total"] == 2 and body["state"] in ("running", "done")
        srv.wait_done()
        assert srv.get("/api/run/status")[1]["state"] == "done"
        assert srv.get("/api/session")[1]["objects"] == ["Bee", "Hydrilla"]

    def test_an_invalid_folder_is_rejected_with_its_report_and_nothing_runs(self, srv):
        status, body = srv.post("/api/run", {"objects": ["Bee", "Junk"]})
        assert status == 400 and "Junk" in body["reports"] and body["reports"]["Junk"]["ok"] is False
        assert srv.get("/api/run/status")[1]["state"] == "idle"

    def test_a_path_outside_the_root_is_rejected(self, srv):
        assert srv.post("/api/run", {"objects": ["../etc"]})[0] == 400

    def test_a_malformed_body_is_rejected(self, srv):
        assert srv.post("/api/run", {"objects": "Bee"})[0] == 400
        assert srv.post("/api/run", {})[0] == 400
        assert srv.post("/api/run", {"objects": ["Bee"], "rerun": "Bee"})[0] == 400

    def test_a_second_run_while_one_is_in_progress_is_a_conflict(self, tmp_path):
        gate = threading.Event()
        s = _Server(tmp_path, gate)
        try:
            assert s.post("/api/run", {"objects": ["Bee"]})[0] == 200
            assert s.post("/api/run", {"objects": ["Hydrilla"]})[0] == 409
            assert s.get("/api/run/status")[1]["state"] == "running"
        finally:
            gate.set()
            s.wait_done()
            s.close()

    def test_folders_with_results_are_flagged_as_processed_when_browsing(self, srv):
        srv.post("/api/run", {"objects": ["Bee"]})
        srv.wait_done()
        entries = {e["name"]: e["processed"] for e in srv.get("/api/browse")[1]["entries"]}
        assert entries == {"Bee": True, "Hydrilla": False, "Junk": False}
        assert srv.get("/api/inspect?path=Bee")[1]["already_processed"] is True


class TestSetupScreenMarkup:
    @pytest.mark.parametrize("needle", [
        "Choose folders", "Expected folder layout", "Run analysis", "distinct object",
        'id="screen-setup"', 'id="screen-confirm"', 'id="screen-running"', 'id="screen-workspace"',
        "/api/browse", "/api/inspect", "/api/run", "/api/session", "spinner",
    ])
    def test_the_page_contains_the_setup_flow(self, needle):
        assert needle in _INDEX_HTML


class TestHostAndOriginChecks:
    """DNS-rebinding guard: a page on another origin that rebinds its name to
    127.0.0.1 must not be able to read or drive the app."""

    def _request(self, srv, method, path, headers, body=None):
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", srv.server.server_port, timeout=5)
        conn.putrequest(method, path, skip_host=True)
        for k, v in headers.items():
            conn.putheader(k, v)
        if body is not None:
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders(body)
        resp = conn.getresponse()
        resp.read()
        conn.close()
        return resp.status

    def test_a_foreign_host_header_is_refused(self, srv):
        assert self._request(srv, "GET", "/api/browse", {"Host": "evil.example:80"}) == 403

    def test_local_host_names_are_accepted(self, srv):
        port = srv.server.server_port
        for host in (f"127.0.0.1:{port}", f"localhost:{port}"):
            assert self._request(srv, "GET", "/api/browse", {"Host": host}) == 200

    def test_a_post_from_a_foreign_origin_is_refused(self, srv):
        port = srv.server.server_port
        body = b'{"objects": ["Bee"]}'
        status = self._request(srv, "POST", "/api/run", {
            "Host": f"127.0.0.1:{port}", "Origin": "http://evil.example", "Content-Type": "application/json"}, body)
        assert status == 403
        assert srv.get("/api/run/status")[1]["state"] == "idle"


class TestSymlinksAndErrorText:
    def test_a_symlinked_level_folder_pointing_outside_the_root_is_not_followed(self, tmp_path):
        from magniprep.discovery import discover_sample
        from magniprep.folder_browser import inspect_folder

        root = tmp_path / "root"
        outside = tmp_path / "outside"
        _touch(outside, "secret_1.bmp", "secret_2.bmp")
        _touch(root, "S/5x.bmp")
        (root / "S" / "10x images").symlink_to(outside, target_is_directory=True)
        assert [l.magnification for l in discover_sample(root, root / "S").levels] == [5]
        report = inspect_folder(root, "S")
        listed = [c["name"] for n in report["tree"] for c in n["children"]]
        assert "secret_1.bmp" not in listed and report["ok"] is False

    def test_a_failed_object_reports_the_error_type_not_server_paths(self, tmp_path):
        import threading as _t

        def boom(sample, *args):
            raise FileNotFoundError("/home/secret/dir/x.bmp")

        s = _Server(tmp_path)
        s.server.run_manager._runner = boom
        try:
            s.post("/api/run", {"objects": ["Bee"]})
            s.wait_done()
            error = s.get("/api/run/status")[1]["objects"][0]["error"]
            assert "FileNotFoundError" in error and "/home/secret" not in error
        finally:
            s.close()

    def test_too_many_objects_in_one_run_are_refused(self, srv):
        status, body = srv.post("/api/run", {"objects": [f"Bee{i}" for i in range(500)]})
        assert status == 400 and "too many" in body["error"].lower()


class TestConfirmScreenNewImages:
    """Found in the phase 6 end-to-end run: the confirmation screen called an
    object with new images "already analysed — reuse", although the run
    analyses its new images (UP-FR25). The inspect report now carries the
    object's new-image count, and the screen words it accordingly."""

    def _analysed_bee_with_a_new_image(self, srv):
        from tests.sync_fixtures import record
        write_manifest_json([record("Bee", high="10x/10x_1.bmp")],
                            pair_output_dir(srv.output_root, "Bee", 5, 10) / "manifest.json")
        _touch(srv.input_root, "Bee/10x/10x_2.bmp")

    def test_inspect_reports_how_many_new_images_an_analysed_object_has(self, srv):
        self._analysed_bee_with_a_new_image(srv)
        report = srv.get("/api/inspect?path=Bee")[1]
        assert report["already_processed"] is True and report["new_count"] == 1
        report = srv.post("/api/inspect-path", {"path": str(srv.input_root / "Bee")})[1]
        assert report["new_count"] == 1

    def test_an_object_without_results_has_no_new_count(self, srv):
        assert srv.get("/api/inspect?path=Hydrilla")[1].get("new_count", 0) == 0

    def test_the_confirm_screen_words_new_images_as_analysed_not_reused(self):
        assert "new_count" in _INDEX_HTML
        assert "only these are analysed" in _INDEX_HTML
        assert "await the owner" in _INDEX_HTML
