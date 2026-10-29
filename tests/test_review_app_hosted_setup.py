"""The folder-selection screen in hosted mode.

Visitors get the same "choose folders" step as the local app, but every route
behind it is confined: browsing and inspecting stay inside the data root, and
"run" can only open objects that were already analysed (no re-runs, no new
pipeline jobs, no paths elsewhere on the server). The local app's versions of
these routes read any directory on disk, which is exactly what must not be
reachable by strangers.
"""
import json
import threading
import urllib.error
import urllib.parse
import urllib.request

import pytest

from magniprep.hosted import HostedConfig, hosted_run_violation
from magniprep.manifest import ManifestRecord, pair_output_dir, write_manifest_json
from magniprep.review_app import run_server

HOST = "review.example.com"
CFG = HostedConfig(allowed_hosts=frozenset({HOST}), actor_header="X-Reviewer")
AUTH = {"X-Reviewer": "ana@lab.org", "Origin": f"https://{HOST}"}


def _touch(root, *rels):
    for rel in rels:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")


@pytest.fixture
def hosted(tmp_path):
    input_root = tmp_path / "input"
    outside = tmp_path / "outside"
    output_root = tmp_path / "output"
    _touch(input_root, "Bee/5x.bmp", "Bee/10x/10x_1.bmp", "Hydrilla/5x.bmp", "Hydrilla/10x/10x_1.bmp", "Junk/notes.txt")
    _touch(outside, "Secret/5x.bmp", "Secret/10x/10x_1.bmp")
    (input_root / "Link").symlink_to(outside, target_is_directory=True)  # an escape attempt planted in the data
    # "Bee" has results already; "Hydrilla" does not.
    write_manifest_json([], pair_output_dir(output_root, "Bee", 5, 10) / "manifest.json")

    def never_called(*args, **kwargs):
        raise AssertionError("hosted mode must never start the pipeline")

    server = run_server(output_root, input_root, tmp_path / "reviews" / "d.jsonl", hosted=CFG, runner=never_called)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield {"port": server.server_port, "input": input_root, "outside": outside, "tmp": tmp_path}
    server.shutdown()
    thread.join(timeout=5)


def _call(env, path, *, method="GET", body=None):
    headers = {"Host": HOST, **AUTH}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"http://127.0.0.1:{env['port']}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        raw = err.read()
        try:
            return err.code, json.loads(raw)
        except ValueError:
            return err.code, {"raw": raw.decode(errors="replace")}


def _browse(env, path=None):
    query = "" if path is None else "?path=" + urllib.parse.quote(str(path), safe="")
    return _call(env, "/api/browse" + query)


class TestConfinedBrowse:
    def test_the_root_listing_shows_the_data_folders_and_nothing_above_them(self, hosted):
        status, listing = _browse(hosted)
        names = {e["name"] for e in listing["entries"]}
        assert status == 200
        assert {"Bee", "Hydrilla", "Junk"} <= names
        assert listing["is_data_root"] is True
        assert listing["parent"] is None  # no way to step up
        assert listing["breadcrumbs"] == []

    def test_a_symlink_that_leads_out_of_the_data_root_is_not_listed(self, hosted):
        _, listing = _browse(hosted)
        assert "Link" not in {e["name"] for e in listing["entries"]}
        assert "Secret" not in json.dumps(listing)

    def test_a_folder_inside_the_root_can_be_opened_and_steps_back_up_to_the_root(self, hosted):
        status, listing = _browse(hosted, hosted["input"] / "Bee")
        assert status == 200
        assert listing["parent"] == str(hosted["input"].resolve())
        assert [c["name"] for c in listing["breadcrumbs"]] == ["Bee"]

    @pytest.mark.parametrize("where", ["tmp", "outside", "link", "etc"])
    def test_paths_outside_the_data_root_are_refused_without_listing_anything(self, hosted, where):
        target = {
            "tmp": hosted["tmp"], "outside": hosted["outside"], "link": hosted["input"] / "Link", "etc": "/etc",
        }[where]
        status, body = _browse(hosted, target)
        assert status == 400
        assert "entries" not in body
        assert "Secret" not in json.dumps(body)


class TestConfinedInspect:
    def test_an_object_inside_the_root_can_be_inspected(self, hosted):
        status, report = _call(hosted, "/api/inspect-path", method="POST", body={"path": str(hosted["input"] / "Bee")})
        assert status == 200
        assert report["name"] == "Bee"

    @pytest.mark.parametrize("where", ["outside_object", "link"])
    def test_anything_outside_the_root_is_refused(self, hosted, where):
        target = hosted["outside"] / "Secret" if where == "outside_object" else hosted["input"] / "Link" / "Secret"
        status, body = _call(hosted, "/api/inspect-path", method="POST", body={"path": str(target)})
        assert status == 400
        assert "absolute_path" not in body


class TestRunOnlyOpensAlreadyAnalysedObjects:
    def test_choosing_an_analysed_object_opens_it_without_running_the_pipeline(self, hosted):
        status, _ = _call(hosted, "/api/run", method="POST", body={"objects": [str(hosted["input"] / "Bee")]})
        assert status == 200
        _, session = _call(hosted, "/api/session")
        assert session["objects"] == ["Bee"]

    def test_a_folder_that_has_not_been_analysed_is_refused_not_run(self, hosted):
        status, body = _call(hosted, "/api/run", method="POST", body={"objects": [str(hosted["input"] / "Hydrilla")]})
        assert status == 400
        assert "analysed" in body["error"]
        _, session = _call(hosted, "/api/session")
        assert session["objects"] == []

    def test_re_running_an_analysis_is_refused(self, hosted):
        bee = str(hosted["input"] / "Bee")
        status, body = _call(hosted, "/api/run", method="POST", body={"objects": [bee], "rerun": [bee]})
        assert status == 400
        assert "re-run" in body["error"].lower()

    def test_a_folder_outside_the_data_root_is_refused(self, hosted):
        status, _ = _call(hosted, "/api/run", method="POST", body={"objects": [str(hosted["outside"] / "Secret")]})
        assert status == 400

    def test_the_session_starts_empty_so_every_visitor_sees_the_folder_choice_first(self, hosted):
        _, session = _call(hosted, "/api/session")
        assert session["objects"] == []
        assert session["hosted"] is True


class TestHostedRunViolationPolicy:
    def test_names_the_first_problem_or_returns_none(self, tmp_path):
        root = tmp_path / "data"
        (root / "Bee").mkdir(parents=True)
        processed = frozenset({"Bee"})
        assert hosted_run_violation(root, processed, [str(root / "Bee")], []) is None
        assert hosted_run_violation(root, processed, ["Bee"], []) is None  # a relative name works too
        assert "re-run" in hosted_run_violation(root, processed, ["Bee"], ["Bee"]).lower()
        assert "analysed" in hosted_run_violation(root, processed, [str(root / "Other")], [])
        assert hosted_run_violation(root, processed, [str(tmp_path)], []) is not None
        assert hosted_run_violation(root, processed, ["../data/Bee/../../etc"], []) is not None
        assert hosted_run_violation(root, processed, [], []) is not None  # nothing chosen


class TestHostedNeverAnalysesNewImages:
    """Security review (UP-4): uploads make an analysed object `new_images`; the
    hosted Run must still only open its results (UP-FR26), never analyse them."""

    def test_an_object_with_new_images_is_opened_not_analysed(self, hosted):
        record = ManifestRecord(
            sample="Bee", low_mag=5, high_mag=10, low_image="Bee/5x.bmp", high_image="Bee/10x/10x_1.bmp",
            pair_kind="adjacent", status="matched", crop_box=None, scale=0.5, confidence=0.9,
            confidence_threshold_used=None, registration_method="pyramid", chain_hops=(),
            chain_intermediate_images=(), reason=None, output_crop_path=None, run_id="r", pipeline_version="v",
        )
        write_manifest_json([record], pair_output_dir(hosted["tmp"] / "output", "Bee", 5, 10) / "manifest.json")
        _touch(hosted["input"], "Bee/10x/10x_2.bmp")
        status, body = _call(hosted, "/api/run", method="POST", body={"objects": [str(hosted["input"] / "Bee")]})
        assert status == 200
        assert [o["state"] for o in body["objects"]] == ["reused"]
