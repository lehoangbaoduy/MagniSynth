"""Unit T (MAGNI-DOM-009): the review workspace is scoped to one object at a
time -- queue, reset and reprocess take an object name, and the page shows one
tab per chosen object."""
import json
import threading
import urllib.error
import urllib.parse
import urllib.request

import pytest

from magniprep.geometry import CropBox
from magniprep.manifest import ManifestRecord, write_manifest_json
from magniprep.review_app import _INDEX_HTML, run_server
from magniprep.review_store import compute_pair_key, load_review_queue, save_review

NAMES = ("Bee", "nested/Hydrilla")


def _record(name):
    return ManifestRecord(
        sample=name, low_mag=5, high_mag=10, low_image=f"{name}/5x.tif", high_image=f"{name}/10x/10x-1.tif",
        pair_kind="adjacent", status="skipped_low_confidence", crop_box=CropBox(x_min=0, y_min=0, x_max=9, y_max=9),
        scale=0.5, confidence=1.5, confidence_threshold_used=None, registration_method="direct", chain_hops=(),
        chain_intermediate_images=(), reason="r", output_crop_path="crop.tif", run_id="r1", pipeline_version="0.1.0",
    )


@pytest.fixture
def app(tmp_path):
    output_root, input_root = tmp_path / "output", tmp_path / "input"
    input_root.mkdir()
    for name in NAMES:
        write_manifest_json([_record(name)], output_root / name / "5x_to_10x" / "manifest.json")
    decisions = tmp_path / "reviews" / "d.jsonl"
    server = run_server(output_root, input_root, decisions)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    def call(path, payload=None):
        req = urllib.request.Request(base + path)
        if payload is not None:
            req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read())

    yield call, output_root, decisions
    server.shutdown()
    thread.join(timeout=5)


class TestScopedQueue:
    def test_without_a_sample_the_whole_queue_is_returned(self, app):
        call, _, _ = app
        assert {i["sample"] for i in call("/api/queue")} == set(NAMES)

    def test_a_sample_parameter_returns_only_that_objects_pairs(self, app):
        call, _, _ = app
        assert [i["sample"] for i in call("/api/queue?sample=Bee")] == ["Bee"]
        nested = urllib.parse.quote("nested/Hydrilla", safe="")
        assert [i["sample"] for i in call(f"/api/queue?sample={nested}")] == ["nested/Hydrilla"]

    def test_an_unknown_sample_is_an_empty_queue(self, app):
        call, _, _ = app
        assert call("/api/queue?sample=Nope") == []


class TestScopedReset:
    def test_reset_with_a_sample_leaves_other_objects_reviewed(self, app):
        call, output_root, decisions = app
        for item in load_review_queue(output_root):
            save_review(decisions, item, "accept")
        assert call("/api/reset", {"sample": "Bee"}) == {"reset_count": 1}
        by_sample = {i["sample"]: i["decision"] for i in call("/api/queue")}
        assert by_sample == {"Bee": None, "nested/Hydrilla": "accept"}

    def test_reset_without_a_sample_still_resets_everything(self, app):
        call, output_root, decisions = app
        for item in load_review_queue(output_root):
            save_review(decisions, item, "accept")
        assert call("/api/reset", {}) == {"reset_count": 2}

    def test_a_non_string_sample_is_rejected(self, app):
        call, _, _ = app
        with pytest.raises(urllib.error.HTTPError) as err:
            call("/api/reset", {"sample": 5})
        assert err.value.code == 400


class TestScopedReprocess:
    def test_a_sample_with_nothing_flagged_reprocesses_nothing(self, app):
        call, output_root, decisions = app
        item = next(i for i in load_review_queue(output_root) if i.sample == "Bee")
        save_review(decisions, item, "regenerate", notes="n")
        assert call("/api/reprocess", {"sample": "nested/Hydrilla"})["reprocessed_count"] == 0

    def test_a_non_string_sample_is_rejected(self, app):
        call, _, _ = app
        with pytest.raises(urllib.error.HTTPError) as err:
            call("/api/reprocess", {"sample": ["Bee"]})
        assert err.value.code == 400


class TestWorkspaceTabsMarkup:
    @pytest.mark.parametrize("needle", [
        'role="tablist"', 'setAttribute("role", "tab")', "aria-selected", "/api/queue?sample=", "Reset this object",
        "activeObject", "sample: activeObject", "Change folders",
    ])
    def test_the_page_scopes_the_workspace_to_the_active_object(self, needle):
        assert needle in _INDEX_HTML
