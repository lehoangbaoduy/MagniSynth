"""Unit S follow-up: choosing an object folder from anywhere on disk, not
just under the configured data root, via /api/inspect-path (and /api/run
accepting the resulting absolute selector). The Browse panel itself (its own
unconfined listing) is covered by test_setup_endpoints.py and
test_folder_browser.py -- this file is about the inspect/run wiring for a
folder outside the data root.
"""
import json
import threading
import urllib.error
import urllib.request

import pytest

from magniprep.manifest import write_manifest_json
from magniprep.review_app import run_server


def _touch(root, *rels):
    for rel in rels:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")


class _Server:
    def __init__(self, tmp_path):
        self.input_root = tmp_path / "input"
        self.output_root = tmp_path / "output"
        _touch(self.input_root, "Bee/5x.bmp", "Bee/10x/10x_1.bmp")
        self.server = run_server(self.output_root, self.input_root, tmp_path / "reviews" / "d.jsonl")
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
            return err.code, json.loads(err.read())

    def close(self):
        self.server.shutdown()
        self.thread.join(timeout=5)


class TestInspectPathRoute:
    def test_inspects_an_arbitrary_absolute_path(self, tmp_path):
        external = tmp_path / "elsewhere" / "Widget"
        _touch(external, "5x.bmp", "10x/10x_1.bmp")
        s = _Server(tmp_path)
        try:
            status, body = s.post("/api/inspect-path", {"path": str(external)})
            assert status == 200 and body["ok"] is True and body["external"] is True
        finally:
            s.close()

    def test_a_path_that_does_not_exist_is_a_400_not_a_crash(self, tmp_path):
        s = _Server(tmp_path)
        try:
            status, _ = s.post("/api/inspect-path", {"path": str(tmp_path / "nope")})
            assert status == 400
        finally:
            s.close()

    def test_a_missing_or_non_string_path_is_rejected(self, tmp_path):
        s = _Server(tmp_path)
        try:
            assert s.post("/api/inspect-path", {})[0] == 400
            assert s.post("/api/inspect-path", {"path": 5})[0] == 400
        finally:
            s.close()


class TestRunAcceptsAbsoluteSelectors:
    def test_an_absolute_selector_can_be_run_end_to_end(self, tmp_path):
        external = tmp_path / "elsewhere" / "Widget"
        _touch(external, "5x.bmp", "10x/10x_1.bmp")

        def runner(sample, input_root, output_root, config, registration_config, chain_config, run_id):
            write_manifest_json([], output_root / sample.name / "5x_to_10x" / "manifest.json")

        s = _Server(tmp_path)
        s.server.run_manager._runner = runner
        try:
            status, body = s.post("/api/run", {"objects": [str(external)]})
            assert status == 200 and body["total"] == 1
            s.server.run_manager.wait(5)
            assert s.get("/api/session")[1]["objects"] == ["Widget"]
        finally:
            s.close()


class TestExternalObjectImagesAndAnchor:
    """Code-review finding (CRITICAL): /images/*, manual-anchor preview and
    apply all resolved item.low_image/high_image against input_root, but
    those paths are only relative to input_root for an in-root sample --
    for an external object they are relative to its own parent."""

    def test_images_are_served_for_an_external_object(self, tmp_path):
        from magniprep.geometry import CropBox
        from magniprep.manifest import ManifestRecord, write_manifest_json
        from magniprep.object_paths import register_external_object

        import cv2
        import numpy as np

        external = tmp_path / "elsewhere" / "Gadget"
        (external / "10x").mkdir(parents=True)
        cv2.imwrite(str(external / "5x.bmp"), np.full((20, 20), 100, dtype=np.uint8))
        cv2.imwrite(str(external / "10x" / "10x_1.bmp"), np.full((20, 20), 100, dtype=np.uint8))
        output_root = tmp_path / "output"
        decisions_path = tmp_path / "reviews" / "d.jsonl"
        rec = ManifestRecord(
            sample="Gadget", low_mag=5, high_mag=10, low_image="Gadget/5x.bmp", high_image="Gadget/10x/10x_1.bmp",
            pair_kind="adjacent", status="out_of_frame", crop_box=CropBox(0, 0, 9, 9), scale=0.5,
            confidence=1.5, confidence_threshold_used=None, registration_method="direct", chain_hops=(),
            chain_intermediate_images=(), reason="r", output_crop_path=None, run_id="r1", pipeline_version="0.1.0",
        )
        write_manifest_json([rec], output_root / "Gadget" / "5x_to_10x" / "manifest.json")
        register_external_object(decisions_path.parent / "external_objects.json", "Gadget", external)

        from magniprep.review_store import compute_pair_key
        key = compute_pair_key("Gadget", 5, 10, "Gadget/10x/10x_1.bmp")

        server = run_server(output_root, tmp_path / "unrelated_input_root", decisions_path)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port
            import urllib.request
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/images/low?key={key}", timeout=5) as resp:
                assert resp.status == 200
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/images/high?key={key}", timeout=5) as resp:
                assert resp.status == 200
        finally:
            server.shutdown()
            thread.join(timeout=5)


class TestExternalNameCollidesWithInRootObject:
    def test_an_external_folder_named_like_an_existing_in_root_object_is_refused(self, tmp_path):
        from magniprep.folder_browser import inspect_absolute_folder

        root = tmp_path / "root"
        _touch(root, "Gadget/5x.bmp", "Gadget/10x/10x_1.bmp")
        external = tmp_path / "elsewhere" / "Gadget"
        _touch(external, "5x.bmp", "10x/10x_1.bmp")
        report = inspect_absolute_folder(root, external)
        assert report["ok"] is False
        assert any(p["code"] == "name_conflict" for p in report["problems"])

    def test_running_such_a_selection_is_refused_not_silently_reused(self, tmp_path):
        from magniprep.manifest import pair_output_dir, write_manifest_json
        from magniprep.run_manager import InvalidSelectionError, RunManager

        root = tmp_path / "root"
        output_root = tmp_path / "output"
        _touch(root, "Gadget/5x.bmp", "Gadget/10x/10x_1.bmp")
        write_manifest_json([], pair_output_dir(output_root, "Gadget", 5, 10) / "manifest.json")
        external = tmp_path / "elsewhere" / "Gadget"
        _touch(external, "5x.bmp", "10x/10x_1.bmp")

        mgr = RunManager(root, output_root, tmp_path / "backups")
        with pytest.raises(InvalidSelectionError):
            mgr.start([str(external)])
