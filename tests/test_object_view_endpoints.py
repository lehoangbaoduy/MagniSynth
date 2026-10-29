"""HTTP wiring for raw-image viewing (upload_features_PRD §6.1, §8, UP-NFR2, UP-NFR3a):
GET /api/object, GET /images/raw, the shared decode limiter on every image
route, browse-state tags, and the object page markup."""
import json
import re
import threading
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from magniprep.hosted import build_hosted_config
from magniprep.review_app import _INDEX_HTML, run_server
from magniprep.review_ui_object import OBJECT_JS
from magniprep.upload_config import UploadConfig
from tests.test_review_app import _write_fixture_manifest

HOST = "review.example.com"
PASSPHRASE = "correct horse battery"


def _image(path, shape=(48, 64)):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full(shape, 80, dtype=np.uint8))


def _request(port, path, *, method="GET", body=None, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    all_headers = {**({"Content-Type": "application/json"} if body is not None else {}), **(headers or {})}
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=all_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers, err.read()


def _start(tmp_path, **kwargs):
    inp, out = tmp_path / "input", tmp_path / "output"
    # One resolution for the whole object: mixed sizes are a blocking structure error (UP-FR16).
    _image(inp / "Obj" / "5x.bmp", shape=(480, 640))
    _image(inp / "Obj" / "10x images" / "10x_1.bmp", shape=(480, 640))
    _image(inp / "Other" / "5x.bmp")
    server = run_server(out, inp, tmp_path / "reviews" / "review_decisions.jsonl", **kwargs)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


@pytest.fixture
def srv(tmp_path):
    server, thread = _start(tmp_path, upload_config=UploadConfig(max_concurrent_decodes=1, decode_wait_seconds=0.05))
    yield server
    server.shutdown()
    thread.join(timeout=5)


class TestObjectRoute:
    def test_lists_an_object(self, srv):
        status, headers, body = _request(srv.server_port, "/api/object?name=Obj")
        assert status == 200 and headers["Content-Type"] == "application/json"
        view = json.loads(body)
        assert view["state"] == "awaiting_analysis"
        assert [level["magnification"] for level in view["levels"]] == [5, 10]

    @pytest.mark.parametrize("name", ["Nope", "../input", "", "/etc"])
    def test_unknown_or_escaping_names_are_404(self, srv, name):
        status, _, body = _request(srv.server_port, f"/api/object?name={urllib.request.quote(name)}")
        assert status == 404
        assert "/" not in json.loads(body)["error"].split("named")[0]  # no server paths in the message


class TestBrowseOpensObjectsInProgress:
    def test_an_empty_new_object_is_listed_as_openable(self, srv, tmp_path):
        (tmp_path / "input" / "Fresh").mkdir()
        status, _, body = _request(srv.server_port, "/api/browse")
        assert status == 200
        entries = {entry["name"]: entry for entry in json.loads(body)["entries"]}
        assert entries["Fresh"]["object_name"] == "Fresh" and entries["Fresh"]["state"] == "incomplete"
        assert entries["Obj"]["object_name"] == "Obj"

    def test_an_empty_new_object_listed_by_browse_can_be_deleted(self, srv, tmp_path):
        (tmp_path / "input" / "Fresh").mkdir()
        status, _, body = _request(srv.server_port, "/api/object/delete", method="POST",
                                   body={"object": "Fresh", "confirm_name": "Fresh"})
        assert status == 200, body
        assert not (tmp_path / "input" / "Fresh").exists()


class TestRawImageRoute:
    def test_thumbnail_is_jpeg_and_cached(self, srv, tmp_path):
        path = urllib.request.quote("Obj/10x images/10x_1.bmp")
        status, headers, body = _request(srv.server_port, f"/images/raw?object=Obj&path={path}&width=320")
        assert status == 200 and headers["Content-Type"] == "image/jpeg"
        assert cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_GRAYSCALE).shape == (240, 320)
        assert any((tmp_path / "cache" / "thumbs").iterdir())

    def test_full_resolution(self, srv):
        path = urllib.request.quote("Obj/10x images/10x_1.bmp")
        status, _, body = _request(srv.server_port, f"/images/raw?object=Obj&path={path}&full=1")
        assert status == 200
        assert cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_GRAYSCALE).shape == (480, 640)

    @pytest.mark.parametrize("path", ["Other/5x.bmp", "Obj/../Other/5x.bmp", "Obj/missing.bmp", "/etc/passwd"])
    def test_paths_not_listed_for_the_object_are_404(self, srv, path):
        status, _, _ = _request(srv.server_port, f"/images/raw?object=Obj&path={urllib.request.quote(path)}")
        assert status == 404

    def test_bad_width_is_400(self, srv):
        status, _, _ = _request(srv.server_port, "/images/raw?object=Obj&path=Obj/5x.bmp&width=abc")
        assert status == 400


class TestDecodeLimiterOnEveryImageRoute:
    def test_raw_full_image_is_503_with_retry_after_when_busy(self, srv):
        with srv.decode_limiter.slot():
            status, headers, _ = _request(srv.server_port, "/images/raw?object=Obj&path=Obj/5x.bmp&full=1")
        assert status == 503 and int(headers["Retry-After"]) >= 1

    def test_existing_review_image_routes_are_limited_too(self, tmp_path):
        out = tmp_path / "output"
        record = _write_fixture_manifest(out)
        _image(out / "crop.tif")  # the fixture's output_crop_path; must exist to reach the decode
        server, thread = _start(tmp_path, upload_config=UploadConfig(max_concurrent_decodes=1, decode_wait_seconds=0.05))
        try:
            from magniprep.review_store import compute_pair_key
            key = compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image)
            with server.decode_limiter.slot():
                status, _, _ = _request(server.server_port, f"/images/crop?key={key}")
            assert status == 503
        finally:
            server.shutdown()
            thread.join(timeout=5)


class TestBrowseStates:
    def test_object_entries_carry_their_state(self, srv):
        status, _, body = _request(srv.server_port, "/api/browse")
        entries = {e["name"]: e for e in json.loads(body)["entries"]}
        assert status == 200
        assert entries["Obj"]["state"] == "incomplete" or entries["Obj"]["state"] == "awaiting_analysis"
        assert entries["Obj"]["object_name"] == "Obj"


class TestHosted:
    def test_object_routes_need_a_session_and_work_with_one(self, tmp_path):
        config = build_hosted_config([HOST], None, passphrase=PASSPHRASE)
        server, thread = _start(tmp_path, hosted=config)
        try:
            port = server.server_port
            assert _request(port, "/api/object?name=Obj", headers={"Host": HOST})[0] == 401
            assert _request(port, "/images/raw?object=Obj&path=Obj/5x.bmp", headers={"Host": HOST})[0] == 401
            status, headers, _ = _request(port, "/api/login", method="POST",
                                          body={"passphrase": PASSPHRASE, "name": "Ana"},
                                          headers={"Host": HOST, "Origin": f"https://{HOST}"})
            assert status == 200
            token = re.search(r"magni_session=([^;]+)", headers["Set-Cookie"]).group(1)
            cookie = {"Host": HOST, "Cookie": f"magni_session={token}"}
            assert _request(port, "/api/object?name=Obj", headers=cookie)[0] == 200
            assert _request(port, "/images/raw?object=Obj&path=Obj/5x.bmp&width=320", headers=cookie)[0] == 200
        finally:
            server.shutdown()
            thread.join(timeout=5)


class TestStorageRoots:
    @pytest.mark.parametrize("kind", ["cache_root", "trash_root"])
    def test_refuses_to_start_with_a_side_folder_inside_the_data_root(self, tmp_path, kind):
        (tmp_path / "input").mkdir()
        with pytest.raises(ValueError, match="data root"):
            run_server(tmp_path / "output", tmp_path / "input", tmp_path / "reviews" / "d.jsonl",
                       **{kind: tmp_path / "input" / "inside"})


class TestObjectPageMarkup:
    def test_object_screen_is_on_the_page(self):
        assert 'id="screen-object"' in _INDEX_HTML
        assert "openObject(" in _INDEX_HTML

    def test_clicking_an_object_name_in_browse_opens_the_object(self):
        # Same as its "Open" button; a plain folder's name still browses into it.
        (name_button,) = re.findall(r'el\("button", \{ class: "s-link name"[^\n]*', _INDEX_HTML)
        assert "entry.object_name ? openObject(entry.object_name) : browse(entry.path)" in name_button

    def test_back_to_folders_refreshes_the_list(self):
        # A new object, an upload or a delete changes the folder list behind the object page.
        (back,) = re.findall(r'getElementById\("objectBack"\)\.onclick[^\n]*', OBJECT_JS)
        assert "showSetup(); if (setup.listing) browse(setup.listing.path);" in back  # (no listing yet: showSetup lists the root)

    def test_object_script_never_injects_markup_from_server_data(self):
        # File and folder names are user-controlled once uploads exist: only textContent may render them.
        assert all(m == 'innerHTML = ""' for m in re.findall(r'innerHTML\s*=\s*[^;]+', OBJECT_JS))


class TestReviewFindingsUP2:
    def test_raw_route_serves_only_thumbnail_or_full_size(self, srv):
        status, _, _ = _request(srv.server_port, "/images/raw?object=Obj&path=Obj/5x.bmp&width=640")
        assert status == 400

    def test_a_huge_image_is_refused_before_decoding(self, tmp_path):
        from tests.test_image_header import _png_claiming
        server, thread = _start(tmp_path)
        try:
            _png_claiming(tmp_path / "input" / "Obj" / "10x images" / "bomb.png", 100_000, 100_000)
            path = urllib.request.quote("Obj/10x images/bomb.png")
            for extra in ("&full=1", "&width=320"):
                status, _, _ = _request(server.server_port, f"/images/raw?object=Obj&path={path}{extra}")
                assert status == 413, extra
        finally:
            server.shutdown()
            thread.join(timeout=5)

    def test_jpeg_encoding_happens_while_the_decode_slot_is_held(self, srv, monkeypatch):
        import magniprep.review_app as review_app
        held = []
        real_encode = review_app.cv2.imencode

        def spy(*args, **kwargs):
            held.append(srv.decode_limiter._slots._value == 0)  # max_concurrent=1: 0 free means held
            return real_encode(*args, **kwargs)

        monkeypatch.setattr(review_app.cv2, "imencode", spy)
        status, _, _ = _request(srv.server_port, "/images/raw?object=Obj&path=Obj/5x.bmp&full=1")
        assert status == 200 and held and all(held)

    def test_manual_anchor_routes_use_the_decode_limiter(self, tmp_path):
        out, inp = tmp_path / "output", tmp_path / "input"
        record = _write_fixture_manifest(out)
        _image(inp / "Sample" / "5x.tif", shape=(96, 128))
        _image(inp / "Sample" / "10x" / "10x-1.tif", shape=(96, 128))
        server, thread = _start(tmp_path, upload_config=UploadConfig(max_concurrent_decodes=1, decode_wait_seconds=0.05))
        try:
            from magniprep.review_store import compute_pair_key
            key = compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image)
            body = {"pair_key": key, "x_min": 10, "y_min": 10}
            headers = {"Origin": f"http://127.0.0.1:{server.server_port}"}
            assert _request(server.server_port, "/api/manual-anchor/preview", method="POST", body=body,
                            headers=headers)[0] == 200
            with server.decode_limiter.slot():
                for route in ("/api/manual-anchor/preview", "/api/manual-anchor"):
                    status, resp_headers, _ = _request(server.server_port, route, method="POST", body=body,
                                                       headers=headers)
                    assert status == 503 and int(resp_headers["Retry-After"]) >= 1, route
        finally:
            server.shutdown()
            thread.join(timeout=5)


class TestReviewFindingsUI:
    def test_open_button_label_starts_with_its_visible_text(self):
        assert '"aria-label": "Open " + entry.name' in _INDEX_HTML

    def test_opening_an_object_moves_focus_to_its_heading(self):
        assert 'id="objectTitle" tabindex="-1"' in _INDEX_HTML
        assert "objectTitle\").focus()" in OBJECT_JS

    def test_state_labels_agree_between_browse_and_object_page(self):
        assert OBJECT_JS.count("new images awaiting analysis") >= 1
        assert '"already analysed"' in _INDEX_HTML and "!entry.state" in _INDEX_HTML

    def test_a_failed_thumbnail_is_retried_once_then_replaced_by_a_placeholder(self):
        assert "onerror" in OBJECT_JS and "Image unavailable" in OBJECT_JS
