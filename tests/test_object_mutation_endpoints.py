"""HTTP wiring of object mutations (upload_features_PRD §8, UP-FR6-27, UP-FR41) in local and hosted
mode, plus the builder UI markup."""
import http.client
import json
import re
import threading
import urllib.parse

import cv2
import numpy as np
import pytest

from magniprep.hosted import build_hosted_config
from magniprep.review_app import _INDEX_HTML, run_server
from magniprep.review_ui_object import OBJECT_JS
from magniprep.upload_audit import read_audit
from magniprep.upload_config import UploadConfig

HOST = "review.example.com"
PASSPHRASE = "correct horse battery"


def _bmp(value=100, shape=(48, 64)):
    ok, buf = cv2.imencode(".bmp", np.full(shape, value, dtype=np.uint8))
    assert ok
    return buf.tobytes()


class Client:
    def __init__(self, port, host=None, cookie=None):
        self.port, self.host, self.cookie = port, host, cookie

    def _headers(self, extra):
        headers = {"Host": self.host or f"127.0.0.1:{self.port}"}
        headers["Origin"] = f"https://{self.host}" if self.host else f"http://127.0.0.1:{self.port}"
        if self.cookie:
            headers["Cookie"] = f"magni_session={self.cookie}"
        return {**headers, **(extra or {})}

    def send(self, method, path, body=b"", headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request(method, path, body=body, headers=self._headers(headers))
            resp = conn.getresponse()
            raw = resp.read()
            try:
                return resp.status, resp.headers, json.loads(raw) if raw else None
            except ValueError:
                return resp.status, resp.headers, raw.decode(errors="replace")
        finally:
            conn.close()

    def post_json(self, path, payload):
        return self.send("POST", path, json.dumps(payload).encode(), {"Content-Type": "application/json"})

    def upload(self, obj, level, role, filename, data, content_type="application/octet-stream"):
        query = urllib.parse.urlencode({"object": obj, "level": level, "role": role, "filename": filename})
        return self.send("POST", f"/api/upload?{query}", data, {"Content-Type": content_type})


def _start(tmp_path, **kwargs):
    inp, out = tmp_path / "input", tmp_path / "output"
    inp.mkdir()
    server = run_server(out, inp, tmp_path / "reviews" / "review_decisions.jsonl", **kwargs)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


@pytest.fixture
def srv(tmp_path):
    server, thread = _start(tmp_path)
    yield server, Client(server.server_port), tmp_path
    server.shutdown()
    thread.join(timeout=5)


def _build(client):
    assert client.post_json("/api/object/create", {"name": "Bee"})[0] == 201
    assert client.upload("Bee", 5, "overview", "overview.bmp", _bmp())[0] == 201
    assert client.upload("Bee", 10, "image", "10x_1.bmp", _bmp(60))[0] == 201
    assert client.upload("Bee", 10, "image", "10x_2.bmp", _bmp(70))[0] == 201


class TestLocalFlow:
    def test_create_upload_view(self, srv):
        server, client, tmp = srv
        _build(client)
        status, _, view = client.send("GET", "/api/object?name=Bee")
        assert status == 200 and view["state"] == "awaiting_analysis"
        assert [lvl["magnification"] for lvl in view["levels"]] == [5, 10]
        assert view["levels"][1]["images"][0]["uploaded_by"] == "human"

    def test_upload_response_reports_the_stored_image(self, srv):
        _, client, _ = srv
        client.post_json("/api/object/create", {"name": "Bee"})
        status, _, body = client.upload("Bee", 5, "overview", "x.bmp", _bmp())
        assert status == 201 and body["path"] == "Bee/5x.bmp" and body["width"] == 64

    def test_create_refusals(self, srv):
        _, client, _ = srv
        client.post_json("/api/object/create", {"name": "Bee"})
        assert client.post_json("/api/object/create", {"name": "bee"})[0] == 409
        assert client.post_json("/api/object/create", {"name": "../x"})[0] == 400
        assert client.post_json("/api/object/create", {})[0] == 400

    def test_upload_refusals(self, srv):
        _, client, _ = srv
        _build(client)
        assert client.upload("Bee", 10, "image", "10x_1.png", _bmp())[0] == 409  # same stem
        assert client.upload("Bee", 10, "image", "x.bmp", _bmp(), content_type="application/json")[0] == 400
        assert client.upload("Bee", 10, "image", "bad.bmp", b"garbage")[0] == 415
        assert client.upload("Nope", 10, "image", "x.bmp", _bmp())[0] == 404
        assert client.upload("Bee", "ten", "image", "x.bmp", _bmp())[0] == 400

    def test_too_large_is_refused_before_the_body_is_read(self, tmp_path):
        server, thread = _start(tmp_path, upload_config=UploadConfig(max_upload_bytes=1000))
        try:
            client = Client(server.server_port)
            client.post_json("/api/object/create", {"name": "Bee"})
            assert client.upload("Bee", 5, "overview", "x.bmp", b"x" * 2000)[0] == 413
        finally:
            server.shutdown()
            thread.join(timeout=5)

    def test_disk_reserve_is_507(self, srv, monkeypatch):
        server, client, _ = srv
        client.post_json("/api/object/create", {"name": "Bee"})
        usage = type("U", (), {"free": 10})()
        monkeypatch.setattr(server.space_guard, "_disk_usage", lambda _: usage)
        assert client.upload("Bee", 5, "overview", "x.bmp", _bmp())[0] == 507

    def test_busy_object_is_409(self, srv, monkeypatch):
        server, client, _ = srv
        client.post_json("/api/object/create", {"name": "Bee"})
        monkeypatch.setattr(server.run_manager, "is_busy", lambda name: True)
        assert client.upload("Bee", 5, "overview", "x.bmp", _bmp())[0] == 409

    def test_concurrent_same_name_uploads_one_wins(self, srv):
        _, client, tmp = srv
        _build(client)
        results = []

        def go(value):
            results.append(client.upload("Bee", 10, "image", "10x_9.bmp", _bmp(value))[0])

        threads = [threading.Thread(target=go, args=(v,)) for v in (10, 20)]
        [t.start() for t in threads]
        [t.join(10) for t in threads]
        assert sorted(results) == [201, 409]
        assert not list((tmp / "cache" / "incoming").glob("*"))

    def test_delete_exclude_and_delete_object(self, srv):
        _, client, tmp = srv
        _build(client)
        assert client.post_json("/api/object/exclude",
                                {"object": "Bee", "path": "Bee/10x images/10x_2.bmp", "excluded": True})[0] == 200
        assert (tmp / "input" / "Bee" / "10x images" / "!10x_2.bmp").exists()
        assert client.post_json("/api/object/delete-image",
                                {"object": "Bee", "path": "Bee/10x images/!10x_2.bmp"})[0] == 200
        assert client.post_json("/api/object/delete", {"object": "Bee", "confirm_name": "nope"})[0] == 400
        assert client.post_json("/api/object/delete", {"object": "Bee", "confirm_name": "Bee"})[0] == 200
        assert not (tmp / "input" / "Bee").exists()
        assert [e.action for e in read_audit(tmp / "reviews" / "upload_log.jsonl")][-3:] == [
            "exclude", "delete_image", "delete_object"]

    def test_foreign_origin_is_403(self, srv):
        _, client, _ = srv
        status, _, _ = client.send("POST", "/api/object/create", b'{"name": "Bee"}',
                                   {"Content-Type": "application/json", "Origin": "https://evil.example"})
        assert status == 403


class TestHosted:
    def _login(self, port):
        client = Client(port, host=HOST)
        status, headers, _ = client.post_json("/api/login", {"passphrase": PASSPHRASE, "name": "Ana"})
        assert status == 200
        return re.search(r"magni_session=([^;]+)", headers["Set-Cookie"]).group(1)

    def test_guests_need_a_session_and_are_attributed(self, tmp_path):
        server, thread = _start(tmp_path, hosted=build_hosted_config([HOST], None, passphrase=PASSPHRASE))
        try:
            anon = Client(server.server_port, host=HOST)
            assert anon.post_json("/api/object/create", {"name": "Bee"})[0] == 401
            assert anon.upload("Bee", 5, "overview", "x.bmp", _bmp())[0] == 401
            guest = Client(server.server_port, host=HOST, cookie=self._login(server.server_port))
            _build(guest)
            actors = {e.actor for e in read_audit(tmp_path / "reviews" / "upload_log.jsonl")}
            assert actors == {"guest:Ana"}
            status, _, body = guest.post_json("/api/run", {"objects": ["Bee"], "rerun": []})
            assert status == 400 and "owner's machine" in body["error"]
        finally:
            server.shutdown()
            thread.join(timeout=5)


class TestBuilderMarkup:
    def test_new_object_and_upload_controls_exist(self):
        for marker in ('id="newObjectForm"', 'id="objectUpload"', "openNewObject(", "xhr.upload"):
            assert marker in _INDEX_HTML, marker

    def test_publication_notice_on_both_the_form_and_the_upload_panel(self):
        notice = "Images you upload may be published in the project's public dataset."
        assert _INDEX_HTML.count(notice) >= 2

    def test_delete_is_two_step_and_only_for_unlocked_images(self):
        assert "Click again to confirm" in OBJECT_JS
        assert "!image.locked" in OBJECT_JS

    def test_leaving_during_an_upload_warns(self):
        assert "beforeunload" in OBJECT_JS

    def test_server_text_is_never_injected_as_markup(self):
        assert all(m == 'innerHTML = ""' for m in re.findall(r'innerHTML\s*=\s*[^;]+', OBJECT_JS))


class TestReviewFindingsUP3Http:
    def test_starting_a_run_takes_the_write_lock(self, srv, monkeypatch):
        import magniprep.review_app as review_app
        from magniprep.file_lock import output_write_lock
        server, client, tmp = srv
        monkeypatch.setattr(review_app, "WRITE_LOCK_WAIT_SECONDS", 0.2)
        _build(client)
        with output_write_lock(tmp / "output"):
            status, _, _ = client.post_json("/api/run", {"objects": ["Bee"], "rerun": []})
        assert status == 503

    def test_requests_have_a_socket_timeout(self, srv):
        from magniprep.review_app import REQUEST_TIMEOUT_SECONDS
        server, _, _ = srv
        assert server.RequestHandlerClass.timeout == REQUEST_TIMEOUT_SECONDS <= 60

    def test_shutdown_stops_the_maintenance_thread(self, tmp_path):
        server, thread = _start(tmp_path)
        server.shutdown()
        thread.join(timeout=5)
        assert server.maintenance_stop.is_set()

    def test_hosted_guests_are_rate_limited(self, tmp_path):
        server, thread = _start(tmp_path, hosted=build_hosted_config([HOST], None, passphrase=PASSPHRASE),
                                upload_config=UploadConfig(max_changes_per_hour=2))
        try:
            guest = Client(server.server_port, host=HOST, cookie=TestHosted()._login(server.server_port))
            assert guest.post_json("/api/object/create", {"name": "A"})[0] == 201
            assert guest.post_json("/api/object/create", {"name": "B"})[0] == 201
            status, headers, _ = guest.post_json("/api/object/create", {"name": "C"})
            assert status == 429 and int(headers["Retry-After"]) >= 1
        finally:
            server.shutdown()
            thread.join(timeout=5)
