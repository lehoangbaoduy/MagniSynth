"""Generate routes over real HTTP (PRD §8; GAN-FR40, GAN-FR49, GAN-FR50, GAN-NFR9): a fake backend
stands in for PyTorch, so this runs in the no-torch suite too."""
import json
import threading
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from magniprep.hosted import HostedConfig
from magniprep.review_app import run_server
from tests.sync_fixtures import IMAGES, make_object
from tests.test_generate_routes import FakeBackend

GENERATE_GETS = ["/api/generate/models", "/api/generate/status?job_id=x", "/api/generate/list?object=Obj",
                 "/images/generated?id=x&kind=output", "/api/generate/download?id=x&format=png&clean=0",
                 "/api/generate/imports"]
GENERATE_POSTS = ["/api/generate/import?filename=a.png", "/api/generate/start", "/api/generate/cancel",
                  "/api/generate/delete"]


def _serve(tmp_path, loader, **kwargs):
    make_object(tmp_path, "Obj")
    server = run_server(tmp_path / "output", tmp_path / IMAGES, tmp_path / "reviews" / "d.jsonl",
                        generate_backend_loader=loader, generate_frame=(64, 48), **kwargs)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


@pytest.fixture
def live(tmp_path):
    server, thread = _serve(tmp_path, lambda: FakeBackend())
    yield server.server_port, tmp_path
    server.shutdown()
    thread.join(timeout=5)


def _request(port, path, method="GET", body=None, headers=None, raw=None):
    headers = {"Host": f"127.0.0.1:{port}", **(headers or {})}
    data = raw
    if body is not None:
        data = json.dumps(body).encode()
        headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


def _json(port, path, **kwargs):
    status, _, body = _request(port, path, **kwargs)
    return status, (json.loads(body) if body.startswith(b"{") or body.startswith(b"[") else body)


def _wait_done(port, job):
    for _ in range(200):
        status, state = _json(port, f"/api/generate/status?job_id={job}")
        if state["state"] != "running":
            return state
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_generated_root_inside_the_data_root_is_refused(tmp_path):
    make_object(tmp_path, "Obj")
    with pytest.raises(ValueError, match="generated"):
        run_server(tmp_path / "output", tmp_path / IMAGES, tmp_path / "reviews" / "d.jsonl",
                   generated_root=tmp_path / IMAGES / "generated")


def test_without_a_backend_every_generate_route_is_503(tmp_path):
    server, thread = _serve(tmp_path, lambda: None)
    try:
        port = server.server_port
        for path in GENERATE_GETS:
            assert _request(port, path)[0] == 503, path
        for path in GENERATE_POSTS:
            assert _request(port, path, method="POST", body={})[0] == 503, path
        assert _request(port, "/api/queue")[0] == 200            # nothing else changes
    finally:
        server.shutdown()
        thread.join(timeout=5)


def test_hosted_mode_disables_every_generate_route(tmp_path):
    host = "review.example.com"
    server, thread = _serve(tmp_path, lambda: FakeBackend(),
                            hosted=HostedConfig(allowed_hosts=frozenset({host}), actor_header="X-Reviewer"))
    try:
        port = server.server_port
        for path in GENERATE_GETS:
            assert _request(port, path, headers={"Host": host, "X-Reviewer": "a@b.c"})[0] == 403, path
        for path in GENERATE_POSTS:
            assert _request(port, path, method="POST", body={},
                            headers={"Host": host, "X-Reviewer": "a@b.c", "Origin": f"https://{host}"})[0] == 403
    finally:
        server.shutdown()
        thread.join(timeout=5)


def test_full_flow_object_image(live):
    port, tmp = live
    status, models = _json(port, "/api/generate/models")
    assert status == 200 and models["models"][0]["model_id"] == "x2-test" and models["frame"] == [64, 48]
    status, started = _json(port, "/api/generate/start", method="POST", body={
        "source": {"object": "Obj", "path": "Obj/5x.bmp"}, "from_mag": 5, "to_mag": 10, "model_id": "x2-test",
        "mode": "direct", "box": {"x": 0, "y": 0}})
    assert status == 202, started
    state = _wait_done(port, started["job_id"])
    assert state["state"] == "done"
    gid = state["generation_id"]
    status, listing = _json(port, "/api/generate/list?object=Obj")
    assert status == 200 and [g["id"] for g in listing["generations"]] == [gid]
    status, headers, body = _request(port, f"/images/generated?id={gid}&kind=output")
    assert status == 200 and headers["Content-Type"] == "image/jpeg" and body[:2] == b"\xff\xd8"
    status, headers, body = _request(port, f"/api/generate/download?id={gid}&format=tif&clean=0")
    assert status == 200 and "attachment" in headers["Content-Disposition"] and "GAN_" in headers["Content-Disposition"]
    status, _ = _json(port, "/api/generate/delete", method="POST", body={"id": gid})
    assert status == 200
    assert _json(port, "/api/generate/list?object=Obj")[1]["generations"] == []
    assert not (tmp / IMAGES / "generated").exists() and (tmp / "generated").is_dir()


def test_import_over_octet_stream(live):
    port, _ = live
    ok, buf = cv2.imencode(".png", np.dstack([np.full((48, 64), v, np.uint8) for v in (5, 50, 150)]))
    status, result = _json(port, "/api/generate/import?filename=leaf%2010x.png", method="POST", raw=buf.tobytes(),
                           headers={"Content-Type": "application/octet-stream"})
    assert status == 201 and result["mag"] == 10 and "grayscale" in result["warning"]
    status, imports = _json(port, "/api/generate/imports")
    assert [i["import_id"] for i in imports["imports"]] == [result["import_id"]]
    status, _, body = _request(port, f"/images/generated?id={result['import_id']}&kind=input")
    assert status == 200 and body[:2] == b"\xff\xd8"
    status, _ = _json(port, "/api/generate/import?filename=leaf%2010x.png", method="POST", body={"a": 1})
    assert status == 400                                   # must be octet-stream


def test_writes_keep_the_origin_guard_and_body_limit(live):
    port, _ = live
    status, _, _ = _request(port, "/api/generate/start", method="POST", body={},
                            headers={"Origin": "http://evil.example"})
    assert status == 403
    status, _, _ = _request(port, "/api/generate/start", method="POST", raw=b"{" + b" " * 20000 + b"}",
                            headers={"Content-Type": "application/json"})
    assert status == 400


def test_bad_ids_and_kinds(live):
    port, _ = live
    for path in ("/images/generated?id=../../etc/passwd&kind=output", "/images/generated?id=g0&kind=output",
                 "/api/generate/download?id=..%2F..&format=png&clean=0", "/api/generate/status?job_id=nope"):
        assert _request(port, path)[0] == 404, path
    assert _request(port, "/images/generated?id=g" + "0" * 20 + "&kind=../meta")[0] == 400
