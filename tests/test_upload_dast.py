"""DAST-style probes of a live server's upload surface (master prompt: scripted probe for path
traversal, oversized and stalled bodies, wrong Content-Type, foreign Origin, missing/replayed session)."""
import json
import re
import socket
import threading
import time
import urllib.parse

import pytest

from magniprep.hosted import build_hosted_config
from magniprep.review_app import run_server
from magniprep.upload_config import UploadConfig
from tests.test_object_mutation_endpoints import HOST, PASSPHRASE, Client, _bmp, _start


@pytest.fixture
def live(tmp_path):
    server, thread = _start(tmp_path, upload_config=UploadConfig(upload_read_timeout_seconds=0.5))
    client = Client(server.server_port)
    client.post_json("/api/object/create", {"name": "Bee"})
    (tmp_path / "secret").mkdir()
    yield server, client, tmp_path
    server.shutdown()
    thread.join(timeout=5)


def _files_outside(tmp_path):
    allowed = {"input", "output", "reviews", "cache", "trash", "secret"}
    return [p for p in tmp_path.iterdir() if p.name not in allowed]


@pytest.mark.parametrize("obj,filename", [
    ("../secret", "x.bmp"), ("Bee/../../secret", "x.bmp"), ("/tmp", "x.bmp"), ("Bee", "../../secret/x.bmp"),
    ("Bee", "..%2F..%2Fsecret%2Fx.bmp"), ("Bee", "x.bmp\x00.png"), ("Bee\x00", "x.bmp"), (".", "x.bmp"),
])
def test_traversal_never_writes_outside_the_object(live, obj, filename):
    server, client, tmp = live
    status, _, _ = client.upload(obj, 5, "overview", filename, _bmp())
    assert status in (400, 404)
    assert not any((tmp / "secret").iterdir())
    assert not _files_outside(tmp)


@pytest.mark.parametrize("length", ["-1", "abc", "1e9", ""])
def test_malformed_content_length_is_refused(live, length):
    server, _, _ = live
    with socket.create_connection(("127.0.0.1", server.server_port), timeout=5) as sock:
        query = urllib.parse.urlencode({"object": "Bee", "level": 5, "role": "overview", "filename": "x.bmp"})
        sock.sendall((f"POST /api/upload?{query} HTTP/1.1\r\nHost: 127.0.0.1:{server.server_port}\r\n"
                      "Content-Type: application/octet-stream\r\n"
                      f"Content-Length: {length}\r\n\r\n").encode())
        reply = sock.recv(200).decode(errors="replace")
    assert reply.split(" ")[1] in ("400", "411", "413")


def test_a_stalled_body_times_out_and_leaves_no_temp_file(live):
    server, _, tmp = live
    with socket.create_connection(("127.0.0.1", server.server_port), timeout=10) as sock:
        query = urllib.parse.urlencode({"object": "Bee", "level": 5, "role": "overview", "filename": "x.bmp"})
        sock.sendall((f"POST /api/upload?{query} HTTP/1.1\r\nHost: 127.0.0.1:{server.server_port}\r\n"
                      f"Origin: http://127.0.0.1:{server.server_port}\r\n"
                      "Content-Type: application/octet-stream\r\nContent-Length: 100000\r\n\r\n").encode() + b"x" * 10)
        start = time.monotonic()
        reply = sock.recv(200).decode(errors="replace")
        assert time.monotonic() - start < 5
    assert reply == "" or reply.split(" ")[1] in ("408", "400")
    time.sleep(0.2)
    assert not list((tmp / "cache" / "incoming").glob("*"))
    assert not (tmp / "input" / "Bee" / "5x.bmp").exists()


def test_a_logged_out_cookie_is_useless(tmp_path):
    server, thread = _start(tmp_path, hosted=build_hosted_config([HOST], None, passphrase=PASSPHRASE))
    try:
        client = Client(server.server_port, host=HOST)
        status, headers, _ = client.post_json("/api/login", {"passphrase": PASSPHRASE, "name": "Ana"})
        token = re.search(r"magni_session=([^;]+)", headers["Set-Cookie"]).group(1)
        session = Client(server.server_port, host=HOST, cookie=token)
        assert session.post_json("/api/object/create", {"name": "Bee"})[0] == 201
        assert session.post_json("/api/logout", {})[0] == 200
        assert session.post_json("/api/object/create", {"name": "Wasp"})[0] == 401
    finally:
        server.shutdown()
        thread.join(timeout=5)
