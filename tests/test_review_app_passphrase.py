"""HTTP behaviour of the review app's passphrase gate (hosted mode with a
shared passphrase instead of an authenticating proxy).

Real bound server and real HTTP, as in test_review_app.py. Cookies are
carried by hand: the session token is read from Set-Cookie and sent back
in a Cookie header, exactly what a browser does.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request

import pytest

from magniprep.hosted import build_hosted_config
from magniprep.login_page import LOGIN_HTML
from magniprep.review_app import _INDEX_HTML, run_server
from magniprep.review_store import compute_pair_key, read_decision_history
from tests.test_review_app import _write_fixture_manifest

HOST = "review.example.com"
PASSPHRASE = "correct horse battery"
ORIGIN = f"https://{HOST}"


@pytest.fixture
def gated(tmp_path):
    output_root = tmp_path / "output"
    input_root = tmp_path / "input"
    input_root.mkdir()
    decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"
    record = _write_fixture_manifest(output_root)
    config = build_hosted_config([HOST], None, passphrase=PASSPHRASE)
    server = run_server(output_root, input_root, decisions_path, hosted=config)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    pair_key = compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image)
    yield {"port": server.server_port, "decisions_path": decisions_path, "pair_key": pair_key}
    server.shutdown()
    thread.join(timeout=5)


def _request(port, path, *, method="GET", body=None, headers=None, token=None):
    all_headers = {"Host": HOST, **(headers or {})}
    if token:
        all_headers["Cookie"] = f"magni_session={token}"
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        all_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=all_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers, err.read()


def _login(port, passphrase=PASSPHRASE, name="Ana"):
    return _request(
        port, "/api/login", method="POST", body={"passphrase": passphrase, "name": name},
        headers={"Origin": ORIGIN},
    )


def _token_from(headers):
    match = re.search(r"magni_session=([^;]+)", headers.get("Set-Cookie", ""))
    return match.group(1) if match else None


def _signed_in(port, name="Ana"):
    status, headers, _ = _login(port, name=name)
    assert status == 200
    return _token_from(headers)


class TestLoginPageGate:
    def test_visitors_without_a_session_get_the_login_page_not_the_app(self, gated):
        status, headers, body = _request(gated["port"], "/")
        text = body.decode()
        assert status == 200
        assert 'id="passphrase"' in text
        assert 'id="cards"' not in text
        assert "no-store" in headers["Cache-Control"]

    @pytest.mark.parametrize("path", ["/api/queue", "/api/session", "/api/history", "/images/crop?key=x", "/api/browse"])
    def test_every_other_route_refuses_visitors_without_a_session(self, gated, path):
        status, _, body = _request(gated["port"], path)
        assert status == 401
        assert b"Sample" not in body

    def test_writes_without_a_session_are_refused_and_nothing_is_saved(self, gated):
        status, _, _ = _request(
            gated["port"], "/api/review", method="POST",
            body={"pair_key": gated["pair_key"], "decision": "accept"}, headers={"Origin": ORIGIN},
        )
        assert status == 401
        assert not gated["decisions_path"].exists()


    def test_the_folder_run_route_refuses_visitors_without_a_session(self, gated):
        status, _, _ = _request(gated["port"], "/api/run", method="POST", body={"objects": ["Sample"]},
                                headers={"Origin": ORIGIN})
        assert status == 401


class TestSigningIn:
    def test_the_right_passphrase_sets_a_locked_down_cookie_and_unlocks_the_app(self, gated):
        status, headers, _ = _login(gated["port"])
        cookie = headers["Set-Cookie"]
        token = _token_from(headers)
        assert status == 200
        for attribute in ("HttpOnly", "Secure", "SameSite=Strict"):
            assert attribute in cookie

        status, _, body = _request(gated["port"], "/", token=token)
        assert status == 200 and 'id="cards"' in body.decode()
        status, _, body = _request(gated["port"], "/api/queue", token=token)
        assert status == 200 and len(json.loads(body)) == 1

    def test_a_wrong_passphrase_is_refused_and_sets_no_cookie(self, gated):
        status, headers, _ = _login(gated["port"], passphrase="not the passphrase")
        assert status == 401
        assert headers.get("Set-Cookie") is None

    @pytest.mark.parametrize("name", ["", "   ", "a\nb", "x" * 61])
    def test_a_usable_name_is_required_to_sign_in(self, gated, name):
        status, headers, _ = _login(gated["port"], name=name)
        assert status == 400
        assert headers.get("Set-Cookie") is None

    def test_a_login_from_another_origin_is_refused(self, gated):
        status, _, _ = _request(
            gated["port"], "/api/login", method="POST",
            body={"passphrase": PASSPHRASE, "name": "Ana"}, headers={"Origin": "https://evil.com"},
        )
        assert status == 403

    def test_session_endpoint_reports_the_signed_in_name(self, gated):
        token = _signed_in(gated["port"], name="Ana")
        _, _, body = _request(gated["port"], "/api/session", token=token)
        session = json.loads(body)
        assert session["gated"] is True
        assert session["user"] == "Ana"
        assert session["hosted"] is True

    def test_signing_out_ends_the_session(self, gated):
        token = _signed_in(gated["port"])
        status, headers, _ = _request(
            gated["port"], "/api/logout", method="POST", body={}, headers={"Origin": ORIGIN}, token=token,
        )
        assert status == 200
        assert "Max-Age=0" in headers["Set-Cookie"]
        assert _request(gated["port"], "/api/queue", token=token)[0] == 401


class TestGuessingProtection:
    def test_five_wrong_guesses_lock_the_client_out_even_for_the_right_passphrase(self, gated):
        for _ in range(5):
            assert _login(gated["port"], passphrase="wrong wrong wrong")[0] == 401
        status, headers, body = _login(gated["port"], passphrase=PASSPHRASE)
        assert status == 429
        assert int(headers["Retry-After"]) > 0
        assert json.loads(body)["retry_after"] > 0


class TestSignedInBehaviour:
    def test_decisions_are_attributed_to_the_self_declared_name_marked_as_a_guest(self, gated):
        token = _signed_in(gated["port"], name="Ana")
        status, _, _ = _request(
            gated["port"], "/api/review", method="POST",
            body={"pair_key": gated["pair_key"], "decision": "accept"}, headers={"Origin": ORIGIN}, token=token,
        )
        assert status == 200
        assert [d.actor for d in read_decision_history(gated["decisions_path"])] == ["guest:Ana"]

    @pytest.mark.parametrize("method,path", [("POST", "/api/reset"), ("POST", "/api/reprocess")])
    def test_the_disabled_routes_stay_disabled_even_when_signed_in(self, gated, method, path):
        token = _signed_in(gated["port"])
        status, _, _ = _request(
            gated["port"], path, method=method, body={} if method == "POST" else None,
            headers={"Origin": ORIGIN}, token=token,
        )
        assert status == 403

    def test_responses_forbid_framing_and_content_sniffing(self, gated):
        token = _signed_in(gated["port"])
        for path, tok in (("/", None), ("/", token), ("/api/queue", token)):
            _, headers, _ = _request(gated["port"], path, token=tok)
            assert headers["X-Frame-Options"] == "DENY"
            assert headers["X-Content-Type-Options"] == "nosniff"


class TestLoginPageMarkup:
    def test_has_labelled_name_and_password_fields(self):
        assert 'type="password"' in LOGIN_HTML
        assert 'autocomplete="current-password"' in LOGIN_HTML
        assert 'for="passphrase"' in LOGIN_HTML and 'for="name"' in LOGIN_HTML
        assert 'role="alert"' in LOGIN_HTML  # errors are announced to screen readers

    def test_renders_server_text_via_textContent_never_innerHTML(self):
        assert "innerHTML" not in LOGIN_HTML

    def test_its_javascript_is_syntactically_valid(self, tmp_path):
        node = shutil.which("node")
        if node is None:
            pytest.skip("node not installed")
        script = re.search(r"<script>(.*?)</script>", LOGIN_HTML, re.S).group(1)
        path = tmp_path / "login.js"
        path.write_text(script)
        result = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr


class TestWorkspaceSignOutButton:
    def test_workspace_has_a_sign_out_button_shown_only_when_gated(self):
        assert 'id="signOut"' in _INDEX_HTML
        assert ".gated #signOut" in _INDEX_HTML
        assert 'classList.toggle("gated"' in _INDEX_HTML


class TestListeningOnAPlatformInterface:
    def test_the_gate_can_listen_beyond_loopback_and_still_demands_the_passphrase(self, tmp_path):
        config = build_hosted_config([HOST], None, passphrase=PASSPHRASE)
        server = run_server(tmp_path / "o", tmp_path / "i", tmp_path / "r" / "d.jsonl", host="0.0.0.0", hosted=config)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            status, _, body = _request(server.server_port, "/api/queue")
            assert status == 401  # reachable, but nothing is served without a session
            status, _, body = _request(server.server_port, "/")
            assert status == 200 and 'id="passphrase"' in body.decode()
        finally:
            server.shutdown()
            thread.join(timeout=5)

    def test_the_cli_refuses_a_wide_bind_without_hosted_mode(self, tmp_path):
        result = subprocess.run(
            [sys.executable, "-m", "magniprep.review_app", str(tmp_path / "o"), str(tmp_path / "i"), "--bind", "0.0.0.0"],
            capture_output=True, text=True, timeout=30, env={**os.environ, "MAGNIPREP_PASSPHRASE": ""},
        )
        assert result.returncode == 2
        assert "needs hosted mode" in result.stderr

    def test_the_cli_refuses_a_wide_bind_with_a_trusted_header(self, tmp_path):
        result = subprocess.run(
            [sys.executable, "-m", "magniprep.review_app", str(tmp_path / "o"), str(tmp_path / "i"), "--bind", "0.0.0.0",
             "--hosted-host", HOST, "--actor-header", "X-Reviewer"],
            capture_output=True, text=True, timeout=30,
        )
        assert result.returncode == 2
        assert "loopback" in result.stderr
