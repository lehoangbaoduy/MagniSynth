"""HTTP behaviour of the review app in hosted (multi-collaborator) mode.

Real bound server + real HTTP requests, same style as test_review_app.py.
The `Host` header is set explicitly because the server is reached over
127.0.0.1 in tests but over a public hostname behind the proxy in prod.
"""
import json
import threading
import urllib.error
import urllib.request

import pytest

from magniprep.hosted import HostedConfig
from magniprep.review_app import run_server
from magniprep.review_store import compute_pair_key, read_decision_history
from tests.test_review_app import _write_fixture_manifest

HOST = "review.example.com"
ACTOR_HEADER = "X-Reviewer"
CFG = HostedConfig(allowed_hosts=frozenset({HOST}), actor_header=ACTOR_HEADER)


@pytest.fixture
def hosted_server(tmp_path):
    output_root = tmp_path / "output"
    input_root = tmp_path / "input"
    input_root.mkdir()
    decisions_path = tmp_path / "reviews" / "review_decisions.jsonl"
    record = _write_fixture_manifest(output_root)
    server = run_server(output_root, input_root, decisions_path, hosted=CFG)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    pair_key = compute_pair_key(record.sample, record.low_mag, record.high_mag, record.high_image)
    yield {"port": server.server_port, "decisions_path": decisions_path, "pair_key": pair_key}
    server.shutdown()
    thread.join(timeout=5)


def _request(port, path, *, method="GET", body=None, headers=None):
    all_headers = {"Host": HOST, **(headers or {})}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        all_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=all_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


class TestHostedReadAccess:
    def test_serves_requests_addressed_to_the_public_hostname(self, hosted_server):
        status, _ = _request(hosted_server["port"], "/api/queue", headers={ACTOR_HEADER: "ana@lab.org"})
        assert status == 200

    def test_refuses_requests_addressed_to_any_other_host(self, hosted_server):
        status, _ = _request(hosted_server["port"], "/api/queue", headers={"Host": "evil.com"})
        assert status == 403

    def test_session_reports_hosted_and_starts_with_no_folders_chosen(self, hosted_server):
        # Every visitor starts at the folder-selection screen (see
        # test_review_app_hosted_setup), so a fresh session has chosen nothing.
        status, raw = _request(hosted_server["port"], "/api/session")
        session = json.loads(raw)
        assert status == 200
        assert session["hosted"] is True
        assert session["objects"] == []


class TestHostedWrites:
    def test_decision_is_attributed_to_the_proxy_supplied_identity(self, hosted_server):
        status, _ = _request(
            hosted_server["port"], "/api/review", method="POST",
            body={"pair_key": hosted_server["pair_key"], "decision": "accept"},
            headers={ACTOR_HEADER: "ana@lab.org", "Origin": f"https://{HOST}"},
        )
        history = read_decision_history(hosted_server["decisions_path"])
        assert status == 200
        assert [d.actor for d in history] == ["ana@lab.org"]

    def test_write_without_identity_header_is_refused_and_nothing_is_saved(self, hosted_server):
        status, _ = _request(
            hosted_server["port"], "/api/review", method="POST",
            body={"pair_key": hosted_server["pair_key"], "decision": "accept"},
            headers={"Origin": f"https://{HOST}"},
        )
        assert status == 401
        assert not hosted_server["decisions_path"].exists()

    def test_cross_origin_write_is_refused(self, hosted_server):
        status, _ = _request(
            hosted_server["port"], "/api/review", method="POST",
            body={"pair_key": hosted_server["pair_key"], "decision": "accept"},
            headers={ACTOR_HEADER: "ana@lab.org", "Origin": "https://evil.com"},
        )
        assert status == 403
        assert not hosted_server["decisions_path"].exists()


class TestHostedDisabledRoutes:
    @pytest.mark.parametrize("method,path", [
        ("GET", "/api/inspect?path=x"),
        ("POST", "/api/reset"),
        ("POST", "/api/reprocess"),
    ])
    def test_destructive_routes_are_disabled(self, hosted_server, method, path):
        # /api/reset wipes everyone's review state and /api/reprocess burns CPU
        # and rewrites manifests. Neither may be reachable by a collaborator.
        # (/api/browse, /api/inspect-path and /api/run are available but
        # confined to the data root: see test_review_app_hosted_setup.)
        status, _ = _request(
            hosted_server["port"], path, method=method, body={} if method == "POST" else None,
            headers={ACTOR_HEADER: "ana@lab.org", "Origin": f"https://{HOST}"},
        )
        assert status == 403


class TestHostedStartupRules:
    def test_refuses_to_bind_a_non_loopback_address(self, tmp_path):
        # The identity header is only trustworthy when the sole client is a
        # local proxy. Binding 0.0.0.0 would let anyone forge it directly.
        with pytest.raises(ValueError, match="loopback"):
            run_server(tmp_path / "o", tmp_path / "i", tmp_path / "r" / "d.jsonl", host="0.0.0.0", hosted=CFG)

    def test_default_mode_session_is_not_hosted(self, tmp_path):
        output_root = tmp_path / "output"
        _write_fixture_manifest(output_root)
        server = run_server(output_root, tmp_path / "input", tmp_path / "reviews" / "d.jsonl")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/api/session", timeout=5) as resp:
                session = json.loads(resp.read())
        finally:
            server.shutdown()
            thread.join(timeout=5)
        assert session["hosted"] is False


class TestHostedUi:
    def test_page_hides_what_hosted_mode_does_not_offer(self):
        # Reprocess / Reset call routes hosted mode answers with 403, and
        # re-running or browsing above the data root is local-only, so showing
        # them to collaborators would only produce errors. The page learns it
        # is hosted from /api/session.
        from magniprep.review_app import _INDEX_HTML

        assert 'classList.toggle("hosted"' in _INDEX_HTML
        for selector in (".hosted #reprocessBtn", ".hosted #resetBtn", ".hosted .local-only"):
            assert selector in _INDEX_HTML

    def test_hosted_visitors_are_not_dropped_into_the_workspace_and_can_change_folders(self):
        from magniprep.review_app import _INDEX_HTML

        assert "r.body.objects.length && !r.body.hosted" in _INDEX_HTML  # they see the folder choice first
        assert ".hosted #changeFolders" not in _INDEX_HTML  # ...and can come back to it
