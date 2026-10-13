"""Unit tests for magniprep.hosted: the policy for running the review app
behind an authenticating reverse proxy for multiple collaborators.

The app itself has no login. Hosted mode is only safe because (a) it
refuses to start without an identity header a trusted local proxy sets,
and (b) it only ever answers requests addressed to a configured public
hostname. These tests pin both rules down at the policy level; the HTTP
wiring is covered in tests/test_review_app_hosted.py.
"""
import pytest

from magniprep.hosted import (
    HostedConfig,
    actor_from_headers,
    build_hosted_config,
    host_is_allowed,
    origin_is_allowed,
    require_safe_bind,
)

CFG = HostedConfig(allowed_hosts=frozenset({"review.example.com"}), actor_header="X-Reviewer")


class TestBuildHostedConfig:
    def test_returns_none_when_neither_hosts_nor_header_given(self):
        assert build_hosted_config([], None) is None

    def test_refuses_hosts_without_an_identity_header(self):
        # Hosts without an actor header would serve a writable app to the
        # internet with nobody identified -- must fail closed, not run open.
        with pytest.raises(ValueError, match="actor"):
            build_hosted_config(["review.example.com"], None)

    def test_refuses_an_identity_header_without_hosts(self):
        with pytest.raises(ValueError, match="host"):
            build_hosted_config([], "X-Reviewer")

    def test_normalises_hostnames_to_lowercase_without_port_or_whitespace(self):
        cfg = build_hosted_config([" Review.Example.com:443 "], "X-Reviewer")
        assert cfg.allowed_hosts == frozenset({"review.example.com"})

    @pytest.mark.parametrize("bad", ["", "   ", "has space.com", "http://review.example.com", "a/b"])
    def test_rejects_malformed_hostnames(self, bad):
        with pytest.raises(ValueError, match="host"):
            build_hosted_config([bad], "X-Reviewer")


class TestHostIsAllowed:
    def test_accepts_configured_host_with_or_without_port_and_any_case(self):
        assert host_is_allowed("review.example.com", CFG)
        assert host_is_allowed("Review.Example.com:443", CFG)

    def test_refuses_other_hosts(self):
        assert not host_is_allowed("evil.com", CFG)
        assert not host_is_allowed("review.example.com.evil.com", CFG)
        assert not host_is_allowed("", CFG)


class TestOriginIsAllowed:
    def test_accepts_https_origin_of_a_configured_host(self):
        assert origin_is_allowed("https://review.example.com", CFG)

    def test_refuses_plain_http_and_foreign_origins(self):
        assert not origin_is_allowed("http://review.example.com", CFG)
        assert not origin_is_allowed("https://evil.com", CFG)
        assert not origin_is_allowed("null", CFG)


class TestActorFromHeaders:
    def test_returns_the_stripped_header_value(self):
        assert actor_from_headers({"X-Reviewer": "  ana@lab.org "}, CFG) == "ana@lab.org"

    def test_header_lookup_is_case_insensitive(self):
        assert actor_from_headers({"x-reviewer": "ana@lab.org"}, CFG) == "ana@lab.org"

    @pytest.mark.parametrize("value", ["", "   ", "a\nb@lab.org", "a\x00b", "x" * 255])
    def test_returns_none_for_blank_oversized_or_control_character_values(self, value):
        # A forged newline would let one reviewer inject a fake extra line
        # into the JSONL decisions log's actor field.
        assert actor_from_headers({"X-Reviewer": value}, CFG) is None

    def test_returns_none_when_header_missing(self):
        assert actor_from_headers({}, CFG) is None


class TestBuildHostedConfigWithPassphrase:
    PASSPHRASE = "correct horse battery"

    def test_a_passphrase_is_an_alternative_to_the_actor_header(self):
        cfg = build_hosted_config(["review.example.com"], None, passphrase=self.PASSPHRASE)
        assert cfg.actor_header is None
        assert cfg.gate is not None
        assert cfg.gate.verifier.verify(self.PASSPHRASE)

    def test_the_header_mode_has_no_gate(self):
        assert build_hosted_config(["review.example.com"], "X-Reviewer").gate is None

    def test_refuses_both_ways_of_identifying_users_at_once(self):
        # Two overlapping auth mechanisms would leave it unclear which one
        # actually protects the app.
        with pytest.raises(ValueError, match="one way"):
            build_hosted_config(["review.example.com"], "X-Reviewer", passphrase=self.PASSPHRASE)

    def test_refuses_a_passphrase_that_is_too_short(self):
        with pytest.raises(ValueError, match="at least"):
            build_hosted_config(["review.example.com"], None, passphrase="short")

    def test_refuses_a_passphrase_without_a_public_host(self):
        with pytest.raises(ValueError, match="host"):
            build_hosted_config([], None, passphrase=self.PASSPHRASE)

    def test_remembers_which_header_carries_the_client_address(self):
        cfg = build_hosted_config(
            ["review.example.com"], None, passphrase=self.PASSPHRASE, client_ip_header="X-Forwarded-For",
        )
        assert cfg.gate.client_ip_header == "X-Forwarded-For"

    def test_actor_from_headers_is_none_in_passphrase_mode(self):
        cfg = build_hosted_config(["review.example.com"], None, passphrase=self.PASSPHRASE)
        assert actor_from_headers({"X-Reviewer": "ana@lab.org"}, cfg) is None


class TestRequireSafeBind:
    GATED = build_hosted_config(["review.example.com"], None, passphrase="correct horse battery")

    @pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost"])
    def test_loopback_is_always_fine(self, host):
        require_safe_bind(host, CFG)
        require_safe_bind(host, self.GATED)

    @pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.5"])
    def test_a_trusted_identity_header_needs_the_proxy_to_be_the_only_client(self, host):
        with pytest.raises(ValueError, match="loopback"):
            require_safe_bind(host, CFG)

    @pytest.mark.parametrize("host", ["0.0.0.0", "::"])
    def test_passphrase_mode_trusts_no_header_for_identity_so_a_platform_proxy_may_reach_it(self, host):
        # Container platforms (Fly.io, Cloud Run, ...) forward to the machine's
        # own interface, never to loopback. The passphrase gate does not trust
        # any request header to decide who someone is, so it may listen there.
        require_safe_bind(host, self.GATED)
