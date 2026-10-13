"""Unit tests for magniprep.passphrase_gate: the shared-passphrase login
used by hosted mode when no authenticating proxy names the user.

A shared passphrase is a weak control compared with per-user login, so
the pieces that make it tolerable are pinned down here: a minimum length,
salted slow hashing (never the raw secret kept around), server-side
expiring sessions, and a per-client lockout against guessing.
"""
import pytest

from magniprep.passphrase_gate import (
    MAX_SESSIONS,
    SESSION_COOKIE,
    AttemptLimiter,
    PassphraseVerifier,
    SessionStore,
    clean_identity,
    client_key,
    expired_session_cookie,
    session_cookie,
    session_token,
)

PASSPHRASE = "correct horse battery"


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class TestPassphraseVerifier:
    def test_accepts_the_right_passphrase_and_rejects_others(self):
        verifier = PassphraseVerifier(PASSPHRASE)
        assert verifier.verify(PASSPHRASE)
        assert not verifier.verify("correct horse batterz")
        assert not verifier.verify("")
        assert not verifier.verify(PASSPHRASE + " ")

    def test_refuses_a_passphrase_that_is_too_short_to_resist_guessing(self):
        with pytest.raises(ValueError, match="at least"):
            PassphraseVerifier("short")

    def test_oversized_attempts_are_rejected_without_hashing_them(self):
        assert not PassphraseVerifier(PASSPHRASE).verify("x" * 10_000)

    def test_non_string_attempts_are_rejected(self):
        verifier = PassphraseVerifier(PASSPHRASE)
        assert not verifier.verify(None)
        assert not verifier.verify(12345)

    def test_does_not_keep_the_plaintext_anywhere_on_the_object(self):
        verifier = PassphraseVerifier(PASSPHRASE)
        assert PASSPHRASE not in repr(vars(verifier))
        assert PASSPHRASE.encode() not in b"".join(v for v in vars(verifier).values() if isinstance(v, bytes))

    def test_two_verifiers_for_the_same_passphrase_use_different_salts(self):
        assert vars(PassphraseVerifier(PASSPHRASE))["_digest"] != vars(PassphraseVerifier(PASSPHRASE))["_digest"]


class TestSessionStore:
    def test_a_created_session_resolves_to_its_name(self):
        store = SessionStore()
        token = store.create("Ana")
        assert store.lookup(token) == "Ana"

    def test_tokens_are_unguessable_and_unique(self):
        store = SessionStore()
        tokens = {store.create("Ana") for _ in range(50)}
        assert len(tokens) == 50
        assert all(len(t) >= 32 for t in tokens)

    def test_unknown_missing_or_revoked_tokens_resolve_to_nothing(self):
        store = SessionStore()
        token = store.create("Ana")
        store.revoke(token)
        assert store.lookup(token) is None
        assert store.lookup("nope") is None
        assert store.lookup(None) is None

    def test_sessions_expire_after_the_ttl(self):
        clock = FakeClock()
        store = SessionStore(ttl_seconds=60, clock=clock)
        token = store.create("Ana")
        clock.advance(59)
        assert store.lookup(token) == "Ana"
        clock.advance(2)
        assert store.lookup(token) is None

    def test_the_store_is_capped_so_logins_cannot_grow_memory_without_bound(self):
        store = SessionStore()
        first = store.create("first")
        for i in range(MAX_SESSIONS):
            store.create(f"user{i}")
        assert store.lookup(first) is None  # oldest evicted
        assert len(vars(store)["_sessions"]) <= MAX_SESSIONS


class TestAttemptLimiter:
    def test_locks_a_client_out_after_too_many_failures(self):
        limiter = AttemptLimiter(max_failures=3, window_seconds=600, clock=FakeClock())
        for _ in range(3):
            assert limiter.retry_after("1.2.3.4") == 0
            limiter.record_failure("1.2.3.4")
        assert limiter.retry_after("1.2.3.4") > 0

    def test_lockout_lifts_once_the_failures_age_out_of_the_window(self):
        clock = FakeClock()
        limiter = AttemptLimiter(max_failures=3, window_seconds=600, clock=clock)
        for _ in range(3):
            limiter.record_failure("1.2.3.4")
        clock.advance(601)
        assert limiter.retry_after("1.2.3.4") == 0

    def test_retry_after_reports_the_remaining_wait_in_whole_seconds(self):
        clock = FakeClock()
        limiter = AttemptLimiter(max_failures=1, window_seconds=600, clock=clock)
        limiter.record_failure("a")
        clock.advance(100)
        assert limiter.retry_after("a") == 500

    def test_clients_are_limited_independently(self):
        limiter = AttemptLimiter(max_failures=1, window_seconds=600, clock=FakeClock())
        limiter.record_failure("1.2.3.4")
        assert limiter.retry_after("1.2.3.4") > 0
        assert limiter.retry_after("5.6.7.8") == 0

    def test_a_successful_login_clears_that_clients_failures(self):
        limiter = AttemptLimiter(max_failures=2, window_seconds=600, clock=FakeClock())
        limiter.record_failure("a")
        limiter.record_success("a")
        limiter.record_failure("a")
        assert limiter.retry_after("a") == 0


class TestClientKey:
    def test_without_a_configured_header_the_socket_peer_is_the_key(self):
        assert client_key({"X-Forwarded-For": "9.9.9.9"}, "127.0.0.1", None) == "127.0.0.1"

    def test_uses_the_last_entry_of_the_header_because_only_that_one_came_from_our_proxy(self):
        # Earlier entries are whatever the client claimed; the proxy appends
        # the address it actually saw, last.
        headers = {"X-Forwarded-For": "6.6.6.6, 7.7.7.7, 203.0.113.9"}
        assert client_key(headers, "127.0.0.1", "X-Forwarded-For") == "203.0.113.9"

    @pytest.mark.parametrize("bad", ["", "   ", "a\nb", "x" * 100])
    def test_falls_back_to_the_peer_when_the_header_is_unusable(self, bad):
        assert client_key({"X-Forwarded-For": bad}, "127.0.0.1", "X-Forwarded-For") == "127.0.0.1"

    def test_falls_back_to_the_peer_when_the_header_is_absent(self):
        assert client_key({}, "127.0.0.1", "X-Forwarded-For") == "127.0.0.1"


class TestCookies:
    def test_session_cookie_is_locked_down(self):
        cookie = session_cookie("tok123", max_age=3600)
        assert cookie.startswith(f"{SESSION_COOKIE}=tok123")
        for attribute in ("HttpOnly", "Secure", "SameSite=Strict", "Path=/", "Max-Age=3600"):
            assert attribute in cookie

    def test_expired_cookie_clears_the_session(self):
        assert "Max-Age=0" in expired_session_cookie()

    def test_token_is_read_back_from_a_cookie_header(self):
        assert session_token(f"other=1; {SESSION_COOKIE}=tok123; x=y") == "tok123"

    @pytest.mark.parametrize("header", [None, "", "garbage", "other=1", f"{SESSION_COOKIE}="])
    def test_missing_or_malformed_cookie_headers_yield_no_token(self, header):
        assert session_token(header) is None


class TestCleanIdentity:
    def test_strips_and_returns_a_reasonable_name(self):
        assert clean_identity("  Ana Lopez ", 60) == "Ana Lopez"

    @pytest.mark.parametrize("bad", [None, 5, "", "   ", "a\nb", "a\x00b", "a\x7fb", "x" * 61])
    def test_rejects_blank_non_string_control_character_or_oversized_values(self, bad):
        # A newline in a name would let one person forge extra lines in the
        # append-only decisions log.
        assert clean_identity(bad, 60) is None
