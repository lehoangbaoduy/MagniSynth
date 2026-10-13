"""Shared-passphrase login for hosted mode.

Used when no authenticating proxy names the user. One passphrase is shared
by everyone, so this is a weaker control than per-user login, and the
pieces that make it tolerable live here:

- a minimum passphrase length (a short shared secret falls to guessing);
- the secret is held only as a salted scrypt hash, compared in constant time;
- sessions are random server-side tokens that expire, held in memory (a
  restart signs everyone out);
- a per-client lockout after repeated wrong guesses.

The name a person types at sign-in is self-declared, not verified. It is
recorded as `guest:<name>` so the decisions log never presents it as an
authenticated identity.
"""
import hashlib
import hmac
import os
import secrets
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from http.cookies import CookieError, SimpleCookie
from math import ceil

MIN_PASSPHRASE_LENGTH = 12
MAX_CANDIDATE_LENGTH = 256  # longer attempts are refused before any hashing
MAX_NAME_LENGTH = 60
MAX_CLIENT_KEY_LENGTH = 45  # longest textual IPv6 address
MAX_TRACKED_CLIENTS = 10_000

SESSION_COOKIE = "magni_session"
SESSION_TTL_SECONDS = 12 * 60 * 60
MAX_SESSIONS = 200

MAX_FAILURES = 5
FAILURE_WINDOW_SECONDS = 15 * 60

SCRYPT_N, SCRYPT_R, SCRYPT_P, SCRYPT_KEY_BYTES, SALT_BYTES = 2**14, 8, 1, 32, 16

Clock = Callable[[], float]


class PassphraseVerifier:
    """Holds only a salted slow hash of the passphrase, never the text."""

    def __init__(self, passphrase: str):
        if len(passphrase) < MIN_PASSPHRASE_LENGTH:
            raise ValueError(
                f"passphrase must be at least {MIN_PASSPHRASE_LENGTH} characters; use a few random words"
            )
        self._salt = os.urandom(SALT_BYTES)
        self._digest = self._derive(passphrase)

    def _derive(self, secret: str) -> bytes:
        return hashlib.scrypt(
            secret.encode("utf-8"), salt=self._salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=SCRYPT_KEY_BYTES,
        )

    def verify(self, candidate: object) -> bool:
        if not isinstance(candidate, str) or not candidate or len(candidate) > MAX_CANDIDATE_LENGTH:
            return False
        return hmac.compare_digest(self._derive(candidate), self._digest)


class SessionStore:
    """Random, expiring, server-side sessions. Capped so repeated sign-ins
    cannot grow memory without bound: the oldest is evicted first."""

    def __init__(
        self, ttl_seconds: float = SESSION_TTL_SECONDS, max_sessions: int = MAX_SESSIONS, clock: Clock = time.monotonic,
    ):
        self.ttl_seconds = ttl_seconds
        self._max_sessions = max_sessions
        self._clock = clock
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, tuple[str, float]] = OrderedDict()

    def create(self, name: str) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            now = self._clock()
            for stale in [t for t, (_, expires) in self._sessions.items() if expires <= now]:
                del self._sessions[stale]
            while len(self._sessions) >= self._max_sessions:
                self._sessions.popitem(last=False)
            self._sessions[token] = (name, now + self.ttl_seconds)
        return token

    def lookup(self, token: str | None) -> str | None:
        if not token:
            return None
        with self._lock:
            entry = self._sessions.get(token)
            if entry is None:
                return None
            name, expires = entry
            if expires <= self._clock():
                del self._sessions[token]
                return None
            return name

    def revoke(self, token: str | None) -> None:
        if token:
            with self._lock:
                self._sessions.pop(token, None)


class AttemptLimiter:
    """Sliding window of failed sign-ins per client key."""

    def __init__(
        self, max_failures: int = MAX_FAILURES, window_seconds: float = FAILURE_WINDOW_SECONDS, clock: Clock = time.monotonic,
    ):
        self._max_failures = max_failures
        self._window = window_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._failures: dict[str, deque[float]] = {}

    def _recent(self, key: str) -> deque[float] | None:
        failures = self._failures.get(key)
        if failures is None:
            return None
        cutoff = self._clock() - self._window
        while failures and failures[0] <= cutoff:
            failures.popleft()
        if not failures:
            del self._failures[key]
            return None
        return failures

    def retry_after(self, key: str) -> int:
        """Whole seconds until this client may try again; 0 when allowed now."""
        with self._lock:
            failures = self._recent(key)
            if failures is None or len(failures) < self._max_failures:
                return 0
            return max(1, ceil(failures[0] + self._window - self._clock()))

    def record_failure(self, key: str) -> None:
        with self._lock:
            if key not in self._failures and len(self._failures) >= MAX_TRACKED_CLIENTS:
                del self._failures[next(iter(self._failures))]
            self._failures.setdefault(key, deque()).append(self._clock())

    def record_success(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)


@dataclass(frozen=True)
class PassphraseGate:
    verifier: PassphraseVerifier
    sessions: SessionStore
    limiter: AttemptLimiter
    client_ip_header: str | None = None


def clean_identity(value: object, max_length: int) -> str | None:
    """A usable single-line identity, or None. Control characters are
    rejected so a forged value cannot inject lines or fields into the
    append-only JSONL decisions log."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or len(cleaned) > max_length:
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        return None
    return cleaned


def _header(headers: Mapping[str, str], name: str) -> str | None:
    wanted = name.lower()
    for key, value in headers.items():
        if key.lower() == wanted:
            return value
    return None


def client_key(headers: Mapping[str, str], peer_ip: str, client_ip_header: str | None) -> str:
    """Who to rate-limit. Behind one trusted proxy the socket peer is always
    the proxy, so the real client is the LAST entry of the forwarded header:
    earlier entries are whatever the client claimed, the proxy appends the
    address it actually saw."""
    if client_ip_header:
        raw = _header(headers, client_ip_header)
        if raw:
            last = raw.split(",")[-1].strip()
            if last and len(last) <= MAX_CLIENT_KEY_LENGTH and last.isprintable() and " " not in last:
                return last
    return peer_ip


def session_cookie(token: str, max_age: int) -> str:
    return f"{SESSION_COOKIE}={token}; Max-Age={max_age}; Path=/; HttpOnly; Secure; SameSite=Strict"


def expired_session_cookie() -> str:
    return f"{SESSION_COOKIE}=; Max-Age=0; Path=/; HttpOnly; Secure; SameSite=Strict"


def session_token(cookie_header: str | None) -> str | None:
    if not cookie_header:
        return None
    jar = SimpleCookie()
    try:
        jar.load(cookie_header)
    except CookieError:
        return None
    morsel = jar.get(SESSION_COOKIE)
    return (morsel.value or None) if morsel else None
