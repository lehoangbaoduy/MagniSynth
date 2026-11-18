"""Hosted (multi-collaborator) mode policy for the review app.

The review app has no accounts of its own. Hosted mode makes it safe to
expose behind a TLS-terminating reverse proxy that forwards one public
hostname to the app over loopback, and requires exactly ONE way of knowing
who is acting:

- an actor header set by an authenticating proxy (e.g. Cloudflare Access),
  trusted blindly -- sound only because the app binds loopback so the proxy
  is its sole client (`require_safe_bind`); or
- a shared passphrase (`magniprep.passphrase_gate`), where the app itself
  asks for the passphrase and a self-declared name before showing anything.

Either way hosted mode only answers requests addressed to the configured
hostname(s), disables the unconfined and destructive routes, and refuses
any write that cannot be attributed.
"""
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

from magniprep.folder_browser import PathOutsideRootError, relative_object_name
from magniprep.passphrase_gate import (
    AttemptLimiter,
    PassphraseGate,
    PassphraseVerifier,
    SessionStore,
    clean_identity,
)

# Routes that destroy/rewrite shared state for every collaborator at once
# (/api/reset, /api/reprocess), plus the root-relative inspect that the hosted
# UI does not use. Disabled in hosted mode. /api/browse, /api/inspect-path and
# /api/run stay available but are confined (see `hosted_run_violation` and
# folder_browser.browse_within): they only ever look inside the data root, and
# "run" can only open objects that already have results.
# The Generate page (GAN-FR50) is local-only too: the hosted app has no GPU, and generated
# images must never reach collaborators as if they were captures.
GENERATE_PATHS = frozenset({
    "/api/generate/models", "/api/generate/import", "/api/generate/imports", "/api/generate/start",
    "/api/generate/status", "/api/generate/cancel", "/api/generate/list", "/api/generate/download",
    "/api/generate/delete", "/images/generated",
})
HOSTED_DISABLED_PATHS = frozenset({"/api/inspect", "/api/reset", "/api/reprocess"}) | GENERATE_PATHS

# Added to every response in hosted mode: forbid framing (clickjacking) and
# content sniffing, keep the sign-in secret out of Referer, and block plugins.
HOSTED_RESPONSE_HEADERS = (
    ("X-Frame-Options", "DENY"),
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
    ("Content-Security-Policy", "frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'self'"),
)

MAX_ACTOR_LENGTH = 254  # longest valid email address
LOOPBACK_BIND_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})

_PORT_SUFFIX = re.compile(r":\d+$")
_HOSTNAME = re.compile(r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*$")


@dataclass(frozen=True)
class HostedConfig:
    allowed_hosts: frozenset[str]  # public hostnames the proxy forwards, lowercase, no port
    actor_header: str | None = None  # header an authenticating proxy sets to the signed-in reviewer
    gate: PassphraseGate | None = None  # shared-passphrase login, instead of actor_header


def _normalise_host(raw: str) -> str:
    return _PORT_SUFFIX.sub("", raw.strip().lower())


def build_hosted_config(
    hosts: list[str], actor_header: str | None, passphrase: str | None = None, client_ip_header: str | None = None,
) -> HostedConfig | None:
    """None when hosted mode is off. Raises ValueError for a half-configured
    setup: serving a writable app publicly without a way to tell who is
    acting, or with two overlapping mechanisms, is a mistake to fail on."""
    if not hosts and not actor_header and passphrase is None:
        return None
    if not hosts:
        raise ValueError("an actor header or passphrase was given but no --hosted-host; hosted mode needs a public host")
    has_header = bool(actor_header and actor_header.strip())
    if has_header and passphrase is not None:
        raise ValueError("choose one way to identify users: an actor header or a passphrase, not both")
    if not has_header and passphrase is None:
        raise ValueError("hosted mode requires an actor header naming the signed-in reviewer, or a passphrase")
    normalised = [_normalise_host(h) for h in hosts]
    for raw, host in zip(hosts, normalised):
        if not _HOSTNAME.fullmatch(host):
            raise ValueError(f"invalid host name {raw!r}: give a bare hostname such as review.example.com")
    allowed_hosts = frozenset(normalised)
    if passphrase is not None:
        gate = PassphraseGate(PassphraseVerifier(passphrase), SessionStore(), AttemptLimiter(), client_ip_header)
        return HostedConfig(allowed_hosts=allowed_hosts, gate=gate)
    return HostedConfig(allowed_hosts=allowed_hosts, actor_header=actor_header.strip())


def host_is_allowed(host_header: str, config: HostedConfig) -> bool:
    return _normalise_host(host_header) in config.allowed_hosts


def origin_is_allowed(origin: str, config: HostedConfig) -> bool:
    """https only: the proxy terminates TLS, so a legitimate page's Origin is https."""
    return origin.lower() in {f"https://{host}" for host in config.allowed_hosts}


def actor_from_headers(headers: Mapping[str, str], config: HostedConfig) -> str | None:
    """The reviewer named by the proxy, or None when absent or unusable
    (including when this deployment uses a passphrase instead of a header)."""
    if config.actor_header is None:
        return None
    wanted = config.actor_header.lower()
    for name, value in headers.items():
        if name.lower() == wanted:
            return clean_identity(value, MAX_ACTOR_LENGTH)
    return None


def require_safe_bind(host: str, config: HostedConfig) -> None:
    """Refuse a listen address the configured identity method cannot survive.

    A trusted identity header is only sound when the local proxy is the app's
    sole client, so that mode must bind loopback. The passphrase gate trusts no
    header to decide who someone is (the client-address header only keys the
    guess limiter), so it may listen on a non-loopback address -- needed on
    container platforms, whose proxy reaches the machine's own interface."""
    if host in LOOPBACK_BIND_HOSTS or config.gate is not None:
        return
    raise ValueError(
        f"hosted mode with an actor header must bind loopback, not {host!r}: the identity header is only "
        "trustworthy when a local proxy is the app's sole client"
    )


def hosted_run_violation(
    input_root: Path, processed: Collection[str], objects: list[str], rerun: list[str],
) -> str | None:
    """Why a hosted visitor may not "run" this selection, or None when allowed.

    Hosted mode never executes the pipeline: choosing folders only opens objects
    that already have results, and only ones inside the data root."""
    if rerun:
        return "Re-running an analysis is not available on the hosted app"
    if not objects:
        return "no folders were chosen"
    for raw in objects:
        try:
            name = relative_object_name(input_root, raw)
        except (PathOutsideRootError, ValueError) as exc:
            return str(exc)
        if name not in processed:
            return (f"'{name}' has not been analysed yet: it is awaiting analysis on the owner's machine. "
                    "You can view its images (Open) but not its results.")
    return None
