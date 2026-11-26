"""Shared, conservative detection for credential-like URL query names."""

from __future__ import annotations

import re
import unicodedata


_SENSITIVE_QUERY_ATOMS = frozenset({
    "auth", "authorization", "bearer", "cookie", "credential", "credentials",
    "csrf", "jwt", "nonce", "pass", "passwd", "password", "passphrase",
    "secret", "session", "signature", "sig", "token", "xsrf",
})
_SENSITIVE_QUERY_COMPOUNDS = frozenset({
    "accesskey", "apikey", "clientkey", "clientsecret", "idtoken",
    "privatekey", "refreshtoken", "securitytoken", "sessionid", "signingkey",
})
_QUERY_METADATA_SUFFIXES = frozenset({
    "alg", "algorithm", "banner", "consent", "count", "enabled", "expires",
    "expiration", "expiry", "field", "format", "length", "method", "mode",
    "name", "notice", "policy", "required", "scheme", "scope", "size",
    "state", "status", "timeout", "ttl", "type", "version", "view",
})
_KEY_COMBINATIONS = frozenset({
    ("access", "key"), ("api", "key"), ("client", "key"),
    ("private", "key"), ("secret", "key"), ("signing", "key"),
})


def is_sensitive_query_name(name: str) -> bool:
    """Return whether a query key looks like a credential/session secret.

    Matching is case-insensitive, NFKC-normalized, and understands common
    separators plus camelCase. It does not reject ordinary names merely
    because they contain a sensitive word as a substring (for example,
    ``tokenized`` or ``author``).
    """
    if not isinstance(name, str) or not name:
        return False
    normalized = unicodedata.normalize("NFKC", name)
    separated = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", normalized)
    words = re.findall(r"[a-z0-9]+", separated.casefold())
    if not words:
        return False
    compact = "".join(words)
    if compact in _SENSITIVE_QUERY_COMPOUNDS or compact in _SENSITIVE_QUERY_ATOMS:
        return True
    for index, word in enumerate(words):
        suffix = words[index + 1 :]
        if (word in _SENSITIVE_QUERY_ATOMS and
                (not suffix or not all(part in _QUERY_METADATA_SUFFIXES for part in suffix))):
            return True
    for index in range(len(words) - 1):
        pair = (words[index], words[index + 1])
        suffix = words[index + 2 :]
        if (pair in _KEY_COMBINATIONS and
                (not suffix or not all(part in _QUERY_METADATA_SUFFIXES for part in suffix))):
            return True
    return False
