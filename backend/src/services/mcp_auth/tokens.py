"""Opaque tokens and their digests (contract ``constants.token_format``; BRD G3).

``mfg_<kind>_`` then 43 base64url characters (``secrets.token_urlsafe(32)``); a client id is
``mfg_cl_`` then 22 (16 bytes; public, not a secret). Stored only as the lower-case hex SHA-256 of
the whole string, compared in constant time. Standard library only: no signing key, no JWT.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets

PREFIX = "mfg"
KINDS = {"ac": "authorization code", "at": "access token", "rt": "refresh token", "ck": "key"}

ACCESS = re.compile(r"^mfg_at_[A-Za-z0-9_-]{43}$")
REFRESH = re.compile(r"^mfg_rt_[A-Za-z0-9_-]{43}$")
KEY = re.compile(r"^mfg_ck_[A-Za-z0-9_-]{43}$")
CODE = re.compile(r"^mfg_ac_[A-Za-z0-9_-]{43}$")
#: What a bearer value that might be a live credential looks like: an access token or a key.
BEARER = re.compile(r"^mfg_(at|ck)_[A-Za-z0-9_-]{43}$")
VERIFIER = re.compile(r"^[A-Za-z0-9._~-]{43,128}$")
CHALLENGE = re.compile(r"^[A-Za-z0-9_-]{43}$")


def mint(kind: str) -> str:
    """A fresh token of ``kind`` (``ac``, ``at``, ``rt`` or ``ck``)."""
    if kind not in KINDS:
        raise ValueError(kind)
    return f"{PREFIX}_{kind}_{secrets.token_urlsafe(32)}"


def new_client_id() -> str:
    return f"{PREFIX}_cl_{secrets.token_urlsafe(16)}"


def new_handle() -> str:
    """The waiting page's handle: 43 base64url characters, unguessable, stored hashed."""
    return secrets.token_urlsafe(32)


def digest(value: str) -> str:
    """The stored form: lower-case hex SHA-256 of the whole string."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def same(a: str, b: str) -> bool:
    """Constant-time comparison of two digests or challenges."""
    return hmac.compare_digest(a.encode("ascii", "replace"), b.encode("ascii", "replace"))


def s256(verifier: str) -> str:
    """RFC 7636 §4.2: BASE64URL(SHA256(ASCII(code_verifier))) without padding."""
    raw = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
