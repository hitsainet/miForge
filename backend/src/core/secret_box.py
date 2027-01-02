"""Encryption at rest for an operator secret stored in miForge's database (the HF token setting).

Modelled on miServer feature 034's ``core/secret_box.py``: AES-256-GCM, the key stretched with
HKDF-SHA256 from ``MIFORGE_SETTINGS_ENCRYPTION_KEY`` (in Kubernetes the OPTIONAL key of the same
name in the ``miforge-secrets`` Secret; with Docker Compose, ``.env``). Generate one with::

    openssl rand -base64 32

THERE IS NO FALLBACK KEY. A key generated in-process would be lost at the next restart, and every
stored secret with it; a key derived from something that is not secret would make the encryption
decorative. With no key, :func:`encrypt` refuses ``settings_key_missing`` and nothing is written.

The envelope is ``v1:<key id>:<base64(nonce || ciphertext || tag)>``. The setting's name is bound
in as associated data, so a ciphertext copied to another row fails to open. A failed open RAISES
:class:`SecretDecryptError` naming only a reason (``key_missing``, ``key_mismatch``, ``corrupt``):
it never hands back the stored text, so a broken row can never be sent to the Hub as a token.
"""

from __future__ import annotations

import base64
import os

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from core.errors import Refusal, refuse

#: The environment variable (and Secret key) holding the key material.
KEY_ENV = "MIFORGE_SETTINGS_ENCRYPTION_KEY"
#: Shortest key material accepted. ``openssl rand -base64 32`` gives 44 characters.
MIN_KEY_CHARS = 32
_VERSION = "v1"
_NONCE_BYTES = 12
_SALT = b"miforge-settings-v1"

#: What the operator does, quoted by the refusal so it is actionable on its own.
KEY_HOWTO = (
    f"Add the key {KEY_ENV} to the miforge-secrets Secret (KEY=$(openssl rand -base64 32); "
    "kubectl -n miforge patch secret miforge-secrets --type merge "
    f'-p "{{\\"stringData\\":{{\\"{KEY_ENV}\\":\\"$KEY\\"}}}}"), then restart the '
    f"miforge-backend pod. With Docker Compose, set {KEY_ENV} in .env. Keep the value: a stored "
    "secret cannot be read without the key it was saved under."
)


class SecretDecryptError(Exception):
    """A stored envelope could not be opened. Carries a reason, never the text or the key."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"stored secret unreadable: {reason}")


def _material() -> str | None:
    raw = (os.environ.get(KEY_ENV) or "").strip()
    return raw or None


def key_problem() -> str | None:
    """Why no key is usable (``missing`` / ``too_short``), or ``None`` when one is."""
    material = _material()
    if material is None:
        return "missing"
    if len(material) < MIN_KEY_CHARS:
        return "too_short"
    return None


def encryption_available() -> bool:
    return key_problem() is None


def _key_refusal(problem: str) -> Refusal:
    detail = (
        f"{KEY_ENV} is not set"
        if problem == "missing"
        else f"{KEY_ENV} is shorter than {MIN_KEY_CHARS} characters"
    )
    return refuse(
        "settings_key_missing",
        f"Cannot store the secret encrypted: {detail}. {KEY_HOWTO}",
        key_env=KEY_ENV,
        reason=problem,
    )


def _derive(info: bytes) -> bytes:
    material = _material()
    problem = key_problem()
    if problem is not None or material is None:
        raise _key_refusal(problem or "missing")
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=_SALT, info=info).derive(
        material.encode("utf-8")
    )


def key_id() -> str:
    """A 12-hex-character fingerprint of the current key (not reversible to the key)."""
    return _derive(b"key-id").hex()[:12]


def encrypt(plaintext: str, *, name: str) -> str:
    """The envelope for ``plaintext`` bound to ``name``. Refuses ``settings_key_missing``."""
    aead = AESGCM(_derive(b"settings-encryption"))
    nonce = os.urandom(_NONCE_BYTES)
    sealed = aead.encrypt(nonce, plaintext.encode("utf-8"), name.encode("utf-8"))
    return f"{_VERSION}:{key_id()}:{base64.b64encode(nonce + sealed).decode('ascii')}"


def decrypt(envelope: str, *, name: str) -> str:
    """Open ``envelope`` stored under ``name``. Raises :class:`SecretDecryptError`."""
    if key_problem() is not None:
        raise SecretDecryptError("key_missing")
    parts = envelope.split(":", 2) if isinstance(envelope, str) else []
    if len(parts) != 3 or parts[0] != _VERSION:
        raise SecretDecryptError("corrupt")
    if parts[1] != key_id():
        raise SecretDecryptError("key_mismatch")
    try:
        blob = base64.b64decode(parts[2], validate=True)
        nonce, sealed = blob[:_NONCE_BYTES], blob[_NONCE_BYTES:]
        plain = AESGCM(_derive(b"settings-encryption")).decrypt(nonce, sealed, name.encode("utf-8"))
    except (InvalidTag, ValueError):
        raise SecretDecryptError("corrupt") from None
    return plain.decode("utf-8")


__all__ = [
    "KEY_ENV",
    "SecretDecryptError",
    "decrypt",
    "encrypt",
    "encryption_available",
    "key_id",
    "key_problem",
]
