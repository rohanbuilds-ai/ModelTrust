"""Canonical JSON hashing and Ed25519 signing/verification via cryptography."""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from modeltrust.errors import ModelTrustError, ReasonCode

RECEIPT_SIGNATURE_DOMAIN = b"modeltrust-receipt-v1\n"
PUBLISHER_SIGNATURE_DOMAIN = b"modeltrust-publisher-v1\n"
SCANNER_EVIDENCE_SIGNATURE_DOMAIN = b"modeltrust-scanner-evidence-v1\n"


def utc_now() -> datetime:
    """Return current UTC timestamp rounded to whole seconds for deterministic serialization."""
    return datetime.now(UTC).replace(microsecond=0)


def normalize_utc(value: datetime | str) -> datetime:
    """Parse an ISO-8601 string or datetime and normalize to timezone-aware UTC."""
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        parsed = value
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def format_utc(value: datetime) -> str:
    """Format a UTC datetime in canonical Z-suffixed ISO-8601 format."""
    dt = normalize_utc(value).replace(microsecond=0)
    return dt.isoformat().replace("+00:00", "Z")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return format_utc(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize arbitrary JSON-compatible data deterministically (RFC 8785-style sorted keys)."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=_json_default,
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    """Return lowercase 64-char SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def canonical_sha256(obj: Any) -> str:
    """Return SHA-256 hex digest of canonical JSON encoding."""
    return sha256_bytes(canonical_json_bytes(obj))


def generate_ed25519_keypair() -> tuple[str, str, str]:
    """Generate a fresh Ed25519 keypair returning (key_id, private_pem, public_pem)."""
    priv = Ed25519PrivateKey.generate()
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("ascii")
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("ascii")
    key_id = public_key_id(pub_pem)
    return key_id, priv_pem, pub_pem


def load_ed25519_public_key(public_pem: str) -> Ed25519PublicKey:
    """Load and validate an Ed25519 public key from PEM."""
    try:
        key = serialization.load_pem_public_key(public_pem.encode("utf-8"))
    except Exception as exc:
        raise ModelTrustError(
            ReasonCode.ERR_TRUST_STATE_INVALID,
            f"Invalid Ed25519 public key PEM: {exc}",
        ) from exc
    if not isinstance(key, Ed25519PublicKey):
        raise ModelTrustError(
            ReasonCode.ERR_TRUST_STATE_INVALID,
            f"Expected Ed25519 public key, got {type(key).__name__}",
        )
    return key


def public_key_id(public_pem: str) -> str:
    """Compute canonical deterministic key fingerprint from Ed25519 or ECDSA public key."""
    try:
        key = serialization.load_pem_public_key(public_pem.encode("utf-8"))
    except Exception as exc:
        raise ModelTrustError(
            ReasonCode.ERR_TRUST_STATE_INVALID,
            f"Invalid public key PEM: {exc}",
        ) from exc
    if isinstance(key, Ed25519PublicKey):
        raw = key.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        return f"ed25519:{sha256_bytes(raw)}"
    if isinstance(key, ec.EllipticCurvePublicKey):
        der = key.public_bytes(
            encoding=serialization.Encoding.DER,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        return f"ecdsa:{sha256_bytes(der)}"
    raise ModelTrustError(
        ReasonCode.ERR_TRUST_STATE_INVALID,
        f"Unsupported public key type {type(key).__name__}",
    )


def generate_ecdsa_p256_keypair() -> tuple[str, str, str]:
    """Generate an ECDSA P-256 keypair (for OpenSSF model_signing)."""
    priv = ec.generate_private_key(ec.SECP256R1())
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("ascii")
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("ascii")
    return public_key_id(pub_pem), priv_pem, pub_pem


def sign_ed25519(private_pem: str, payload: bytes, *, domain: bytes) -> str:
    """Sign domain-separated payload bytes with an Ed25519 private key, returning base64."""
    try:
        priv = serialization.load_pem_private_key(private_pem.encode("utf-8"), password=None)
    except Exception as exc:
        raise ModelTrustError(
            ReasonCode.ERR_TRUST_STATE_INVALID,
            f"Invalid Ed25519 private key PEM: {exc}",
        ) from exc
    if not isinstance(priv, Ed25519PrivateKey):
        raise ModelTrustError(
            ReasonCode.ERR_TRUST_STATE_INVALID,
            f"Expected Ed25519 private key, got {type(priv).__name__}",
        )
    sig = priv.sign(domain + payload)
    return base64.b64encode(sig).decode("ascii")


def verify_ed25519(
    public_pem: str,
    payload: bytes,
    signature_b64: str,
    *,
    domain: bytes,
) -> bool:
    """Verify a domain-separated Ed25519 signature; fail closed on any error."""
    try:
        pub = load_ed25519_public_key(public_pem)
        sig = base64.b64decode(signature_b64.encode("ascii"), validate=True)
        if len(sig) != 64:
            return False
        pub.verify(sig, domain + payload)
        return True
    except (InvalidSignature, ModelTrustError, ValueError, UnicodeEncodeError):
        return False
