"""Signed policy-bound admission receipts using Ed25519."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from modeltrust.crypto import (
    RECEIPT_SIGNATURE_DOMAIN,
    canonical_json_bytes,
    normalize_utc,
    sign_ed25519,
    utc_now,
    verify_ed25519,
)
from modeltrust.errors import ModelTrustError, ReasonCode
from modeltrust.evidence import EvidenceRecord, EvidenceSourceKind, ScanVerdict
from modeltrust.fs_safe import load_structured_file
from modeltrust.manifest import ArtifactManifest
from modeltrust.policy import AdmissionPolicy, LoaderRestrictions
from modeltrust.trust import TrustState


class BoundEvidence(BaseModel):
    """Immutable scanner evidence summary bound inside a signed admission receipt."""

    model_config = {"frozen": True, "extra": "forbid"}

    scanner_id: str = Field(min_length=1)
    scanner_version: str = Field(min_length=1)
    config_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    evidence_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    collected_at: datetime
    freshness_ttl_seconds: int = Field(gt=0)
    verdict: ScanVerdict
    source_kind: EvidenceSourceKind

    @field_validator("collected_at", mode="before")
    @classmethod
    def _normalize_dt(cls, value: datetime | str) -> datetime:
        return normalize_utc(value)


class ReceiptPayload(BaseModel):
    """Canonical payload signed by an operator-trusted receipt issuer."""

    model_config = {"frozen": True, "extra": "forbid"}

    receipt_version: Literal["1"] = "1"
    receipt_id: str = Field(min_length=8)
    issued_at: datetime
    expires_at: datetime
    issuer_id: str = Field(min_length=1)
    issuer_key_id: str = Field(min_length=16)

    manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    artifact_format: Literal["safetensors"]
    file_count: int = Field(ge=1)
    total_bytes: int = Field(ge=1)

    policy_id: str = Field(min_length=1)
    policy_revision: int = Field(ge=1)
    policy_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    trust_state_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    revocation_state_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    state_version: int = Field(ge=1)
    revocation_epoch: int = Field(ge=0)

    evidence: tuple[BoundEvidence, ...]
    publisher_provenance_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    approved_loader: Literal["safetensors_numpy"]
    loader_config: LoaderRestrictions

    @field_validator("issued_at", "expires_at", mode="before")
    @classmethod
    def _normalize_dt(cls, value: datetime | str) -> datetime:
        return normalize_utc(value)


class AdmissionReceipt(BaseModel):
    """Signed admission receipt envelope."""

    model_config = {"frozen": True, "extra": "forbid"}

    payload: ReceiptPayload
    signature_algorithm: Literal["ed25519"] = "ed25519"
    signature_b64: str = Field(min_length=16)


def sign_receipt_payload(
    *,
    manifest: ArtifactManifest,
    policy: AdmissionPolicy,
    trust_state: TrustState,
    evidence: tuple[EvidenceRecord, ...],
    approved_loader: Literal["safetensors_numpy"],
    issuer_id: str,
    issuer_key_id: str,
    issuer_private_pem: str,
    publisher_provenance_sha256: str | None = None,
    issued_at: datetime | None = None,
    receipt_id: str | None = None,
) -> AdmissionReceipt:
    """Create and Ed25519-sign an AdmissionReceipt binding all admission state."""
    now = normalize_utc(issued_at) if issued_at is not None else utc_now()
    trust_state.resolve_issuer(issuer_key_id, issuer_id, at=now)
    expires_at = now + timedelta(seconds=policy.receipt_ttl_seconds)

    bound = tuple(
        BoundEvidence(
            scanner_id=ev.scanner_id,
            scanner_version=ev.scanner_version,
            config_sha256=ev.config_sha256,
            evidence_sha256=ev.evidence_sha256,
            collected_at=ev.collected_at,
            freshness_ttl_seconds=ev.freshness_ttl_seconds,
            verdict=ev.verdict,
            source_kind=ev.source_kind,
        )
        for ev in sorted(evidence, key=lambda e: e.scanner_id)
    )

    payload = ReceiptPayload(
        receipt_id=receipt_id or str(uuid.uuid4()),
        issued_at=now,
        expires_at=expires_at,
        issuer_id=issuer_id,
        issuer_key_id=issuer_key_id,
        manifest_sha256=manifest.manifest_sha256,
        artifact_format=manifest.artifact_format,
        file_count=manifest.file_count,
        total_bytes=manifest.total_bytes,
        policy_id=policy.policy_id,
        policy_revision=policy.policy_revision,
        policy_sha256=policy.policy_sha256(),
        trust_state_sha256=trust_state.trust_state_sha256(),
        revocation_state_sha256=trust_state.revocation_state_sha256(),
        state_version=trust_state.state_version,
        revocation_epoch=trust_state.revocation_epoch,
        evidence=bound,
        publisher_provenance_sha256=publisher_provenance_sha256,
        approved_loader=approved_loader,
        loader_config=policy.loader_restrictions,
    )
    payload_bytes = canonical_json_bytes(payload.model_dump(mode="json"))
    sig = sign_ed25519(issuer_private_pem, payload_bytes, domain=RECEIPT_SIGNATURE_DOMAIN)
    return AdmissionReceipt(payload=payload, signature_b64=sig)


def verify_receipt_signature(
    receipt: AdmissionReceipt,
    trust_state: TrustState,
    *,
    at: datetime,
) -> None:
    """Verify receipt issuer authorization and domain-separated Ed25519 signature."""
    payload = receipt.payload
    trust_state.resolve_issuer(payload.issuer_key_id, payload.issuer_id, at=payload.issued_at)
    issuer = trust_state.resolve_issuer(payload.issuer_key_id, payload.issuer_id, at=at)
    payload_bytes = canonical_json_bytes(payload.model_dump(mode="json"))
    if not verify_ed25519(
        issuer.public_key_pem,
        payload_bytes,
        receipt.signature_b64,
        domain=RECEIPT_SIGNATURE_DOMAIN,
    ):
        raise ModelTrustError(
            ReasonCode.ERR_RECEIPT_INVALID_SIGNATURE,
            "Admission receipt Ed25519 signature verification failed",
            details={"receipt_id": payload.receipt_id, "issuer_key_id": payload.issuer_key_id},
        )


def load_receipt(path: Path) -> AdmissionReceipt:
    """Load and schema-validate a serialized AdmissionReceipt JSON file."""
    data = load_structured_file(
        path,
        error_code=ReasonCode.ERR_RECEIPT_MALFORMED,
        label="receipt",
    )
    try:
        return AdmissionReceipt.model_validate(data)
    except ValidationError as exc:
        raise ModelTrustError(
            ReasonCode.ERR_RECEIPT_MALFORMED,
            f"Malformed admission receipt in {path}: {exc}",
        ) from exc
