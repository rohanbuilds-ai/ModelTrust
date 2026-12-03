"""Trusted operator state, issuer/publisher/scanner key separation, and revocation tracking."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from modeltrust.crypto import canonical_sha256, normalize_utc, public_key_id
from modeltrust.errors import ModelTrustError, ReasonCode
from modeltrust.fs_safe import load_structured_file


class KeyRecord(BaseModel):
    """Public key record bound to an explicit role (issuer, publisher, or scanner)."""

    model_config = {"frozen": True, "extra": "forbid"}

    key_id: str = Field(min_length=16)
    role: Literal["issuer", "publisher", "scanner"]
    algorithm: Literal["ed25519", "ecdsa"] = "ed25519"
    owner_id: str = Field(min_length=1)
    public_key_pem: str = Field(min_length=32)
    active: bool = True
    not_before: datetime
    not_after: datetime

    @field_validator("not_before", "not_after", mode="before")
    @classmethod
    def _normalize_dt(cls, value: datetime | str) -> datetime:
        return normalize_utc(value)

    @model_validator(mode="after")
    def _validate_key(self) -> KeyRecord:
        expected_id = public_key_id(self.public_key_pem)
        if self.key_id != expected_id:
            raise ValueError(f"key_id {self.key_id!r} does not match public key {expected_id!r}")
        if self.algorithm == "ed25519" and not expected_id.startswith("ed25519:"):
            raise ValueError("algorithm='ed25519' requires an Ed25519 public key")
        if self.algorithm == "ecdsa" and not expected_id.startswith("ecdsa:"):
            raise ValueError("algorithm='ecdsa' requires an ECDSA public key")
        if self.role in ("issuer", "scanner") and self.algorithm != "ed25519":
            raise ValueError(f"Role {self.role!r} requires Ed25519 keys")
        if self.not_before >= self.not_after:
            raise ValueError("not_before must be strictly earlier than not_after")
        return self


class SigstoreIdentityRule(BaseModel):
    """Operator-approved Sigstore OIDC identity rule for OpenSSF Model Signing."""

    model_config = {"frozen": True, "extra": "forbid"}

    publisher_id: str = Field(min_length=1)
    identity: str = Field(min_length=1)
    oidc_issuer: str = Field(min_length=1)
    active: bool = True


class RevocationRecord(BaseModel):
    """Explicit revocation entry for a receipt ID, key ID, or manifest digest."""

    model_config = {"frozen": True, "extra": "forbid"}

    target_type: Literal["receipt", "key", "manifest"]
    target_id: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    revoked_at: datetime

    @field_validator("revoked_at", mode="before")
    @classmethod
    def _normalize_revoked_at(cls, value: datetime | str) -> datetime:
        return normalize_utc(value)


class TrustState(BaseModel):
    """Operator-managed trust store and monotonic revocation state."""

    model_config = {"frozen": True, "extra": "forbid"}

    trust_state_version: Literal["1"] = "1"
    state_version: int = Field(ge=1)
    revocation_epoch: int = Field(ge=0)
    minimum_state_version: int = Field(default=1, ge=1)
    minimum_revocation_epoch: int = Field(default=0, ge=0)
    trusted_issuers: tuple[KeyRecord, ...] = ()
    trusted_publishers: tuple[KeyRecord, ...] = ()
    trusted_scanners: tuple[KeyRecord, ...] = ()
    trusted_sigstore_identities: tuple[SigstoreIdentityRule, ...] = ()
    revocations: tuple[RevocationRecord, ...] = ()

    @model_validator(mode="after")
    def _validate_state(self) -> TrustState:
        if self.state_version < self.minimum_state_version:
            raise ValueError(
                f"state_version {self.state_version} is below minimum_state_version "
                f"{self.minimum_state_version}"
            )
        if self.revocation_epoch < self.minimum_revocation_epoch:
            raise ValueError(
                f"revocation_epoch {self.revocation_epoch} is below minimum_revocation_epoch "
                f"{self.minimum_revocation_epoch}"
            )

        all_by_role: dict[str, str] = {}
        for role_name, group in (
            ("issuer", self.trusted_issuers),
            ("publisher", self.trusted_publishers),
            ("scanner", self.trusted_scanners),
        ):
            seen_in_role: set[str] = set()
            for k in group:
                if k.role != role_name:
                    raise ValueError(f"trusted_{role_name}s contains {k.role!r} key {k.key_id}")
                if k.key_id in seen_in_role:
                    raise ValueError(f"Duplicate {role_name} key_id {k.key_id}")
                if k.key_id in all_by_role:
                    raise ValueError(
                        f"Key separation violation: {k.key_id} reused across "
                        f"{all_by_role[k.key_id]} and {role_name}"
                    )
                seen_in_role.add(k.key_id)
                all_by_role[k.key_id] = role_name

        return self

    def trust_state_sha256(self) -> str:
        """Canonical SHA-256 over the full operator trust state."""
        return canonical_sha256(self.model_dump(mode="json"))

    def revocation_state_sha256(self) -> str:
        """Canonical SHA-256 over revocation epoch, state version, and sorted revocations."""
        sorted_revs = sorted(
            (r.model_dump(mode="json") for r in self.revocations),
            key=lambda item: (item["target_type"], item["target_id"], item["revoked_at"]),
        )
        return canonical_sha256(
            {
                "state_version": self.state_version,
                "revocation_epoch": self.revocation_epoch,
                "revocations": sorted_revs,
            }
        )

    def check_anti_rollback(
        self,
        *,
        min_state_version: int = 1,
        min_revocation_epoch: int = 0,
    ) -> None:
        """Reject trust-state rollback below caller/operator-pinned monotonic floors."""
        if (
            self.state_version < min_state_version
            or self.revocation_epoch < min_revocation_epoch
        ):
            raise ModelTrustError(
                ReasonCode.ERR_TRUST_STATE_ROLLBACK,
                "Trust state rolled back below monotonic floor",
                details={
                    "state_version": self.state_version,
                    "min_state_version": min_state_version,
                    "revocation_epoch": self.revocation_epoch,
                    "min_revocation_epoch": min_revocation_epoch,
                },
            )

    def is_key_revoked(self, key_id: str) -> bool:
        return any(
            r.target_type == "key" and r.target_id == key_id for r in self.revocations
        )

    def is_receipt_revoked(self, receipt_id: str) -> bool:
        return any(
            r.target_type == "receipt" and r.target_id == receipt_id for r in self.revocations
        )

    def is_manifest_revoked(self, manifest_sha256: str) -> bool:
        return any(
            r.target_type == "manifest" and r.target_id == manifest_sha256
            for r in self.revocations
        )

    def resolve_issuer(self, key_id: str, owner_id: str, *, at: datetime) -> KeyRecord:
        """Resolve an active, unrevoked, time-valid issuer key; reject publisher/scanner keys."""
        if any(k.key_id == key_id for k in self.trusted_publishers):
            raise ModelTrustError(
                ReasonCode.ERR_PUBLISHER_KEY_AS_ISSUER,
                f"Publisher key {key_id} cannot be used as a receipt issuer",
                details={"key_id": key_id},
            )
        if any(k.key_id == key_id for k in self.trusted_scanners):
            raise ModelTrustError(
                ReasonCode.ERR_UNTRUSTED_ISSUER,
                f"Scanner key {key_id} cannot be used as a receipt issuer",
                details={"key_id": key_id},
            )
        return self._resolve_role_key(
            group=self.trusted_issuers,
            key_id=key_id,
            owner_id=owner_id,
            not_found_code=ReasonCode.ERR_UNTRUSTED_ISSUER,
            role_label="Issuer",
            at=at,
        )

    def resolve_publisher(
        self,
        key_id: str,
        owner_id: str,
        *,
        at: datetime,
        algorithm: Literal["ed25519", "ecdsa"] | None = None,
    ) -> KeyRecord:
        """Resolve an active, unrevoked, time-valid publisher key."""
        rec = self._resolve_role_key(
            group=self.trusted_publishers,
            key_id=key_id,
            owner_id=owner_id,
            not_found_code=ReasonCode.ERR_PUBLISHER_UNTRUSTED,
            role_label="Publisher",
            at=at,
        )
        if algorithm is not None and rec.algorithm != algorithm:
            raise ModelTrustError(
                ReasonCode.ERR_PUBLISHER_UNTRUSTED,
                f"Publisher key {key_id} algorithm {rec.algorithm} != expected {algorithm}",
            )
        return rec

    def resolve_scanner_key(self, key_id: str, owner_id: str, *, at: datetime) -> KeyRecord:
        """Resolve an active, unrevoked, time-valid authenticated scanner key."""
        return self._resolve_role_key(
            group=self.trusted_scanners,
            key_id=key_id,
            owner_id=owner_id,
            not_found_code=ReasonCode.ERR_EVIDENCE_FORGED,
            role_label="Scanner",
            at=at,
        )

    def _resolve_role_key(
        self,
        *,
        group: tuple[KeyRecord, ...],
        key_id: str,
        owner_id: str,
        not_found_code: ReasonCode,
        role_label: str,
        at: datetime,
    ) -> KeyRecord:
        match = next((k for k in group if k.key_id == key_id), None)
        if match is None or match.owner_id != owner_id:
            raise ModelTrustError(
                not_found_code,
                f"{role_label} {owner_id!r} with key {key_id} is not trusted",
                details={"owner_id": owner_id, "key_id": key_id},
            )
        if not match.active or self.is_key_revoked(key_id):
            raise ModelTrustError(
                ReasonCode.ERR_KEY_REVOKED,
                f"{role_label} key {key_id} is inactive or revoked",
                details={"key_id": key_id},
            )
        if at < match.not_before or at >= match.not_after:
            raise ModelTrustError(
                ReasonCode.ERR_KEY_EXPIRED,
                f"{role_label} key {key_id} is outside its validity window",
                details={"key_id": key_id},
            )
        return match


def load_trust_state(path: Path) -> TrustState:
    """Load and validate an operator TrustState file."""
    data = load_structured_file(
        path,
        error_code=ReasonCode.ERR_TRUST_STATE_INVALID,
        label="trust state",
    )
    try:
        return TrustState.model_validate(data)
    except ValidationError as exc:
        raise ModelTrustError(
            ReasonCode.ERR_TRUST_STATE_INVALID,
            f"Invalid trust state schema in {path}: {exc}",
        ) from exc
