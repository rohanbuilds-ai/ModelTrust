"""Strict, versioned admission policy model and canonical hashing."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from modeltrust.crypto import canonical_sha256
from modeltrust.errors import ModelTrustError, ReasonCode
from modeltrust.fs_safe import load_structured_file


class ArtifactLimits(BaseModel):
    """Hard bounds on artifact file counts and byte sizes."""

    model_config = {"frozen": True, "extra": "forbid"}

    max_files: int = Field(default=128, ge=1, le=10_000)
    max_file_bytes: int = Field(default=64 * 1024 * 1024, ge=1)
    max_total_bytes: int = Field(default=256 * 1024 * 1024, ge=1)

    @model_validator(mode="after")
    def _validate_bounds(self) -> ArtifactLimits:
        if self.max_file_bytes > self.max_total_bytes:
            raise ValueError("max_file_bytes cannot exceed max_total_bytes")
        return self


class LoaderRestrictions(BaseModel):
    """Permitted runtime loader restrictions bound into admission receipts."""

    model_config = {"frozen": True, "extra": "forbid"}

    allow_pickle: Literal[False] = False
    allow_remote_code: Literal[False] = False
    local_files_only: Literal[True] = True
    max_snapshot_bytes: int = Field(default=256 * 1024 * 1024, ge=1)
    max_tensors: int = Field(default=4096, ge=1, le=100_000)


class AdmissionPolicy(BaseModel):
    """Versioned, fail-closed admission policy."""

    model_config = {"frozen": True, "extra": "forbid"}

    policy_version: Literal["1"] = "1"
    policy_id: str = Field(min_length=1)
    policy_revision: int = Field(ge=1)
    allowed_formats: tuple[Literal["safetensors"], ...] = ("safetensors",)
    allowed_loaders: tuple[Literal["safetensors_numpy"], ...] = ("safetensors_numpy",)
    trusted_publishers: tuple[str, ...] = ()
    require_publisher_signature: bool = False
    required_scanners: tuple[str, ...] = ("modeltrust-safetensors-static",)
    min_scanner_versions: dict[str, str] = Field(default_factory=dict)
    max_evidence_age_seconds: int = Field(default=3600, gt=0, le=86_400 * 30)
    receipt_ttl_seconds: int = Field(default=3600, gt=0, le=86_400 * 30)
    disallow_mock_evidence: Literal[True] = True
    artifact_limits: ArtifactLimits = Field(default_factory=ArtifactLimits)
    loader_restrictions: LoaderRestrictions = Field(default_factory=LoaderRestrictions)

    @model_validator(mode="after")
    def _validate_policy(self) -> AdmissionPolicy:
        if not self.allowed_formats:
            raise ValueError("allowed_formats must not be empty")
        if not self.allowed_loaders:
            raise ValueError("allowed_loaders must not be empty")
        if not self.required_scanners:
            raise ValueError("required_scanners must not be empty")
        if self.require_publisher_signature and not self.trusted_publishers:
            raise ValueError(
                "trusted_publishers must be non-empty when require_publisher_signature is True"
            )
        if self.loader_restrictions.max_snapshot_bytes > self.artifact_limits.max_total_bytes:
            raise ValueError(
                "max_snapshot_bytes cannot exceed artifact_limits.max_total_bytes"
            )
        return self

    def policy_sha256(self) -> str:
        """Canonical SHA-256 digest of the normalized policy document."""
        return canonical_sha256(self.model_dump(mode="json"))


def load_policy(path: Path) -> AdmissionPolicy:
    """Load and validate an AdmissionPolicy file (YAML or JSON)."""
    data = load_structured_file(
        path,
        error_code=ReasonCode.ERR_POLICY_INVALID,
        label="policy",
    )
    try:
        return AdmissionPolicy.model_validate(data)
    except ValidationError as exc:
        raise ModelTrustError(
            ReasonCode.ERR_POLICY_INVALID,
            f"Invalid policy schema in {path}: {exc}",
        ) from exc
