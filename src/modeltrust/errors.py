"""Stable reason codes, exit codes, and fail-closed exceptions for ModelTrust."""

from __future__ import annotations

from enum import IntEnum, StrEnum
from typing import Any


class ExitCode(IntEnum):
    """Documented CLI process exit codes."""

    OK = 0
    DENIED = 2
    INTEGRITY_ERROR = 3
    INPUT_OR_PATH_ERROR = 4
    INTERNAL_ERROR = 5


class ReasonCode(StrEnum):
    """Stable machine-readable reason codes across all admission and loader gates."""

    OK = "OK"

    # Manifest, filesystem, and budget errors
    ERR_MANIFEST_INVALID = "ERR_MANIFEST_INVALID"
    ERR_PATH_TRAVERSAL = "ERR_PATH_TRAVERSAL"
    ERR_SYMLINK_REJECTED = "ERR_SYMLINK_REJECTED"
    ERR_UNSAFE_FILE_TYPE = "ERR_UNSAFE_FILE_TYPE"
    ERR_DUPLICATE_OR_AMBIGUOUS_PATH = "ERR_DUPLICATE_OR_AMBIGUOUS_PATH"
    ERR_BUDGET_EXCEEDED = "ERR_BUDGET_EXCEEDED"
    ERR_UNEXPECTED_FILE = "ERR_UNEXPECTED_FILE"
    ERR_MISSING_FILE = "ERR_MISSING_FILE"
    ERR_HASH_MISMATCH = "ERR_HASH_MISMATCH"
    ERR_IO_OR_RACE = "ERR_IO_OR_RACE"

    # Policy and format errors
    ERR_POLICY_INVALID = "ERR_POLICY_INVALID"
    ERR_POLICY_MISMATCH = "ERR_POLICY_MISMATCH"
    ERR_FORMAT_DISALLOWED = "ERR_FORMAT_DISALLOWED"
    ERR_PUBLISHER_UNTRUSTED = "ERR_PUBLISHER_UNTRUSTED"

    # Trust-state and revocation errors
    ERR_TRUST_STATE_INVALID = "ERR_TRUST_STATE_INVALID"
    ERR_TRUST_STATE_MISMATCH = "ERR_TRUST_STATE_MISMATCH"
    ERR_TRUST_STATE_ROLLBACK = "ERR_TRUST_STATE_ROLLBACK"
    ERR_REVOCATION_STATE_MISMATCH = "ERR_REVOCATION_STATE_MISMATCH"
    ERR_UNTRUSTED_ISSUER = "ERR_UNTRUSTED_ISSUER"
    ERR_PUBLISHER_KEY_AS_ISSUER = "ERR_PUBLISHER_KEY_AS_ISSUER"
    ERR_KEY_REVOKED = "ERR_KEY_REVOKED"
    ERR_KEY_EXPIRED = "ERR_KEY_EXPIRED"
    ERR_RECEIPT_REVOKED = "ERR_RECEIPT_REVOKED"
    ERR_MANIFEST_REVOKED = "ERR_MANIFEST_REVOKED"

    # Receipt and signature errors
    ERR_RECEIPT_MALFORMED = "ERR_RECEIPT_MALFORMED"
    ERR_RECEIPT_INVALID_SIGNATURE = "ERR_RECEIPT_INVALID_SIGNATURE"
    ERR_RECEIPT_EXPIRED = "ERR_RECEIPT_EXPIRED"
    ERR_RECEIPT_NOT_YET_VALID = "ERR_RECEIPT_NOT_YET_VALID"

    # Evidence and adapter errors
    ERR_EVIDENCE_MISSING = "ERR_EVIDENCE_MISSING"
    ERR_EVIDENCE_STALE = "ERR_EVIDENCE_STALE"
    ERR_EVIDENCE_MISMATCH = "ERR_EVIDENCE_MISMATCH"
    ERR_EVIDENCE_UNTRUSTED_MOCK = "ERR_EVIDENCE_UNTRUSTED_MOCK"
    ERR_EVIDENCE_FORGED = "ERR_EVIDENCE_FORGED"
    ERR_SCAN_FAILED = "ERR_SCAN_FAILED"
    ERR_INTEGRATION_UNAVAILABLE = "ERR_INTEGRATION_UNAVAILABLE"

    # Loader and SafeTensors validation errors
    ERR_LOADER_MISMATCH = "ERR_LOADER_MISMATCH"
    ERR_LOADER_CONFIG_FORBIDDEN = "ERR_LOADER_CONFIG_FORBIDDEN"
    ERR_SAFETENSORS_INVALID = "ERR_SAFETENSORS_INVALID"


_INTEGRITY_CODES = frozenset(
    {
        ReasonCode.ERR_HASH_MISMATCH,
        ReasonCode.ERR_RECEIPT_INVALID_SIGNATURE,
        ReasonCode.ERR_SAFETENSORS_INVALID,
        ReasonCode.ERR_IO_OR_RACE,
        ReasonCode.ERR_EVIDENCE_MISMATCH,
        ReasonCode.ERR_EVIDENCE_FORGED,
    }
)

_INPUT_OR_PATH_CODES = frozenset(
    {
        ReasonCode.ERR_MANIFEST_INVALID,
        ReasonCode.ERR_PATH_TRAVERSAL,
        ReasonCode.ERR_SYMLINK_REJECTED,
        ReasonCode.ERR_UNSAFE_FILE_TYPE,
        ReasonCode.ERR_DUPLICATE_OR_AMBIGUOUS_PATH,
        ReasonCode.ERR_BUDGET_EXCEEDED,
        ReasonCode.ERR_UNEXPECTED_FILE,
        ReasonCode.ERR_MISSING_FILE,
        ReasonCode.ERR_POLICY_INVALID,
        ReasonCode.ERR_TRUST_STATE_INVALID,
        ReasonCode.ERR_RECEIPT_MALFORMED,
    }
)


def exit_code_for_reason(code: ReasonCode) -> ExitCode:
    """Map a ReasonCode deterministically to a CLI ExitCode."""
    if code == ReasonCode.OK:
        return ExitCode.OK
    if code in _INTEGRITY_CODES:
        return ExitCode.INTEGRITY_ERROR
    if code in _INPUT_OR_PATH_CODES:
        return ExitCode.INPUT_OR_PATH_ERROR
    return ExitCode.DENIED


class ModelTrustError(Exception):
    """Fail-closed exception carrying a stable ReasonCode and structured details."""

    def __init__(
        self,
        reason_code: ReasonCode,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.message = message
        self.details: dict[str, Any] = details or {}

    @property
    def exit_code(self) -> ExitCode:
        return exit_code_for_reason(self.reason_code)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "reason_code": self.reason_code.value,
            "message": self.message,
            "details": self.details,
        }
