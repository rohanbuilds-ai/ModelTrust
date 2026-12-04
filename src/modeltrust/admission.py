"""Fail-closed admission evaluation and load-time receipt revalidation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from modeltrust.crypto import normalize_utc, utc_now
from modeltrust.errors import ModelTrustError, ReasonCode
from modeltrust.evidence import (
    EvidenceRecord,
    ProvenanceVerification,
    ScannerAdapter,
    SignedEvidenceEnvelope,
    verify_signed_evidence,
)
from modeltrust.manifest import (
    ArtifactManifest,
    verify_and_snapshot_manifest,
    verify_snapshot_map,
)
from modeltrust.policy import AdmissionPolicy, LoaderRestrictions
from modeltrust.receipt import (
    AdmissionReceipt,
    BoundEvidence,
    sign_receipt_payload,
    verify_receipt_signature,
)
from modeltrust.trust import TrustState


def _parse_version(ver: str) -> tuple[int, ...]:
    parts: list[int] = []
    for token in ver.split("."):
        digits = ""
        for ch in token:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _validate_evidence_set(
    *,
    items: tuple[EvidenceRecord, ...] | tuple[BoundEvidence, ...],
    manifest_sha256: str,
    policy: AdmissionPolicy,
    now: datetime,
) -> None:
    if not items:
        raise ModelTrustError(
            ReasonCode.ERR_EVIDENCE_MISSING,
            "No scanner evidence provided",
        )

    by_scanner: dict[str, EvidenceRecord | BoundEvidence] = {}
    for ev in items:
        if ev.source_kind in ("mock", "deferred"):
            raise ModelTrustError(
                ReasonCode.ERR_EVIDENCE_UNTRUSTED_MOCK,
                f"Rejected non-production evidence from {ev.scanner_id!r} ({ev.source_kind})",
                details={"scanner_id": ev.scanner_id, "source_kind": ev.source_kind},
            )
        if isinstance(ev, EvidenceRecord):
            if ev.compute_digest() != ev.evidence_sha256:
                raise ModelTrustError(
                    ReasonCode.ERR_EVIDENCE_MISMATCH,
                    f"Evidence self-digest mismatch for {ev.scanner_id!r}",
                )
            if ev.manifest_sha256 != manifest_sha256:
                raise ModelTrustError(
                    ReasonCode.ERR_EVIDENCE_MISMATCH,
                    f"Evidence manifest_sha256 mismatch for {ev.scanner_id!r}",
                )
        if ev.verdict != "PASS":
            raise ModelTrustError(
                ReasonCode.ERR_SCAN_FAILED,
                f"Scanner {ev.scanner_id!r} did not pass (verdict={ev.verdict})",
                details={"scanner_id": ev.scanner_id, "verdict": ev.verdict},
            )
        if ev.collected_at > now:
            raise ModelTrustError(
                ReasonCode.ERR_EVIDENCE_STALE,
                f"Evidence timestamp is in the future for {ev.scanner_id!r}",
            )
        age = (now - ev.collected_at).total_seconds()
        effective_ttl = min(ev.freshness_ttl_seconds, policy.max_evidence_age_seconds)
        if age > effective_ttl:
            raise ModelTrustError(
                ReasonCode.ERR_EVIDENCE_STALE,
                f"Evidence from {ev.scanner_id!r} is stale ({age:.0f}s > {effective_ttl}s)",
                details={"scanner_id": ev.scanner_id, "age_seconds": age, "ttl": effective_ttl},
            )
        if ev.scanner_id in by_scanner:
            raise ModelTrustError(
                ReasonCode.ERR_EVIDENCE_MISMATCH,
                f"Duplicate evidence entry for scanner {ev.scanner_id!r}",
            )
        by_scanner[ev.scanner_id] = ev

    for req in policy.required_scanners:
        if req not in by_scanner:
            raise ModelTrustError(
                ReasonCode.ERR_EVIDENCE_MISSING,
                f"Required scanner evidence missing: {req!r}",
                details={"missing_scanner": req},
            )

    for scanner_id, min_ver in policy.min_scanner_versions.items():
        ev_item = by_scanner.get(scanner_id)
        if ev_item is None:
            raise ModelTrustError(
                ReasonCode.ERR_EVIDENCE_MISSING,
                f"Scanner {scanner_id!r} required by min_scanner_versions is missing",
            )
        if _parse_version(ev_item.scanner_version) < _parse_version(min_ver):
            raise ModelTrustError(
                ReasonCode.ERR_EVIDENCE_MISMATCH,
                f"Scanner {scanner_id!r} version {ev_item.scanner_version} < required {min_ver}",
            )


@dataclass(frozen=True)
class AdmissionDecision:
    """Result of evaluating admission or receipt revalidation."""

    allowed: bool
    reason_code: ReasonCode
    message: str
    manifest_sha256: str
    policy_sha256: str
    trust_state_sha256: str
    receipt: AdmissionReceipt | None = None


def evaluate_and_admit(
    *,
    artifact_dir: Path,
    manifest: ArtifactManifest,
    policy: AdmissionPolicy,
    trust_state: TrustState,
    evidence: tuple[EvidenceRecord, ...] = (),
    scanners: tuple[ScannerAdapter, ...] = (),
    signed_evidence: tuple[SignedEvidenceEnvelope, ...] = (),
    issuer_id: str,
    issuer_key_id: str,
    issuer_private_pem: str,
    provenance: ProvenanceVerification | None = None,
    requested_loader: Literal["safetensors_numpy"] = "safetensors_numpy",
    min_state_version: int = 1,
    min_revocation_epoch: int = 0,
    now: datetime | None = None,
    snapshots: dict[str, bytes] | None = None,
) -> AdmissionDecision:
    """Evaluate artifact snapshot, run/verify trusted evidence, and issue signed receipt."""
    eval_time = normalize_utc(now) if now is not None else utc_now()
    trust_state.check_anti_rollback(
        min_state_version=min_state_version,
        min_revocation_epoch=min_revocation_epoch,
    )
    trust_state.resolve_issuer(issuer_key_id, issuer_id, at=eval_time)
    if trust_state.is_manifest_revoked(manifest.manifest_sha256):
        raise ModelTrustError(
            ReasonCode.ERR_MANIFEST_REVOKED,
            f"Manifest {manifest.manifest_sha256} is revoked in trust state",
        )
    if manifest.artifact_format not in policy.allowed_formats:
        raise ModelTrustError(
            ReasonCode.ERR_FORMAT_DISALLOWED,
            f"Artifact format {manifest.artifact_format!r} is disallowed by policy",
        )
    if requested_loader not in policy.allowed_loaders:
        raise ModelTrustError(
            ReasonCode.ERR_LOADER_MISMATCH,
            f"Loader {requested_loader!r} is disallowed by policy",
        )

    effective_total_bytes = min(
        policy.artifact_limits.max_total_bytes,
        policy.loader_restrictions.max_snapshot_bytes,
    )
    if (
        manifest.file_count > policy.artifact_limits.max_files
        or manifest.total_bytes > effective_total_bytes
        or any(e.size > policy.artifact_limits.max_file_bytes for e in manifest.entries)
    ):
        raise ModelTrustError(
            ReasonCode.ERR_BUDGET_EXCEEDED,
            "Manifest exceeds policy artifact_limits or max_snapshot_bytes",
        )

    snapshot_limits = policy.artifact_limits.model_copy(
        update={"max_total_bytes": effective_total_bytes}
    )

    # Capture one verified immutable snapshot so scanners and admission inspect identical bytes.
    active_snapshots = (
        verify_snapshot_map(
            manifest,
            snapshots,
            limits=snapshot_limits,
        )
        if snapshots is not None
        else verify_and_snapshot_manifest(
            artifact_dir,
            manifest,
            limits=snapshot_limits,
            snapshot_bytes=True,
        )
    )

    collected: list[EvidenceRecord] = list(evidence)
    for scanner in scanners:
        collected.append(
            scanner.scan(
                artifact_dir,
                manifest,
                limits=policy.artifact_limits,
                max_tensors=policy.loader_restrictions.max_tensors,
                freshness_ttl_seconds=policy.max_evidence_age_seconds,
                now=eval_time,
                snapshots=active_snapshots,
            )
        )
    for env in signed_evidence:
        collected.append(verify_signed_evidence(env, trust_state, at=eval_time))

    all_evidence = tuple(collected)
    _validate_evidence_set(
        items=all_evidence,
        manifest_sha256=manifest.manifest_sha256,
        policy=policy,
        now=eval_time,
    )

    pub_prov_sha: str | None = None
    if policy.require_publisher_signature or provenance is not None:
        if provenance is None:
            raise ModelTrustError(
                ReasonCode.ERR_PUBLISHER_UNTRUSTED,
                "Policy requires publisher signature verification",
            )
        if provenance.source_kind in ("mock", "deferred"):
            raise ModelTrustError(
                ReasonCode.ERR_EVIDENCE_UNTRUSTED_MOCK,
                f"Mock/deferred provenance rejected ({provenance.source_kind})",
            )
        if not provenance.verified or provenance.manifest_sha256 != manifest.manifest_sha256:
            raise ModelTrustError(
                ReasonCode.ERR_PUBLISHER_UNTRUSTED,
                "Publisher provenance verification did not pass",
            )
        if (
            policy.trusted_publishers
            and provenance.publisher_id not in policy.trusted_publishers
        ):
            raise ModelTrustError(
                ReasonCode.ERR_PUBLISHER_UNTRUSTED,
                f"Publisher {provenance.publisher_id!r} not in policy.trusted_publishers",
            )
        if provenance.key_id is not None and provenance.publisher_id is not None:
            trust_state.resolve_publisher(
                provenance.key_id,
                provenance.publisher_id,
                at=eval_time,
            )
        pub_prov_sha = provenance.provenance_sha256

    receipt = sign_receipt_payload(
        manifest=manifest,
        policy=policy,
        trust_state=trust_state,
        evidence=all_evidence,
        approved_loader=requested_loader,
        issuer_id=issuer_id,
        issuer_key_id=issuer_key_id,
        issuer_private_pem=issuer_private_pem,
        publisher_provenance_sha256=pub_prov_sha,
        issued_at=eval_time,
    )
    return AdmissionDecision(
        allowed=True,
        reason_code=ReasonCode.OK,
        message="Admission approved and signed receipt issued",
        manifest_sha256=manifest.manifest_sha256,
        policy_sha256=policy.policy_sha256(),
        trust_state_sha256=trust_state.trust_state_sha256(),
        receipt=receipt,
    )


def revalidate_receipt(
    *,
    receipt: AdmissionReceipt,
    manifest: ArtifactManifest,
    policy: AdmissionPolicy,
    trust_state: TrustState,
    requested_loader: Literal["safetensors_numpy"] = "safetensors_numpy",
    requested_loader_config: LoaderRestrictions | None = None,
    evidence: tuple[EvidenceRecord, ...] | None = None,
    min_state_version: int = 1,
    min_revocation_epoch: int = 0,
    now: datetime | None = None,
) -> AdmissionDecision:
    """Fail-closed revalidation of an admission receipt against live policy and trust state."""
    check_time = normalize_utc(now) if now is not None else utc_now()
    payload = receipt.payload

    trust_state.check_anti_rollback(
        min_state_version=min_state_version,
        min_revocation_epoch=min_revocation_epoch,
    )

    if payload.issued_at >= payload.expires_at:
        raise ModelTrustError(
            ReasonCode.ERR_RECEIPT_MALFORMED,
            "Receipt issued_at must be strictly earlier than expires_at",
        )
    if check_time < payload.issued_at:
        raise ModelTrustError(
            ReasonCode.ERR_RECEIPT_NOT_YET_VALID,
            "Receipt issued_at is in the future relative to verification time",
        )
    if check_time >= payload.expires_at:
        raise ModelTrustError(
            ReasonCode.ERR_RECEIPT_EXPIRED,
            "Admission receipt has expired",
            details={
                "receipt_id": payload.receipt_id,
                "expires_at": payload.expires_at.isoformat(),
            },
        )

    if trust_state.is_receipt_revoked(payload.receipt_id):
        raise ModelTrustError(
            ReasonCode.ERR_RECEIPT_REVOKED,
            f"Admission receipt {payload.receipt_id} has been revoked",
        )
    if trust_state.is_manifest_revoked(payload.manifest_sha256):
        raise ModelTrustError(
            ReasonCode.ERR_MANIFEST_REVOKED,
            f"Artifact manifest {payload.manifest_sha256} has been revoked",
        )

    # Verify cryptographic signature and issuer key trust before trusting any payload claim.
    verify_receipt_signature(receipt, trust_state, at=check_time)

    # Bind policy, trust state, and revocation state strictly.
    current_policy_sha = policy.policy_sha256()
    if payload.policy_sha256 != current_policy_sha:
        raise ModelTrustError(
            ReasonCode.ERR_POLICY_MISMATCH,
            "Admission policy changed since receipt issuance",
            details={
                "receipt_policy_sha256": payload.policy_sha256,
                "current_policy_sha256": current_policy_sha,
            },
        )
    if (payload.expires_at - payload.issued_at).total_seconds() > policy.receipt_ttl_seconds:
        raise ModelTrustError(
            ReasonCode.ERR_POLICY_MISMATCH,
            "Receipt lifetime exceeds policy.receipt_ttl_seconds",
        )

    current_trust_sha = trust_state.trust_state_sha256()
    if payload.trust_state_sha256 != current_trust_sha:
        raise ModelTrustError(
            ReasonCode.ERR_TRUST_STATE_MISMATCH,
            "Trust state changed since receipt issuance",
            details={
                "receipt_trust_state_sha256": payload.trust_state_sha256,
                "current_trust_state_sha256": current_trust_sha,
            },
        )

    current_rev_sha = trust_state.revocation_state_sha256()
    if payload.revocation_state_sha256 != current_rev_sha:
        raise ModelTrustError(
            ReasonCode.ERR_REVOCATION_STATE_MISMATCH,
            "Revocation state changed since receipt issuance",
        )

    if manifest.manifest_sha256 != payload.manifest_sha256:
        raise ModelTrustError(
            ReasonCode.ERR_HASH_MISMATCH,
            "Artifact manifest digest does not match receipt",
            details={
                "receipt_manifest_sha256": payload.manifest_sha256,
                "manifest_sha256": manifest.manifest_sha256,
            },
        )
    if (
        manifest.file_count != payload.file_count
        or manifest.total_bytes != payload.total_bytes
        or manifest.artifact_format != payload.artifact_format
        or len({e.path for e in manifest.entries}) != len(manifest.entries)
    ):
        raise ModelTrustError(
            ReasonCode.ERR_MANIFEST_INVALID,
            "Manifest summary fields differ from receipt payload",
        )
    effective_total_bytes = min(
        policy.artifact_limits.max_total_bytes,
        policy.loader_restrictions.max_snapshot_bytes,
    )
    if (
        manifest.file_count > policy.artifact_limits.max_files
        or manifest.total_bytes > effective_total_bytes
        or any(e.size > policy.artifact_limits.max_file_bytes for e in manifest.entries)
    ):
        raise ModelTrustError(
            ReasonCode.ERR_BUDGET_EXCEEDED,
            "Manifest exceeds policy artifact_limits or max_snapshot_bytes",
        )

    if payload.artifact_format not in policy.allowed_formats:
        raise ModelTrustError(
            ReasonCode.ERR_FORMAT_DISALLOWED,
            f"Format {payload.artifact_format!r} disallowed by current policy",
        )
    if (
        payload.approved_loader != requested_loader
        or requested_loader not in policy.allowed_loaders
    ):
        raise ModelTrustError(
            ReasonCode.ERR_LOADER_MISMATCH,
            f"Loader {requested_loader!r} not permitted by receipt/policy",
        )

    effective_loader_cfg = requested_loader_config or policy.loader_restrictions
    if (
        payload.loader_config != policy.loader_restrictions
        or effective_loader_cfg != payload.loader_config
    ):
        raise ModelTrustError(
            ReasonCode.ERR_LOADER_CONFIG_FORBIDDEN,
            "Loader configuration violates receipt/policy loader_restrictions",
        )

    if policy.require_publisher_signature and payload.publisher_provenance_sha256 is None:
        raise ModelTrustError(
            ReasonCode.ERR_PUBLISHER_UNTRUSTED,
            "Policy requires publisher signature provenance missing from receipt",
        )

    _validate_evidence_set(
        items=payload.evidence,
        manifest_sha256=manifest.manifest_sha256,
        policy=policy,
        now=check_time,
    )

    if evidence is not None:
        _validate_evidence_set(
            items=evidence,
            manifest_sha256=manifest.manifest_sha256,
            policy=policy,
            now=check_time,
        )
        bound_digests = {b.scanner_id: b.evidence_sha256 for b in payload.evidence}
        supplied_digests = {e.scanner_id: e.evidence_sha256 for e in evidence}
        if bound_digests != supplied_digests:
            raise ModelTrustError(
                ReasonCode.ERR_EVIDENCE_MISMATCH,
                "Supplied evidence digests do not match receipt-bound evidence",
            )

    return AdmissionDecision(
        allowed=True,
        reason_code=ReasonCode.OK,
        message="Admission receipt revalidation succeeded",
        manifest_sha256=manifest.manifest_sha256,
        policy_sha256=current_policy_sha,
        trust_state_sha256=current_trust_sha,
        receipt=receipt,
    )
