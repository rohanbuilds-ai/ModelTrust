"""Verified SafeTensors NumPy loader using immutable in-memory byte snapshots.

Verification decision point and concurrent revocation limits:
1. `revalidate_receipt()` verifies receipt signature, policy digest, trust-state digest,
   revocation-state digest, TTL, evidence freshness, and loader constraints before any weight
   bytes are read.
2. `verify_and_snapshot_manifest(..., snapshot_bytes=True)` opens each expected file once under
   O_NOFOLLOW / reparse-point rejection, validates file regularity and bounds, computes SHA-256,
   and captures an immutable `bytes` snapshot in RAM. No mutable disk path is reopened afterward.
3. All SafeTensors shards are validated and parsed from those in-memory `bytes` snapshots before
   any tensors are returned (preventing partial multi-file loads).
4. Concurrency boundary: an external revocation written *after* step (1) completes and while
   in-memory parsing is running cannot preempt an already-admitted load; applications requiring
   post-load revocation must re-check `revalidate_receipt()` at inference request boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from numpy.typing import NDArray
from safetensors.numpy import load as safetensors_load_bytes

from modeltrust.admission import revalidate_receipt
from modeltrust.crypto import sha256_bytes
from modeltrust.errors import ModelTrustError, ReasonCode
from modeltrust.evidence import EvidenceRecord
from modeltrust.manifest import (
    ArtifactManifest,
    validate_safetensors_bytes,
    verify_and_snapshot_manifest,
)
from modeltrust.parsing import strict_parse_json
from modeltrust.policy import AdmissionPolicy, LoaderRestrictions
from modeltrust.receipt import AdmissionReceipt
from modeltrust.trust import TrustState


@dataclass(frozen=True)
class VerifiedLoadResult:
    """Immutable result of verified multi-file SafeTensors NumPy loading."""

    manifest_sha256: str
    receipt_id: str
    shards: dict[str, dict[str, NDArray[Any]]]
    configs: dict[str, dict[str, Any]]
    snapshot_digests: dict[str, str]

    def merged_tensors(self) -> dict[str, NDArray[Any]]:
        """Merge tensors across shards, failing on duplicate tensor names."""
        merged: dict[str, NDArray[Any]] = {}
        for shard_name, shard_tensors in self.shards.items():
            for tensor_name, arr in shard_tensors.items():
                if tensor_name in merged:
                    raise ModelTrustError(
                        ReasonCode.ERR_SAFETENSORS_INVALID,
                        f"Duplicate tensor {tensor_name!r} across shards (including {shard_name})",
                    )
                merged[tensor_name] = arr
        return merged


def load_verified_safetensors_numpy(
    *,
    artifact_dir: Path,
    manifest: ArtifactManifest,
    receipt: AdmissionReceipt,
    policy: AdmissionPolicy,
    trust_state: TrustState,
    loader_config: LoaderRestrictions | None = None,
    evidence: tuple[EvidenceRecord, ...] | None = None,
    min_state_version: int = 1,
    min_revocation_epoch: int = 0,
    now: datetime | None = None,
) -> VerifiedLoadResult:
    """Revalidate receipt/policy/trust state, snapshot verified bytes, and load SafeTensors."""
    revalidate_receipt(
        receipt=receipt,
        manifest=manifest,
        policy=policy,
        trust_state=trust_state,
        requested_loader="safetensors_numpy",
        requested_loader_config=loader_config,
        evidence=evidence,
        min_state_version=min_state_version,
        min_revocation_epoch=min_revocation_epoch,
        now=now,
    )

    # Single-pass O_NOFOLLOW snapshot of all manifest entries. No source path is reopened later.
    snapshot_limits = policy.artifact_limits.model_copy(
        update={
            "max_total_bytes": min(
                policy.artifact_limits.max_total_bytes,
                policy.loader_restrictions.max_snapshot_bytes,
            )
        }
    )
    snapshots = verify_and_snapshot_manifest(
        artifact_dir,
        manifest,
        limits=snapshot_limits,
        snapshot_bytes=True,
    )

    total_snapshot_bytes = sum(len(raw) for raw in snapshots.values())
    if total_snapshot_bytes > policy.loader_restrictions.max_snapshot_bytes:
        raise ModelTrustError(
            ReasonCode.ERR_BUDGET_EXCEEDED,
            f"Snapshot total bytes ({total_snapshot_bytes}) exceed loader max_snapshot_bytes "
            f"({policy.loader_restrictions.max_snapshot_bytes})",
        )

    staged_shards: dict[str, dict[str, NDArray[Any]]] = {}
    staged_configs: dict[str, dict[str, Any]] = {}
    snapshot_digests: dict[str, str] = {}
    total_tensors = 0

    for entry in manifest.entries:
        raw_bytes = snapshots[entry.path]
        snapshot_digests[entry.path] = sha256_bytes(raw_bytes)
        if entry.role == "weights":
            info = validate_safetensors_bytes(
                raw_bytes,
                filename=entry.path,
                max_tensors=policy.loader_restrictions.max_tensors,
            )
            total_tensors += info.tensor_count
            if total_tensors > policy.loader_restrictions.max_tensors:
                raise ModelTrustError(
                    ReasonCode.ERR_BUDGET_EXCEEDED,
                    f"Total tensor count {total_tensors} exceeds max_tensors "
                    f"{policy.loader_restrictions.max_tensors}",
                )
            try:
                loaded_tensors = safetensors_load_bytes(raw_bytes)
            except Exception as exc:
                raise ModelTrustError(
                    ReasonCode.ERR_SAFETENSORS_INVALID,
                    f"safetensors.numpy.load failed for verified snapshot {entry.path}: {exc}",
                ) from exc
            staged_shards[entry.path] = loaded_tensors
        elif entry.role in ("config", "index", "metadata"):
            try:
                raw_text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ModelTrustError(
                    ReasonCode.ERR_MANIFEST_INVALID,
                    f"Invalid UTF-8 in verified snapshot {entry.path}: {exc}",
                ) from exc
            parsed = strict_parse_json(
                raw_text,
                error_code=ReasonCode.ERR_MANIFEST_INVALID,
                label=f"verified snapshot {entry.path}",
            )
            staged_configs[entry.path] = parsed

    if not staged_shards:
        raise ModelTrustError(
            ReasonCode.ERR_MANIFEST_INVALID,
            "No SafeTensors weight shards loaded from manifest",
        )

    # Atomic return: staged_shards and staged_configs are only exposed once every file succeeded.
    return VerifiedLoadResult(
        manifest_sha256=manifest.manifest_sha256,
        receipt_id=receipt.payload.receipt_id,
        shards=staged_shards,
        configs=staged_configs,
        snapshot_digests=snapshot_digests,
    )
