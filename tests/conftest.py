"""Shared synthetic SafeTensors fixtures and key/policy builders for tests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save as safetensors_save_bytes

from modeltrust.admission import evaluate_and_admit
from modeltrust.crypto import generate_ed25519_keypair
from modeltrust.evidence import (
    BuiltinSafeTensorsScanner,
    Ed25519PublisherVerifier,
    EvidenceRecord,
    sign_manifest_as_publisher,
)
from modeltrust.manifest import ArtifactManifest, build_manifest
from modeltrust.policy import AdmissionPolicy, ArtifactLimits, LoaderRestrictions
from modeltrust.receipt import AdmissionReceipt
from modeltrust.trust import KeyRecord, TrustState


@dataclass
class BundleFixture:
    model_dir: Path
    manifest: ArtifactManifest
    policy: AdmissionPolicy
    trust_state: TrustState
    evidence: tuple[EvidenceRecord, ...]
    receipt: AdmissionReceipt
    issuer_id: str
    issuer_key_id: str
    issuer_priv: str
    issuer_pub: str
    publisher_id: str
    publisher_key_id: str
    publisher_priv: str
    publisher_pub: str
    publisher_sig_path: Path
    now: datetime


@pytest.fixture()
def fixed_now() -> datetime:
    return datetime(2026, 12, 3, 12, 0, 0, tzinfo=UTC)


@pytest.fixture()
def valid_bundle(tmp_path: Path, fixed_now: datetime) -> BundleFixture:
    model_dir = tmp_path / "model_pkg"
    model_dir.mkdir()

    shard1 = safetensors_save_bytes({"w1": np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)})
    shard2 = safetensors_save_bytes({"w2": np.array([5.0, 6.0], dtype=np.float32)})
    (model_dir / "model-00001-of-00002.safetensors").write_bytes(shard1)
    (model_dir / "model-00002-of-00002.safetensors").write_bytes(shard2)
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": len(shard1) + len(shard2)},
                "weight_map": {
                    "w1": "model-00001-of-00002.safetensors",
                    "w2": "model-00002-of-00002.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "config.json").write_text(
        json.dumps({"architectures": ["TinyTest"], "hidden_size": 2}),
        encoding="utf-8",
    )

    issuer_kid, issuer_priv, issuer_pub = generate_ed25519_keypair()
    pub_kid, pub_priv, pub_pub = generate_ed25519_keypair()

    trust_state = TrustState(
        state_version=1,
        revocation_epoch=0,
        minimum_state_version=1,
        minimum_revocation_epoch=0,
        trusted_issuers=(
            KeyRecord(
                key_id=issuer_kid,
                role="issuer",
                owner_id="gate-issuer-1",
                public_key_pem=issuer_pub,
                active=True,
                not_before=fixed_now - timedelta(hours=1),
                not_after=fixed_now + timedelta(days=30),
            ),
        ),
        trusted_publishers=(
            KeyRecord(
                key_id=pub_kid,
                role="publisher",
                owner_id="acme-ml",
                public_key_pem=pub_pub,
                active=True,
                not_before=fixed_now - timedelta(hours=1),
                not_after=fixed_now + timedelta(days=30),
            ),
        ),
    )

    policy = AdmissionPolicy(
        policy_id="test-strict",
        policy_revision=1,
        trusted_publishers=("acme-ml",),
        require_publisher_signature=True,
        required_scanners=("modeltrust-safetensors-static",),
        min_scanner_versions={"modeltrust-safetensors-static": "0.1.0"},
        max_evidence_age_seconds=3600,
        receipt_ttl_seconds=3600,
        artifact_limits=ArtifactLimits(
            max_files=16,
            max_file_bytes=1024 * 1024,
            max_total_bytes=2 * 1024 * 1024,
        ),
        loader_restrictions=LoaderRestrictions(
            max_snapshot_bytes=2 * 1024 * 1024,
            max_tensors=64,
        ),
    )

    manifest = build_manifest(model_dir, limits=policy.artifact_limits)
    pub_bundle = sign_manifest_as_publisher(
        manifest_sha256=manifest.manifest_sha256,
        publisher_id="acme-ml",
        key_id=pub_kid,
        private_pem=pub_priv,
        signed_at=fixed_now,
    )
    pub_sig_path = tmp_path / "publisher_signature.json"
    pub_sig_path.write_text(json.dumps(pub_bundle.model_dump(mode="json")), encoding="utf-8")

    evidence = (
        BuiltinSafeTensorsScanner().scan(
            model_dir,
            manifest,
            limits=policy.artifact_limits,
            max_tensors=policy.loader_restrictions.max_tensors,
            freshness_ttl_seconds=policy.max_evidence_age_seconds,
            now=fixed_now,
        ),
    )
    provenance = Ed25519PublisherVerifier().verify(
        pub_sig_path, manifest, trust_state, now=fixed_now
    )

    decision = evaluate_and_admit(
        artifact_dir=model_dir,
        manifest=manifest,
        policy=policy,
        trust_state=trust_state,
        evidence=evidence,
        issuer_id="gate-issuer-1",
        issuer_key_id=issuer_kid,
        issuer_private_pem=issuer_priv,
        provenance=provenance,
        now=fixed_now,
    )
    assert decision.receipt is not None

    return BundleFixture(
        model_dir=model_dir,
        manifest=manifest,
        policy=policy,
        trust_state=trust_state,
        evidence=evidence,
        receipt=decision.receipt,
        issuer_id="gate-issuer-1",
        issuer_key_id=issuer_kid,
        issuer_priv=issuer_priv,
        issuer_pub=issuer_pub,
        publisher_id="acme-ml",
        publisher_key_id=pub_kid,
        publisher_priv=pub_priv,
        publisher_pub=pub_pub,
        publisher_sig_path=pub_sig_path,
        now=fixed_now,
    )
