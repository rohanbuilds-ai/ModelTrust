"""Generate small synthetic SafeTensors demonstration artifacts for ModelTrust M1."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import yaml
from safetensors.numpy import save as safetensors_save_bytes

from modeltrust.admission import evaluate_and_admit
from modeltrust.crypto import generate_ed25519_keypair
from modeltrust.evidence import BuiltinSafeTensorsScanner, sign_manifest_as_publisher
from modeltrust.manifest import build_manifest
from modeltrust.policy import AdmissionPolicy, ArtifactLimits, LoaderRestrictions
from modeltrust.trust import KeyRecord, TrustState


def generate_demo(base_dir: Path) -> None:
    model_dir = base_dir / "model_package"
    meta_dir = base_dir / "control_plane"
    model_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    # 1. Create a small two-shard synthetic SafeTensors model package (< 10 KB)
    shard1 = safetensors_save_bytes(
        {"embed.weight": np.arange(12, dtype=np.float32).reshape(3, 4)}
    )
    shard2 = safetensors_save_bytes(
        {"head.weight": np.ones((4, 2), dtype=np.float32)}
    )
    (model_dir / "model-00001-of-00002.safetensors").write_bytes(shard1)
    (model_dir / "model-00002-of-00002.safetensors").write_bytes(shard2)
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": len(shard1) + len(shard2)},
                "weight_map": {
                    "embed.weight": "model-00001-of-00002.safetensors",
                    "head.weight": "model-00002-of-00002.safetensors",
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (model_dir / "config.json").write_text(
        json.dumps({"architectures": ["SyntheticTinyMLP"], "hidden_size": 4}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 2. Generate distinct issuer & publisher keys (synthetic demo-only)
    now = datetime.now(UTC).replace(microsecond=0)
    issuer_kid, issuer_priv, issuer_pub = generate_ed25519_keypair()
    pub_kid, pub_priv, pub_pub = generate_ed25519_keypair()

    (meta_dir / "DEMO_ONLY_issuer.pub.pem").write_text(issuer_pub, encoding="utf-8")
    (meta_dir / "DEMO_ONLY_publisher.pub.pem").write_text(pub_pub, encoding="utf-8")

    trust_state = TrustState(
        state_version=1,
        revocation_epoch=0,
        minimum_state_version=1,
        minimum_revocation_epoch=0,
        trusted_issuers=(
            KeyRecord(
                key_id=issuer_kid,
                role="issuer",
                owner_id="demo-gate-issuer",
                public_key_pem=issuer_pub,
                active=True,
                not_before=now - timedelta(days=1),
                not_after=now + timedelta(days=3650),
            ),
        ),
        trusted_publishers=(
            KeyRecord(
                key_id=pub_kid,
                role="publisher",
                owner_id="demo-model-publisher",
                public_key_pem=pub_pub,
                active=True,
                not_before=now - timedelta(days=1),
                not_after=now + timedelta(days=3650),
            ),
        ),
    )

    policy = AdmissionPolicy(
        policy_id="demo-safetensors-strict",
        policy_revision=1,
        allowed_formats=("safetensors",),
        allowed_loaders=("safetensors_numpy",),
        trusted_publishers=("demo-model-publisher",),
        require_publisher_signature=True,
        required_scanners=("modeltrust-safetensors-static",),
        min_scanner_versions={"modeltrust-safetensors-static": "0.1.0"},
        max_evidence_age_seconds=86400 * 30,
        receipt_ttl_seconds=86400 * 30,
        artifact_limits=ArtifactLimits(
            max_files=32,
            max_file_bytes=1024 * 1024,
            max_total_bytes=4 * 1024 * 1024,
        ),
        loader_restrictions=LoaderRestrictions(max_snapshot_bytes=4 * 1024 * 1024, max_tensors=64),
    )

    manifest = build_manifest(model_dir, limits=policy.artifact_limits)
    pub_bundle = sign_manifest_as_publisher(
        manifest_sha256=manifest.manifest_sha256,
        publisher_id="demo-model-publisher",
        key_id=pub_kid,
        private_pem=pub_priv,
        signed_at=now,
    )
    pub_sig_path = meta_dir / "publisher_signature.json"
    pub_sig_path.write_text(
        json.dumps(pub_bundle.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    from modeltrust.evidence import Ed25519PublisherVerifier

    scanner = BuiltinSafeTensorsScanner()
    evidence = scanner.scan(
        model_dir,
        manifest,
        limits=policy.artifact_limits,
        max_tensors=policy.loader_restrictions.max_tensors,
        freshness_ttl_seconds=policy.max_evidence_age_seconds,
        now=now,
    )
    provenance = Ed25519PublisherVerifier().verify(
        pub_sig_path,
        manifest,
        trust_state,
        now=now,
    )

    decision = evaluate_and_admit(
        artifact_dir=model_dir,
        manifest=manifest,
        policy=policy,
        trust_state=trust_state,
        evidence=(evidence,),
        issuer_id="demo-gate-issuer",
        issuer_key_id=issuer_kid,
        issuer_private_pem=issuer_priv,
        provenance=provenance,
        now=now,
    )
    assert decision.receipt is not None

    (meta_dir / "policy.yaml").write_text(
        yaml.safe_dump(policy.model_dump(mode="json"), sort_keys=True),
        encoding="utf-8",
    )
    (meta_dir / "trust_state.yaml").write_text(
        yaml.safe_dump(trust_state.model_dump(mode="json"), sort_keys=True),
        encoding="utf-8",
    )
    (meta_dir / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (meta_dir / "evidence.json").write_text(
        json.dumps(evidence.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (meta_dir / "receipt.json").write_text(
        json.dumps(decision.receipt.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    generate_demo(Path(__file__).resolve().parent / "demo")
    print("Generated synthetic demo bundle under examples/demo/")
