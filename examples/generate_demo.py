"""Generate small synthetic SafeTensors demonstration artifacts for ModelTrust."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import yaml
from safetensors.numpy import save as safetensors_save_bytes

from modeltrust.admission import evaluate_and_admit
from modeltrust.crypto import generate_ed25519_keypair, normalize_utc
from modeltrust.evidence import (
    BuiltinSafeTensorsScanner,
    Ed25519PublisherVerifier,
    sign_manifest_as_publisher,
)
from modeltrust.manifest import build_manifest
from modeltrust.policy import AdmissionPolicy, ArtifactLimits, LoaderRestrictions
from modeltrust.trust import KeyRecord, TrustState


def _write_lf_text(path: Path, text: str) -> None:
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


def generate_demo(base_dir: Path, *, now: datetime | None = None) -> None:
    """Generate a synthetic SafeTensors model package and 30-day signed admission bundle."""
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
    _write_lf_text(
        model_dir / "model.safetensors.index.json",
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
    )
    _write_lf_text(
        model_dir / "config.json",
        json.dumps({"architectures": ["SyntheticTinyMLP"], "hidden_size": 4}, indent=2) + "\n",
    )

    # 2. Generate distinct issuer & publisher keys (synthetic demo-only)
    ts = normalize_utc(now) if now is not None else datetime.now(UTC).replace(microsecond=0)
    issuer_kid, issuer_priv, issuer_pub = generate_ed25519_keypair()
    pub_kid, pub_priv, pub_pub = generate_ed25519_keypair()

    _write_lf_text(meta_dir / "DEMO_ONLY_issuer.pub.pem", issuer_pub)
    _write_lf_text(meta_dir / "DEMO_ONLY_publisher.pub.pem", pub_pub)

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
                not_before=ts - timedelta(days=1),
                not_after=ts + timedelta(days=3650),
            ),
        ),
        trusted_publishers=(
            KeyRecord(
                key_id=pub_kid,
                role="publisher",
                owner_id="demo-model-publisher",
                public_key_pem=pub_pub,
                active=True,
                not_before=ts - timedelta(days=1),
                not_after=ts + timedelta(days=3650),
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
        signed_at=ts,
    )
    pub_sig_path = meta_dir / "publisher_signature.json"
    _write_lf_text(
        pub_sig_path,
        json.dumps(pub_bundle.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
    )

    scanner = BuiltinSafeTensorsScanner()
    evidence = scanner.scan(
        model_dir,
        manifest,
        limits=policy.artifact_limits,
        max_tensors=policy.loader_restrictions.max_tensors,
        freshness_ttl_seconds=policy.max_evidence_age_seconds,
        now=ts,
    )
    provenance = Ed25519PublisherVerifier().verify(
        pub_sig_path,
        manifest,
        trust_state,
        now=ts,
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
        now=ts,
    )
    assert decision.receipt is not None

    _write_lf_text(
        meta_dir / "policy.yaml",
        yaml.safe_dump(policy.model_dump(mode="json"), sort_keys=True),
    )
    _write_lf_text(
        meta_dir / "trust_state.yaml",
        yaml.safe_dump(trust_state.model_dump(mode="json"), sort_keys=True),
    )
    _write_lf_text(
        meta_dir / "manifest.json",
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
    )
    _write_lf_text(
        meta_dir / "evidence.json",
        json.dumps(evidence.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
    )
    _write_lf_text(
        meta_dir / "receipt.json",
        json.dumps(decision.receipt.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic ModelTrust demo artifacts.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "demo",
        help="Destination directory for generated model_package/ and control_plane/.",
    )
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    generate_demo(out_dir)
    print(f"Generated synthetic demo bundle under {out_dir}")


if __name__ == "__main__":
    main()
