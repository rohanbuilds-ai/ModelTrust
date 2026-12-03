"""Tests for real ModelAudit and OpenSSF Model Signing integrations + fail-closed checks."""

from __future__ import annotations

import base64
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save as safetensors_save_bytes

from modeltrust.admission import evaluate_and_admit
from modeltrust.crypto import generate_ecdsa_p256_keypair
from modeltrust.errors import ModelTrustError, ReasonCode
from modeltrust.evidence import (
    BuiltinSafeTensorsScanner,
    ModelAuditAdapter,
    OpenSSFModelSigningAdapter,
    sign_with_openssf_ecdsa,
)
from modeltrust.loader import load_verified_safetensors_numpy
from modeltrust.manifest import build_manifest
from modeltrust.policy import AdmissionPolicy, ArtifactLimits
from modeltrust.trust import KeyRecord
from tests.conftest import BundleFixture


def test_builtin_scanner_flags_auto_map_in_config(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors").write_bytes(
        safetensors_save_bytes({"w": np.array([1.0], dtype=np.float32)})
    )
    (tmp_path / "config.json").write_text(
        json.dumps({"auto_map": {"AutoModel": "custom.Model"}}),
        encoding="utf-8",
    )
    limits = ArtifactLimits()
    manifest = build_manifest(tmp_path, limits=limits)
    record = BuiltinSafeTensorsScanner().scan(tmp_path, manifest, limits=limits)
    assert record.verdict == "FAIL"
    assert record.source_kind == "real_builtin"
    assert any("DISALLOWED_REMOTE_CODE_KEY" in f for f in record.findings)


def test_real_modelaudit_and_openssf_ecdsa_end_to_end(
    valid_bundle: BundleFixture,
    tmp_path: Path,
) -> None:
    ec_kid, ec_priv, ec_pub = generate_ecdsa_p256_keypair()
    oms_sig_path = tmp_path / "model.oms.sig"
    sign_with_openssf_ecdsa(
        artifact_dir=valid_bundle.model_dir,
        manifest=valid_bundle.manifest,
        limits=valid_bundle.policy.artifact_limits,
        ecdsa_private_pem=ec_priv,
        signature_out=oms_sig_path,
    )

    pub_rec = KeyRecord(
        key_id=ec_kid,
        role="publisher",
        algorithm="ecdsa",
        owner_id="oms-ecdsa-publisher",
        public_key_pem=ec_pub,
        active=True,
        not_before=valid_bundle.now - timedelta(hours=1),
        not_after=valid_bundle.now + timedelta(days=30),
    )
    trust_state = valid_bundle.trust_state.model_copy(
        update={
            "trusted_publishers": (*valid_bundle.trust_state.trusted_publishers, pub_rec),
        }
    )
    policy = AdmissionPolicy(
        policy_id="real-integrations-strict",
        policy_revision=1,
        trusted_publishers=("oms-ecdsa-publisher",),
        require_publisher_signature=True,
        required_scanners=("modeltrust-safetensors-static", "promptfoo-modelaudit"),
        min_scanner_versions={"modeltrust-safetensors-static": "0.1.0"},
        max_evidence_age_seconds=3600,
        receipt_ttl_seconds=3600,
        artifact_limits=valid_bundle.policy.artifact_limits,
        loader_restrictions=valid_bundle.policy.loader_restrictions,
    )

    oms = OpenSSFModelSigningAdapter()
    assert oms.is_available()
    provenance = oms.verify(
        oms_sig_path,
        valid_bundle.manifest,
        trust_state,
        limits=policy.artifact_limits,
        now=valid_bundle.now,
        artifact_dir=valid_bundle.model_dir,
        publisher_id="oms-ecdsa-publisher",
        key_id=ec_kid,
    )
    assert provenance.verified is True
    assert provenance.source_kind == "real_external"

    ma = ModelAuditAdapter()
    assert ma.is_available()
    decision = evaluate_and_admit(
        artifact_dir=valid_bundle.model_dir,
        manifest=valid_bundle.manifest,
        policy=policy,
        trust_state=trust_state,
        scanners=(BuiltinSafeTensorsScanner(), ma),
        issuer_id=valid_bundle.issuer_id,
        issuer_key_id=valid_bundle.issuer_key_id,
        issuer_private_pem=valid_bundle.issuer_priv,
        provenance=provenance,
        now=valid_bundle.now,
    )
    assert decision.allowed and decision.receipt is not None
    assert {e.scanner_id for e in decision.receipt.payload.evidence} == {
        "modeltrust-safetensors-static",
        "promptfoo-modelaudit",
    }

    loaded = load_verified_safetensors_numpy(
        artifact_dir=valid_bundle.model_dir,
        manifest=valid_bundle.manifest,
        receipt=decision.receipt,
        policy=policy,
        trust_state=trust_state,
        now=valid_bundle.now,
    )
    assert set(loaded.merged_tensors()) == {"w1", "w2"}


def test_real_openssf_rejects_tampered_file_and_allow_symlinks_bundle(
    valid_bundle: BundleFixture,
    tmp_path: Path,
) -> None:
    ec_kid, ec_priv, ec_pub = generate_ecdsa_p256_keypair()
    oms_sig_path = tmp_path / "model.oms.sig"
    sign_with_openssf_ecdsa(
        artifact_dir=valid_bundle.model_dir,
        manifest=valid_bundle.manifest,
        limits=valid_bundle.policy.artifact_limits,
        ecdsa_private_pem=ec_priv,
        signature_out=oms_sig_path,
    )
    pub_rec = KeyRecord(
        key_id=ec_kid,
        role="publisher",
        algorithm="ecdsa",
        owner_id="oms-pub",
        public_key_pem=ec_pub,
        active=True,
        not_before=valid_bundle.now - timedelta(hours=1),
        not_after=valid_bundle.now + timedelta(days=30),
    )
    trust_state = valid_bundle.trust_state.model_copy(
        update={"trusted_publishers": (*valid_bundle.trust_state.trusted_publishers, pub_rec)}
    )

    # 1. Inject allow_symlinks=True into bundle payload -> rejected before verification
    raw_bundle = json.loads(oms_sig_path.read_text(encoding="utf-8"))
    stmt = json.loads(base64.b64decode(raw_bundle["dsseEnvelope"]["payload"]).decode("utf-8"))
    stmt["predicate"]["serialization"]["allow_symlinks"] = True
    raw_bundle["dsseEnvelope"]["payload"] = base64.b64encode(
        json.dumps(stmt).encode("utf-8")
    ).decode("ascii")
    symlink_bundle = tmp_path / "symlink_allowed.sig"
    symlink_bundle.write_text(json.dumps(raw_bundle), encoding="utf-8")

    with pytest.raises(ModelTrustError) as exc_sym:
        OpenSSFModelSigningAdapter().verify(
            symlink_bundle,
            valid_bundle.manifest,
            trust_state,
            limits=valid_bundle.policy.artifact_limits,
            now=valid_bundle.now,
            artifact_dir=valid_bundle.model_dir,
            publisher_id="oms-pub",
            key_id=ec_kid,
        )
    assert exc_sym.value.reason_code == ReasonCode.ERR_SYMLINK_REJECTED

    # 2. Wrong ECDSA public key -> rejected fail-closed
    other_kid, _, other_pub = generate_ecdsa_p256_keypair()
    other_rec = KeyRecord(
        key_id=other_kid,
        role="publisher",
        algorithm="ecdsa",
        owner_id="wrong-pub",
        public_key_pem=other_pub,
        active=True,
        not_before=valid_bundle.now - timedelta(hours=1),
        not_after=valid_bundle.now + timedelta(days=30),
    )
    trust_other = trust_state.model_copy(
        update={"trusted_publishers": (*trust_state.trusted_publishers, other_rec)}
    )
    with pytest.raises(ModelTrustError) as exc_key:
        OpenSSFModelSigningAdapter().verify(
            oms_sig_path,
            valid_bundle.manifest,
            trust_other,
            limits=valid_bundle.policy.artifact_limits,
            now=valid_bundle.now,
            artifact_dir=valid_bundle.model_dir,
            publisher_id="wrong-pub",
            key_id=other_kid,
        )
    assert exc_key.value.reason_code == ReasonCode.ERR_PUBLISHER_UNTRUSTED


def test_real_modelaudit_rejects_malformed_safetensors_in_snapshot(tmp_path: Path) -> None:
    pkg = tmp_path / "bad_ma"
    pkg.mkdir()
    (pkg / "bad.safetensors").write_bytes(b"\x10\x00\x00\x00\x00\x00\x00\x00{not_json_header")
    limits = ArtifactLimits(max_files=4, max_file_bytes=1024 * 1024, max_total_bytes=1024 * 1024)
    manifest = build_manifest(pkg, limits=limits)
    with pytest.raises(ModelTrustError) as exc_info:
        ModelAuditAdapter().scan(pkg, manifest, limits=limits)
    assert exc_info.value.reason_code == ReasonCode.ERR_SCAN_FAILED


def test_external_adapters_fail_closed_when_unavailable(
    valid_bundle: BundleFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("importlib.util.find_spec", lambda _name: None)

    ma = ModelAuditAdapter()
    assert not ma.is_available()
    with pytest.raises(ModelTrustError) as exc_ma:
        ma.scan(
            valid_bundle.model_dir,
            valid_bundle.manifest,
            limits=valid_bundle.policy.artifact_limits,
        )
    assert exc_ma.value.reason_code == ReasonCode.ERR_INTEGRATION_UNAVAILABLE

    oms = OpenSSFModelSigningAdapter()
    assert not oms.is_available()
    with pytest.raises(ModelTrustError) as exc_oms:
        oms.verify(
            valid_bundle.publisher_sig_path,
            valid_bundle.manifest,
            valid_bundle.trust_state,
            artifact_dir=valid_bundle.model_dir,
        )
    assert exc_oms.value.reason_code == ReasonCode.ERR_INTEGRATION_UNAVAILABLE


def test_openssf_sigstore_oidc_disabled_fail_closed_in_v0_1(
    valid_bundle: BundleFixture,
    tmp_path: Path,
) -> None:
    """Sigstore OIDC verification must fail closed in v0.1.0 even if configured in TrustState."""
    from modeltrust.trust import SigstoreIdentityRule

    ec_kid, ec_priv, _ = generate_ecdsa_p256_keypair()
    oms_sig_path = tmp_path / "model.oms.sig"
    sign_with_openssf_ecdsa(
        artifact_dir=valid_bundle.model_dir,
        manifest=valid_bundle.manifest,
        limits=valid_bundle.policy.artifact_limits,
        ecdsa_private_pem=ec_priv,
        signature_out=oms_sig_path,
    )
    trust_with_sigstore = valid_bundle.trust_state.model_copy(
        update={
            "trusted_sigstore_identities": (
                SigstoreIdentityRule(
                    publisher_id="sigstore-pub",
                    identity="release@example.org",
                    oidc_issuer="https://accounts.google.com",
                    active=True,
                ),
            )
        }
    )

    oms = OpenSSFModelSigningAdapter()
    # 1. Calling verify without key_id (Sigstore OIDC path) fails closed
    with pytest.raises(ModelTrustError) as exc_oidc:
        oms.verify(
            oms_sig_path,
            valid_bundle.manifest,
            trust_with_sigstore,
            limits=valid_bundle.policy.artifact_limits,
            now=valid_bundle.now,
            artifact_dir=valid_bundle.model_dir,
            publisher_id="sigstore-pub",
            key_id=None,
        )
    assert exc_oidc.value.reason_code == ReasonCode.ERR_INTEGRATION_UNAVAILABLE

    # 2. Passing sigstore_trust_config even with key_id fails closed
    trust_cfg = tmp_path / "sigstore_trust.json"
    trust_cfg.write_text("{}", encoding="utf-8")
    with pytest.raises(ModelTrustError) as exc_cfg:
        oms.verify(
            oms_sig_path,
            valid_bundle.manifest,
            trust_with_sigstore,
            limits=valid_bundle.policy.artifact_limits,
            now=valid_bundle.now,
            artifact_dir=valid_bundle.model_dir,
            publisher_id="sigstore-pub",
            key_id=ec_kid,
            sigstore_trust_config=trust_cfg,
        )
    assert exc_cfg.value.reason_code == ReasonCode.ERR_INTEGRATION_UNAVAILABLE
