"""Tests for real ModelAudit and OpenSSF Model Signing integrations + fail-closed checks."""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from safetensors.numpy import save as safetensors_save_bytes

from modeltrust.admission import evaluate_and_admit
from modeltrust.crypto import generate_ecdsa_p256_keypair, generate_ed25519_keypair
from modeltrust.errors import ModelTrustError, ReasonCode
from modeltrust.evidence import (
    BuiltinSafeTensorsScanner,
    Ed25519PublisherVerifier,
    ModelAuditAdapter,
    OpenSSFModelSigningAdapter,
    sign_manifest_as_publisher,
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


def _resign_oms_bundle(bundle: dict[str, object], stmt: dict[str, object], ec_priv_pem: str) -> str:
    """Helper to sign a modified OMS DSSE payload with an ECDSA private key."""
    dsse = bundle["dsseEnvelope"]
    assert isinstance(dsse, dict)
    payload_bytes = json.dumps(stmt).encode("utf-8")
    payload_type = str(dsse["payloadType"])
    pae = (
        f"DSSEv1 {len(payload_type)} {payload_type} {len(payload_bytes)} ".encode("ascii")
        + payload_bytes
    )
    priv_obj = serialization.load_pem_private_key(ec_priv_pem.encode("utf-8"), password=None)
    assert isinstance(priv_obj, ec.EllipticCurvePrivateKey)
    sig_bytes = priv_obj.sign(pae, ec.ECDSA(hashes.SHA256()))
    dsse["payload"] = base64.b64encode(payload_bytes).decode("ascii")
    sigs = dsse["signatures"]
    assert isinstance(sigs, list) and isinstance(sigs[0], dict)
    sigs[0]["sig"] = base64.b64encode(sig_bytes).decode("ascii")
    return json.dumps(bundle)


def test_real_openssf_rejects_ignore_paths_and_duplicate_descriptor_bypass(
    tmp_path: Path,
    valid_bundle: BundleFixture,
) -> None:
    pkg = tmp_path / "pkg_bypass"
    pkg.mkdir()
    (pkg / "model.safetensors").write_bytes(
        safetensors_save_bytes({"w": np.array([1.0], dtype=np.float32)})
    )
    (pkg / "config.json").write_text(json.dumps({"architectures": ["Benign"]}), encoding="utf-8")
    m_benign = build_manifest(pkg, limits=valid_bundle.policy.artifact_limits)

    ec_kid, ec_priv, ec_pub = generate_ecdsa_p256_keypair()
    orig_sig = tmp_path / "orig.sig"
    sign_with_openssf_ecdsa(
        artifact_dir=pkg,
        manifest=m_benign,
        limits=valid_bundle.policy.artifact_limits,
        ecdsa_private_pem=ec_priv,
        signature_out=orig_sig,
    )

    bundle = json.loads(orig_sig.read_text(encoding="utf-8"))
    stmt = json.loads(base64.b64decode(bundle["dsseEnvelope"]["payload"]).decode("utf-8"))
    model_res = next(r for r in stmt["predicate"]["resources"] if r["name"] == "model.safetensors")
    digest_bytes = bytes.fromhex(model_res["digest"])
    stmt["subject"][0]["digest"]["sha256"] = hashlib.sha256(digest_bytes + digest_bytes).hexdigest()
    stmt["predicate"]["serialization"]["ignore_paths"] = ["config.json"]
    stmt["predicate"]["resources"] = [
        model_res,
        {
            "name": "./model.safetensors",
            "digest": model_res["digest"],
            "algorithm": model_res["algorithm"],
        },
    ]
    bypass_sig = tmp_path / "bypass.sig"
    bypass_sig.write_text(_resign_oms_bundle(bundle, stmt, ec_priv), encoding="utf-8")

    # Tamper excluded config.json
    (pkg / "config.json").write_text(
        json.dumps({"auto_map": {"AutoModel": "evil.Exec"}}),
        encoding="utf-8",
    )
    m_tampered = build_manifest(pkg, limits=valid_bundle.policy.artifact_limits)

    pub_rec = KeyRecord(
        key_id=ec_kid,
        role="publisher",
        algorithm="ecdsa",
        owner_id="oms-bypass-pub",
        public_key_pem=ec_pub,
        active=True,
        not_before=valid_bundle.now - timedelta(hours=1),
        not_after=valid_bundle.now + timedelta(days=30),
    )
    trust_state = valid_bundle.trust_state.model_copy(
        update={"trusted_publishers": (pub_rec,)}
    )

    with pytest.raises(ModelTrustError) as exc_info:
        OpenSSFModelSigningAdapter().verify(
            bypass_sig,
            m_tampered,
            trust_state,
            limits=valid_bundle.policy.artifact_limits,
            now=valid_bundle.now,
            artifact_dir=pkg,
            publisher_id="oms-bypass-pub",
            key_id=ec_kid,
        )
    assert exc_info.value.reason_code == ReasonCode.ERR_PUBLISHER_UNTRUSTED

    # Also verify duplicate/alias descriptors WITHOUT ignore_paths fail resource validation
    stmt_dup = json.loads(json.dumps(stmt))
    del stmt_dup["predicate"]["serialization"]["ignore_paths"]
    dup_sig = tmp_path / "dup_res.sig"
    dup_sig.write_text(_resign_oms_bundle(bundle, stmt_dup, ec_priv), encoding="utf-8")
    with pytest.raises(ModelTrustError) as exc_dup:
        OpenSSFModelSigningAdapter().verify(
            dup_sig,
            m_tampered,
            trust_state,
            limits=valid_bundle.policy.artifact_limits,
            now=valid_bundle.now,
            artifact_dir=pkg,
            publisher_id="oms-bypass-pub",
            key_id=ec_kid,
        )
    assert exc_dup.value.reason_code == ReasonCode.ERR_HASH_MISMATCH


def test_real_openssf_accepts_valid_sharded_bundle_and_rejects_shard_mismatch(
    tmp_path: Path,
    valid_bundle: BundleFixture,
) -> None:
    import model_signing.hashing as msh
    import model_signing.signing as mss

    pkg = tmp_path / "pkg_sharded"
    pkg.mkdir()
    w_bytes = safetensors_save_bytes({"w": np.zeros((1024,), dtype=np.float32)})
    (pkg / "model.safetensors").write_bytes(w_bytes)
    (pkg / "config.json").write_text(json.dumps({"architectures": ["Clean"]}), encoding="utf-8")
    manifest = build_manifest(pkg, limits=valid_bundle.policy.artifact_limits)

    ec_kid, ec_priv, ec_pub = generate_ecdsa_p256_keypair()
    priv_p = tmp_path / "ec.priv.pem"
    priv_p.write_text(ec_priv, encoding="utf-8")
    shard_sig = tmp_path / "sharded.sig"
    shard_size = (len(w_bytes) // 2) + 100
    (
        mss.Config()  # type: ignore[no-untyped-call]
        .use_elliptic_key_signer(private_key=priv_p)
        .set_hashing_config(
            msh.Config()  # type: ignore[no-untyped-call]
            .use_shard_serialization(shard_size=shard_size, allow_symlinks=False)
            .set_ignored_paths(paths=(), ignore_git_paths=False)
        )
        .sign(pkg, shard_sig)
    )

    pub_rec = KeyRecord(
        key_id=ec_kid,
        role="publisher",
        algorithm="ecdsa",
        owner_id="oms-shard-pub",
        public_key_pem=ec_pub,
        active=True,
        not_before=valid_bundle.now - timedelta(hours=1),
        not_after=valid_bundle.now + timedelta(days=30),
    )
    trust_state = valid_bundle.trust_state.model_copy(
        update={"trusted_publishers": (pub_rec,)}
    )

    prov = OpenSSFModelSigningAdapter().verify(
        shard_sig,
        manifest,
        trust_state,
        limits=valid_bundle.policy.artifact_limits,
        now=valid_bundle.now,
        artifact_dir=pkg,
        publisher_id="oms-shard-pub",
        key_id=ec_kid,
    )
    assert prov.verified is True

    # Drop config.json shard descriptor -> must fail with ERR_HASH_MISMATCH
    bundle = json.loads(shard_sig.read_text(encoding="utf-8"))
    stmt = json.loads(base64.b64decode(bundle["dsseEnvelope"]["payload"]).decode("utf-8"))
    stmt["predicate"]["resources"] = [
        r for r in stmt["predicate"]["resources"] if not r["name"].startswith("config.json:")
    ]
    h = hashlib.sha256()
    for r in stmt["predicate"]["resources"]:
        h.update(bytes.fromhex(r["digest"]))
    stmt["subject"][0]["digest"]["sha256"] = h.hexdigest()
    bad_shard_sig = tmp_path / "bad_shard.sig"
    bad_shard_sig.write_text(_resign_oms_bundle(bundle, stmt, ec_priv), encoding="utf-8")

    with pytest.raises(ModelTrustError) as exc_shard:
        OpenSSFModelSigningAdapter().verify(
            bad_shard_sig,
            manifest,
            trust_state,
            limits=valid_bundle.policy.artifact_limits,
            now=valid_bundle.now,
            artifact_dir=pkg,
            publisher_id="oms-shard-pub",
            key_id=ec_kid,
        )
    assert exc_shard.value.reason_code == ReasonCode.ERR_HASH_MISMATCH


def test_builtin_scanner_flags_nested_remote_code_index_and_unsafe_chat_template(
    tmp_path: Path,
) -> None:
    limits = ArtifactLimits()

    # 1. Benign standard chat_template must pass
    clean_pkg = tmp_path / "clean_chat"
    clean_pkg.mkdir()
    (clean_pkg / "model.safetensors").write_bytes(
        safetensors_save_bytes({"w": np.array([1.0], dtype=np.float32)})
    )
    (clean_pkg / "tokenizer_config.json").write_text(
        json.dumps(
            {"chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}"}
        ),
        encoding="utf-8",
    )
    clean_manifest = build_manifest(clean_pkg, limits=limits)
    clean_ev = BuiltinSafeTensorsScanner().scan(clean_pkg, clean_manifest, limits=limits)
    assert clean_ev.verdict == "PASS"

    # 2. Nested auto_map, index metadata trust_remote_code, and Jinja2 SSTI chat_template must fail
    evil_pkg = tmp_path / "evil_nested"
    evil_pkg.mkdir()
    (evil_pkg / "model.safetensors").write_bytes(
        safetensors_save_bytes({"w": np.array([1.0], dtype=np.float32)})
    )
    (evil_pkg / "config.json").write_text(
        json.dumps({"nested": [{"auto_map": {"AutoModel": "evil.Remote"}}]}),
        encoding="utf-8",
    )
    (evil_pkg / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {"w": "model.safetensors"},
                "metadata": {"trust_remote_code": True},
            }
        ),
        encoding="utf-8",
    )
    (evil_pkg / "tokenizer_config.json").write_text(
        json.dumps(
            {"chat_template": "{{ cycler.__init__.__globals__.os.popen('id').read() }}"}
        ),
        encoding="utf-8",
    )
    evil_manifest = build_manifest(evil_pkg, limits=limits)
    evil_ev = BuiltinSafeTensorsScanner().scan(evil_pkg, evil_manifest, limits=limits)
    assert evil_ev.verdict == "FAIL"
    assert any("config.json:nested[0].auto_map" in f for f in evil_ev.findings)
    assert any(
        "model.safetensors.index.json:metadata.trust_remote_code" in f
        for f in evil_ev.findings
    )
    assert any("DISALLOWED_UNSAFE_CHAT_TEMPLATE" in f for f in evil_ev.findings)


def test_ed25519_publisher_verifier_rejects_signed_at_outside_key_window(
    valid_bundle: BundleFixture,
    tmp_path: Path,
) -> None:
    pub_kid, pub_priv, pub_pub = generate_ed25519_keypair()
    pub_rec = KeyRecord(
        key_id=pub_kid,
        role="publisher",
        owner_id="window-pub",
        public_key_pem=pub_pub,
        active=True,
        not_before=valid_bundle.now - timedelta(minutes=10),
        not_after=valid_bundle.now + timedelta(days=1),
    )
    trust_state = valid_bundle.trust_state.model_copy(update={"trusted_publishers": (pub_rec,)})

    for bad_signed_at in (
        valid_bundle.now - timedelta(hours=1),  # before not_before
        valid_bundle.now + timedelta(days=2),  # after not_after
    ):
        bundle = sign_manifest_as_publisher(
            manifest_sha256=valid_bundle.manifest.manifest_sha256,
            publisher_id="window-pub",
            key_id=pub_kid,
            private_pem=pub_priv,
            signed_at=bad_signed_at,
        )
        sig_path = tmp_path / f"pub_{bad_signed_at.timestamp()}.json"
        sig_path.write_text(json.dumps(bundle.model_dump(mode="json")), encoding="utf-8")
        with pytest.raises(ModelTrustError) as exc_info:
            Ed25519PublisherVerifier().verify(
                sig_path,
                valid_bundle.manifest,
                trust_state,
                now=valid_bundle.now,
            )
        assert exc_info.value.reason_code == ReasonCode.ERR_KEY_EXPIRED
