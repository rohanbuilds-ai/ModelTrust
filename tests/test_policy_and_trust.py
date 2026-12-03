"""Tests for policies, trust state key separation, rollbacks, receipts, and admission."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from modeltrust.admission import evaluate_and_admit, revalidate_receipt
from modeltrust.crypto import generate_ed25519_keypair
from modeltrust.errors import ModelTrustError, ReasonCode
from modeltrust.evidence import MockScannerAdapter, make_evidence_record
from modeltrust.policy import AdmissionPolicy
from modeltrust.receipt import AdmissionReceipt
from modeltrust.trust import KeyRecord, RevocationRecord, TrustState
from tests.conftest import BundleFixture


def test_trust_state_forbids_publisher_key_in_issuers(valid_bundle: BundleFixture) -> None:
    pub_key = valid_bundle.trust_state.trusted_publishers[0]
    with pytest.raises(ValidationError, match="Key separation violation"):
        TrustState(
            state_version=1,
            revocation_epoch=0,
            trusted_issuers=(
                KeyRecord(
                    key_id=pub_key.key_id,
                    role="issuer",
                    owner_id="sneaky",
                    public_key_pem=pub_key.public_key_pem,
                    active=True,
                    not_before=pub_key.not_before,
                    not_after=pub_key.not_after,
                ),
            ),
            trusted_publishers=(pub_key,),
        )


def test_publisher_key_cannot_sign_receipt(valid_bundle: BundleFixture) -> None:
    with pytest.raises(ModelTrustError) as exc_info:
        evaluate_and_admit(
            artifact_dir=valid_bundle.model_dir,
            manifest=valid_bundle.manifest,
            policy=valid_bundle.policy,
            trust_state=valid_bundle.trust_state,
            evidence=valid_bundle.evidence,
            issuer_id=valid_bundle.publisher_id,
            issuer_key_id=valid_bundle.publisher_key_id,
            issuer_private_pem=valid_bundle.publisher_priv,
            now=valid_bundle.now,
        )
    assert exc_info.value.reason_code == ReasonCode.ERR_PUBLISHER_KEY_AS_ISSUER


def test_receipt_modification_and_signature_forgery_rejected(
    valid_bundle: BundleFixture,
) -> None:
    # Tamper payload field without re-signing
    tampered_payload = valid_bundle.receipt.payload.model_copy(
        update={"expires_at": valid_bundle.now + timedelta(days=99)}
    )
    tampered_receipt = AdmissionReceipt(
        payload=tampered_payload,
        signature_b64=valid_bundle.receipt.signature_b64,
    )
    with pytest.raises(ModelTrustError) as exc_sig:
        revalidate_receipt(
            receipt=tampered_receipt,
            manifest=valid_bundle.manifest,
            policy=valid_bundle.policy,
            trust_state=valid_bundle.trust_state,
            now=valid_bundle.now,
        )
    assert exc_sig.value.reason_code == ReasonCode.ERR_RECEIPT_INVALID_SIGNATURE

    # Forged signature signed by an unknown key claiming trusted issuer ID
    _, rogue_priv, _ = generate_ed25519_keypair()
    from modeltrust.crypto import RECEIPT_SIGNATURE_DOMAIN, canonical_json_bytes, sign_ed25519

    forged_sig = sign_ed25519(
        rogue_priv,
        canonical_json_bytes(valid_bundle.receipt.payload.model_dump(mode="json")),
        domain=RECEIPT_SIGNATURE_DOMAIN,
    )
    forged_receipt = AdmissionReceipt(
        payload=valid_bundle.receipt.payload, signature_b64=forged_sig
    )
    with pytest.raises(ModelTrustError) as exc_forge:
        revalidate_receipt(
            receipt=forged_receipt,
            manifest=valid_bundle.manifest,
            policy=valid_bundle.policy,
            trust_state=valid_bundle.trust_state,
            now=valid_bundle.now,
        )
    assert exc_forge.value.reason_code == ReasonCode.ERR_RECEIPT_INVALID_SIGNATURE


def test_policy_change_after_admission_invalidates_receipt(valid_bundle: BundleFixture) -> None:
    tighter_policy = valid_bundle.policy.model_copy(update={"policy_revision": 2})
    with pytest.raises(ModelTrustError) as exc_info:
        revalidate_receipt(
            receipt=valid_bundle.receipt,
            manifest=valid_bundle.manifest,
            policy=tighter_policy,
            trust_state=valid_bundle.trust_state,
            now=valid_bundle.now,
        )
    assert exc_info.value.reason_code == ReasonCode.ERR_POLICY_MISMATCH


def test_expired_and_future_receipt_rejected(valid_bundle: BundleFixture) -> None:
    with pytest.raises(ModelTrustError) as exc_exp:
        revalidate_receipt(
            receipt=valid_bundle.receipt,
            manifest=valid_bundle.manifest,
            policy=valid_bundle.policy,
            trust_state=valid_bundle.trust_state,
            now=valid_bundle.receipt.payload.expires_at,
        )
    assert exc_exp.value.reason_code == ReasonCode.ERR_RECEIPT_EXPIRED

    with pytest.raises(ModelTrustError) as exc_future:
        revalidate_receipt(
            receipt=valid_bundle.receipt,
            manifest=valid_bundle.manifest,
            policy=valid_bundle.policy,
            trust_state=valid_bundle.trust_state,
            now=valid_bundle.receipt.payload.issued_at - timedelta(seconds=1),
        )
    assert exc_future.value.reason_code == ReasonCode.ERR_RECEIPT_NOT_YET_VALID


def test_revoked_receipt_manifest_key_and_trust_state_changes(
    valid_bundle: BundleFixture,
) -> None:
    # 1. Explicit receipt revocation
    rev_receipt_state = valid_bundle.trust_state.model_copy(
        update={
            "state_version": 2,
            "revocation_epoch": 1,
            "revocations": (
                RevocationRecord(
                    target_type="receipt",
                    target_id=valid_bundle.receipt.payload.receipt_id,
                    reason="compromised host",
                    revoked_at=valid_bundle.now,
                ),
            ),
        }
    )
    with pytest.raises(ModelTrustError) as exc_rev:
        revalidate_receipt(
            receipt=valid_bundle.receipt,
            manifest=valid_bundle.manifest,
            policy=valid_bundle.policy,
            trust_state=rev_receipt_state,
            now=valid_bundle.now,
        )
    assert exc_rev.value.reason_code == ReasonCode.ERR_RECEIPT_REVOKED

    # 2. Manifest revocation
    rev_manifest_state = valid_bundle.trust_state.model_copy(
        update={
            "state_version": 2,
            "revocation_epoch": 1,
            "revocations": (
                RevocationRecord(
                    target_type="manifest",
                    target_id=valid_bundle.manifest.manifest_sha256,
                    reason="recalled weights",
                    revoked_at=valid_bundle.now,
                ),
            ),
        }
    )
    with pytest.raises(ModelTrustError) as exc_man:
        revalidate_receipt(
            receipt=valid_bundle.receipt,
            manifest=valid_bundle.manifest,
            policy=valid_bundle.policy,
            trust_state=rev_manifest_state,
            now=valid_bundle.now,
        )
    assert exc_man.value.reason_code == ReasonCode.ERR_MANIFEST_REVOKED

    # 3. Unrelated trust-store / epoch change still invalidates bound receipts
    changed_trust = valid_bundle.trust_state.model_copy(
        update={"state_version": 2, "revocation_epoch": 1}
    )
    with pytest.raises(ModelTrustError) as exc_ts:
        revalidate_receipt(
            receipt=valid_bundle.receipt,
            manifest=valid_bundle.manifest,
            policy=valid_bundle.policy,
            trust_state=changed_trust,
            now=valid_bundle.now,
        )
    assert exc_ts.value.reason_code == ReasonCode.ERR_TRUST_STATE_MISMATCH

    # 4. Anti-rollback floor check
    with pytest.raises(ModelTrustError) as exc_rb:
        revalidate_receipt(
            receipt=valid_bundle.receipt,
            manifest=valid_bundle.manifest,
            policy=valid_bundle.policy,
            trust_state=valid_bundle.trust_state,
            min_state_version=2,
            now=valid_bundle.now,
        )
    assert exc_rb.value.reason_code == ReasonCode.ERR_TRUST_STATE_ROLLBACK


def test_unknown_issuer_rejected(valid_bundle: BundleFixture) -> None:
    kid, priv, pub = generate_ed25519_keypair()
    empty_trust = valid_bundle.trust_state.model_copy(update={"trusted_issuers": ()})
    with pytest.raises(ModelTrustError) as exc_info:
        evaluate_and_admit(
            artifact_dir=valid_bundle.model_dir,
            manifest=valid_bundle.manifest,
            policy=valid_bundle.policy,
            trust_state=empty_trust,
            evidence=valid_bundle.evidence,
            issuer_id="unknown-issuer",
            issuer_key_id=kid,
            issuer_private_pem=priv,
            now=valid_bundle.now,
        )
    assert exc_info.value.reason_code == ReasonCode.ERR_UNTRUSTED_ISSUER
    del pub


def test_stale_mismatched_missing_and_mock_evidence_rejected(
    valid_bundle: BundleFixture,
) -> None:
    # Missing evidence
    with pytest.raises(ModelTrustError) as exc_missing:
        evaluate_and_admit(
            artifact_dir=valid_bundle.model_dir,
            manifest=valid_bundle.manifest,
            policy=valid_bundle.policy,
            trust_state=valid_bundle.trust_state,
            evidence=(),
            issuer_id=valid_bundle.issuer_id,
            issuer_key_id=valid_bundle.issuer_key_id,
            issuer_private_pem=valid_bundle.issuer_priv,
            now=valid_bundle.now,
        )
    assert exc_missing.value.reason_code == ReasonCode.ERR_EVIDENCE_MISSING

    # Mock evidence rejected even if verdict == PASS
    mock_ev = MockScannerAdapter().scan(
        valid_bundle.model_dir,
        valid_bundle.manifest,
        limits=valid_bundle.policy.artifact_limits,
        now=valid_bundle.now,
    )
    mock_policy = AdmissionPolicy(
        policy_id="allow-mock-id",
        policy_revision=1,
        required_scanners=("mock-scanner",),
    )
    with pytest.raises(ModelTrustError) as exc_mock:
        evaluate_and_admit(
            artifact_dir=valid_bundle.model_dir,
            manifest=valid_bundle.manifest,
            policy=mock_policy,
            trust_state=valid_bundle.trust_state,
            evidence=(mock_ev,),
            issuer_id=valid_bundle.issuer_id,
            issuer_key_id=valid_bundle.issuer_key_id,
            issuer_private_pem=valid_bundle.issuer_priv,
            now=valid_bundle.now,
        )
    assert exc_mock.value.reason_code == ReasonCode.ERR_EVIDENCE_UNTRUSTED_MOCK

    # Stale evidence
    stale_ev = make_evidence_record(
        scanner_id="modeltrust-safetensors-static",
        scanner_version="0.1.0",
        manifest_sha256=valid_bundle.manifest.manifest_sha256,
        collected_at=valid_bundle.now - timedelta(hours=3),
        freshness_ttl_seconds=3600,
        verdict="PASS",
        source_kind="real_builtin",
    )
    with pytest.raises(ModelTrustError) as exc_stale:
        evaluate_and_admit(
            artifact_dir=valid_bundle.model_dir,
            manifest=valid_bundle.manifest,
            policy=valid_bundle.policy,
            trust_state=valid_bundle.trust_state,
            evidence=(stale_ev,),
            issuer_id=valid_bundle.issuer_id,
            issuer_key_id=valid_bundle.issuer_key_id,
            issuer_private_pem=valid_bundle.issuer_priv,
            now=valid_bundle.now,
        )
    assert exc_stale.value.reason_code == ReasonCode.ERR_EVIDENCE_STALE

    # Mismatched manifest digest in evidence
    wrong_manifest_ev = make_evidence_record(
        scanner_id="modeltrust-safetensors-static",
        scanner_version="0.1.0",
        manifest_sha256="0" * 64,
        collected_at=valid_bundle.now,
        freshness_ttl_seconds=3600,
        verdict="PASS",
        source_kind="real_builtin",
    )
    with pytest.raises(ModelTrustError) as exc_mismatch:
        evaluate_and_admit(
            artifact_dir=valid_bundle.model_dir,
            manifest=valid_bundle.manifest,
            policy=valid_bundle.policy,
            trust_state=valid_bundle.trust_state,
            evidence=(wrong_manifest_ev,),
            issuer_id=valid_bundle.issuer_id,
            issuer_key_id=valid_bundle.issuer_key_id,
            issuer_private_pem=valid_bundle.issuer_priv,
            now=valid_bundle.now,
        )
    assert exc_mismatch.value.reason_code == ReasonCode.ERR_EVIDENCE_MISMATCH


def test_malformed_inputs_fail_closed(tmp_path: Path) -> None:
    from modeltrust.evidence import load_evidence_record
    from modeltrust.manifest import load_manifest
    from modeltrust.policy import load_policy
    from modeltrust.receipt import load_receipt
    from modeltrust.trust import load_trust_state

    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not: [valid", encoding="utf-8")

    for fn, expected in [
        (load_policy, ReasonCode.ERR_POLICY_INVALID),
        (load_trust_state, ReasonCode.ERR_TRUST_STATE_INVALID),
        (load_manifest, ReasonCode.ERR_MANIFEST_INVALID),
        (load_receipt, ReasonCode.ERR_RECEIPT_MALFORMED),
        (load_evidence_record, ReasonCode.ERR_EVIDENCE_MISMATCH),
    ]:
        with pytest.raises(ModelTrustError) as exc:
            fn(bad_file)
        assert exc.value.reason_code == expected

