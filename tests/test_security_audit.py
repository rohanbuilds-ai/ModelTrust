"""Regression tests for M2 core security boundary audit findings."""

from __future__ import annotations

import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save as safetensors_save_bytes

from modeltrust.cli import run_cli
from modeltrust.crypto import generate_ed25519_keypair
from modeltrust.errors import ExitCode, ModelTrustError, ReasonCode
from modeltrust.evidence import (
    load_authenticated_evidence,
    make_evidence_record,
    sign_evidence_record,
)
from modeltrust.fs_safe import read_private_key_secure, write_private_key_secure
from modeltrust.manifest import build_manifest
from modeltrust.parsing import strict_parse_json, strict_parse_yaml
from modeltrust.trust import KeyRecord
from tests.conftest import BundleFixture


def test_unsigned_forged_evidence_json_rejected_by_authenticated_loader(
    valid_bundle: BundleFixture,
    tmp_path: Path,
) -> None:
    """Caller-supplied unsigned EvidenceRecord JSON must never be accepted as trusted."""
    forged = make_evidence_record(
        scanner_id="modeltrust-safetensors-static",
        scanner_version="0.1.0",
        manifest_sha256=valid_bundle.manifest.manifest_sha256,
        collected_at=valid_bundle.now,
        freshness_ttl_seconds=3600,
        verdict="PASS",
        source_kind="real_builtin",
    )
    ev_path = tmp_path / "forged_unsigned.json"
    ev_path.write_text(json.dumps(forged.model_dump(mode="json")), encoding="utf-8")

    with pytest.raises(ModelTrustError) as exc_info:
        load_authenticated_evidence(ev_path, valid_bundle.trust_state, now=valid_bundle.now)
    assert exc_info.value.reason_code == ReasonCode.ERR_EVIDENCE_FORGED


def test_signed_evidence_verified_with_trusted_scanner_key_and_rejects_tampering(
    valid_bundle: BundleFixture,
    tmp_path: Path,
) -> None:
    sc_kid, sc_priv, sc_pub = generate_ed25519_keypair()
    sc_rec = KeyRecord(
        key_id=sc_kid,
        role="scanner",
        owner_id="trusted-ci-scanner",
        public_key_pem=sc_pub,
        active=True,
        not_before=valid_bundle.now - timedelta(hours=1),
        not_after=valid_bundle.now + timedelta(days=10),
    )
    trust_state = valid_bundle.trust_state.model_copy(
        update={"trusted_scanners": (sc_rec,)}
    )
    ev = valid_bundle.evidence[0]
    env = sign_evidence_record(
        evidence=ev,
        signer_id="trusted-ci-scanner",
        signer_key_id=sc_kid,
        signer_private_pem=sc_priv,
        signer_role="scanner",
    )
    ev_path = tmp_path / "signed_ev.json"
    ev_path.write_text(json.dumps(env.model_dump(mode="json")), encoding="utf-8")

    verified = load_authenticated_evidence(ev_path, trust_state, now=valid_bundle.now)
    assert verified == ev

    # Tamper finding / verdict after signing -> rejected
    bad_ev = make_evidence_record(
        scanner_id="other-scanner",
        scanner_version="0.1.0",
        manifest_sha256=valid_bundle.manifest.manifest_sha256,
        collected_at=valid_bundle.now,
        freshness_ttl_seconds=3600,
        verdict="PASS",
        source_kind="real_builtin",
    )
    tampered_env = env.model_copy(update={"evidence": bad_ev})
    bad_path = tmp_path / "tampered_ev.json"
    bad_path.write_text(json.dumps(tampered_env.model_dump(mode="json")), encoding="utf-8")
    with pytest.raises(ModelTrustError) as exc_bad:
        load_authenticated_evidence(bad_path, trust_state, now=valid_bundle.now)
    assert exc_bad.value.reason_code == ReasonCode.ERR_EVIDENCE_FORGED


def test_parent_directory_symlink_or_junction_rejected(tmp_path: Path) -> None:
    real_parent = tmp_path / "real_parent"
    real_parent.mkdir()
    pkg = real_parent / "pkg"
    pkg.mkdir()
    (pkg / "w.safetensors").write_bytes(
        safetensors_save_bytes({"w": np.array([1.0], dtype=np.float32)})
    )

    alias_parent = tmp_path / "alias_parent"
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(real_parent), str(alias_parent))
    else:
        os.symlink(real_parent, alias_parent)

    with pytest.raises(ModelTrustError) as exc_info:
        build_manifest(alias_parent / "pkg")
    assert exc_info.value.reason_code == ReasonCode.ERR_SYMLINK_REJECTED


@pytest.mark.parametrize(
    "bad_json",
    [
        '{"a": 1, "a": 2}',
        '{"a": NaN}',
        '{"a": Infinity}',
    ],
)
def test_strict_json_rejects_duplicate_keys_and_non_standard_constants(bad_json: str) -> None:
    with pytest.raises(ModelTrustError) as exc_info:
        strict_parse_json(bad_json, error_code=ReasonCode.ERR_POLICY_INVALID, label="test")
    assert exc_info.value.reason_code == ReasonCode.ERR_POLICY_INVALID


@pytest.mark.parametrize(
    "bad_yaml",
    [
        "a: 1\na: 2\n",
        "base: &anchor\n  x: 1\nref: *anchor\n",
        "123: value\n",
    ],
)
def test_strict_yaml_rejects_duplicate_keys_aliases_and_non_string_keys(bad_yaml: str) -> None:
    with pytest.raises(ModelTrustError) as exc_info:
        strict_parse_yaml(bad_yaml, error_code=ReasonCode.ERR_POLICY_INVALID, label="test")
    assert exc_info.value.reason_code == ReasonCode.ERR_POLICY_INVALID


def test_private_key_permissions_enforced_and_no_private_keys_in_demo(tmp_path: Path) -> None:
    _, priv_pem, _ = generate_ed25519_keypair()
    priv_path = tmp_path / "test.priv.pem"
    write_private_key_secure(priv_path, priv_pem)
    assert read_private_key_secure(priv_path) == priv_pem

    if os.name == "posix":
        assert (os.stat(priv_path).st_mode & 0o077) == 0
        os.chmod(priv_path, 0o644)
        with pytest.raises(ModelTrustError) as exc_perm:
            read_private_key_secure(priv_path)
        assert exc_perm.value.reason_code == ReasonCode.ERR_TRUST_STATE_INVALID

    # Ensure committed demo directory contains zero private keys
    repo_root = Path(__file__).resolve().parent.parent
    demo_dir = repo_root / "examples" / "demo"
    if demo_dir.exists():
        for p in demo_dir.rglob("*"):
            if p.is_file():
                content = p.read_text(encoding="utf-8", errors="ignore")
                assert "PRIVATE KEY" not in content, f"Private key leaked in {p}"


def test_cli_admit_rejects_unsigned_evidence_flag(
    valid_bundle: BundleFixture,
    tmp_path: Path,
) -> None:
    ev_path = tmp_path / "unsigned.json"
    ev_path.write_text(
        json.dumps(valid_bundle.evidence[0].model_dump(mode="json")),
        encoding="utf-8",
    )
    rc = run_cli(
        [
            "admit",
            str(valid_bundle.model_dir),
            "--manifest",
            str(ev_path),  # intentionally bogus; CLI flag itself rejects unknown --evidence
            "--evidence",
            str(ev_path),
        ]
    )
    assert rc == ExitCode.INPUT_OR_PATH_ERROR


def test_receipt_invalidated_when_issued_at_outside_issuer_key_window(
    valid_bundle: BundleFixture,
) -> None:
    from modeltrust.admission import revalidate_receipt
    from modeltrust.crypto import RECEIPT_SIGNATURE_DOMAIN, canonical_json_bytes, sign_ed25519
    from modeltrust.receipt import AdmissionReceipt

    # Issuer key becomes valid 15m before check_time, while receipt claims issued_at 30m before
    # check_time (still within 3600s TTL so not expired, but issued before key.not_before).
    narrow_issuers = tuple(
        k.model_copy(update={"not_before": valid_bundle.now - timedelta(minutes=15)})
        if k.key_id == valid_bundle.issuer_key_id
        else k
        for k in valid_bundle.trust_state.trusted_issuers
    )
    narrow_trust = valid_bundle.trust_state.model_copy(update={"trusted_issuers": narrow_issuers})
    early_ts = valid_bundle.now - timedelta(minutes=30)
    backdated_payload = valid_bundle.receipt.payload.model_copy(
        update={
            "issued_at": early_ts,
            "expires_at": early_ts + timedelta(seconds=valid_bundle.policy.receipt_ttl_seconds),
            "trust_state_sha256": narrow_trust.trust_state_sha256(),
            "revocation_state_sha256": narrow_trust.revocation_state_sha256(),
        }
    )
    sig = sign_ed25519(
        valid_bundle.issuer_priv,
        canonical_json_bytes(backdated_payload.model_dump(mode="json")),
        domain=RECEIPT_SIGNATURE_DOMAIN,
    )
    backdated_receipt = AdmissionReceipt(payload=backdated_payload, signature_b64=sig)
    with pytest.raises(ModelTrustError) as exc_info:
        revalidate_receipt(
            receipt=backdated_receipt,
            manifest=valid_bundle.manifest,
            policy=valid_bundle.policy,
            trust_state=narrow_trust,
            now=valid_bundle.now,
        )
    assert exc_info.value.reason_code == ReasonCode.ERR_KEY_EXPIRED


def test_evidence_collected_at_outside_scanner_key_window_rejected(
    valid_bundle: BundleFixture,
    tmp_path: Path,
) -> None:
    sc_kid, sc_priv, sc_pub = generate_ed25519_keypair()
    sc_rec = KeyRecord(
        key_id=sc_kid,
        role="scanner",
        owner_id="ci-scanner",
        public_key_pem=sc_pub,
        active=True,
        not_before=valid_bundle.now - timedelta(minutes=5),
        not_after=valid_bundle.now + timedelta(days=1),
    )
    trust_state = valid_bundle.trust_state.model_copy(update={"trusted_scanners": (sc_rec,)})
    stale_collected_ev = make_evidence_record(
        scanner_id="modeltrust-safetensors-static",
        scanner_version="0.1.0",
        manifest_sha256=valid_bundle.manifest.manifest_sha256,
        collected_at=valid_bundle.now - timedelta(minutes=10),  # precedes scanner key not_before
        freshness_ttl_seconds=3600,
        verdict="PASS",
        source_kind="real_builtin",
    )
    env = sign_evidence_record(
        evidence=stale_collected_ev,
        signer_id="ci-scanner",
        signer_key_id=sc_kid,
        signer_private_pem=sc_priv,
        signer_role="scanner",
    )
    ev_path = tmp_path / "backdated_signed_ev.json"
    ev_path.write_text(json.dumps(env.model_dump(mode="json")), encoding="utf-8")
    with pytest.raises(ModelTrustError) as exc_info:
        load_authenticated_evidence(ev_path, trust_state, now=valid_bundle.now)
    assert exc_info.value.reason_code == ReasonCode.ERR_KEY_EXPIRED


def test_subprocess_env_scrubbing_and_incremental_output_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from modeltrust.evidence import _build_scrubbed_subprocess_env, _run_bounded_subprocess

    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
    monkeypatch.setenv("HF_TOKEN", "hf_secret_token")
    monkeypatch.setenv("PYTHONPATH", "/tmp/evil")
    scrubbed = _build_scrubbed_subprocess_env()
    assert "OPENAI_API_KEY" not in scrubbed
    assert "HF_TOKEN" not in scrubbed
    assert "PYTHONPATH" not in scrubbed
    assert scrubbed["PROMPTFOO_DISABLE_TELEMETRY"] == "1"
    assert scrubbed["PYTHONNOUSERSITE"] == "1"

    with pytest.raises(ModelTrustError) as exc_info:
        _run_bounded_subprocess(
            [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'A' * 65536)"],
            env=scrubbed,
            timeout_seconds=10,
            max_output_bytes=1024,
        )
    assert exc_info.value.reason_code == ReasonCode.ERR_BUDGET_EXCEEDED


def test_cli_keygen_refuses_overwrite_and_manifest_role_spoof_rejected(
    tmp_path: Path,
    valid_bundle: BundleFixture,
) -> None:
    key_dir = tmp_path / "keys"
    rc1 = run_cli(
        [
            "keygen",
            "--role",
            "issuer",
            "--owner",
            "o1",
            "--prefix",
            "k1",
            "--out-dir",
            str(key_dir),
        ]
    )
    assert rc1 == ExitCode.OK
    rc2 = run_cli(
        [
            "keygen",
            "--role",
            "issuer",
            "--owner",
            "o1",
            "--prefix",
            "k1",
            "--out-dir",
            str(key_dir),
        ]
    )
    assert rc2 == ExitCode.INTEGRITY_ERROR

    from modeltrust.crypto import canonical_sha256
    from modeltrust.manifest import ManifestEntry, load_manifest

    spoof_entry = ManifestEntry(
        path=valid_bundle.manifest.entries[0].path,
        size=valid_bundle.manifest.entries[0].size,
        sha256=valid_bundle.manifest.entries[0].sha256,
        role="metadata",  # mismatched for .safetensors
    )
    bad_payload = {
        "manifest_version": "1",
        "artifact_format": "safetensors",
        "file_count": 1,
        "total_bytes": spoof_entry.size,
        "entries": [spoof_entry.model_dump(mode="json")],
    }
    bad_payload["manifest_sha256"] = canonical_sha256(bad_payload)
    bad_man_path = tmp_path / "spoof_manifest.json"
    bad_man_path.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(ModelTrustError) as exc_man:
        load_manifest(bad_man_path)
    assert exc_man.value.reason_code == ReasonCode.ERR_MANIFEST_INVALID


def test_evaluate_and_admit_rejects_tampered_snapshots(
    valid_bundle: BundleFixture,
) -> None:
    from modeltrust.admission import evaluate_and_admit
    from modeltrust.evidence import BuiltinSafeTensorsScanner
    from modeltrust.manifest import verify_and_snapshot_manifest

    real_snaps = verify_and_snapshot_manifest(
        valid_bundle.model_dir,
        valid_bundle.manifest,
        limits=valid_bundle.policy.artifact_limits,
        snapshot_bytes=True,
    )
    tampered_snaps = dict(real_snaps)
    tampered_snaps["config.json"] = b'{"architectures": ["Tampered"]}'

    with pytest.raises(ModelTrustError) as exc_tamper:
        evaluate_and_admit(
            artifact_dir=valid_bundle.model_dir,
            manifest=valid_bundle.manifest,
            policy=valid_bundle.policy,
            trust_state=valid_bundle.trust_state,
            scanners=(BuiltinSafeTensorsScanner(),),
            issuer_id=valid_bundle.issuer_id,
            issuer_key_id=valid_bundle.issuer_key_id,
            issuer_private_pem=valid_bundle.issuer_priv,
            now=valid_bundle.now,
            snapshots=tampered_snaps,
        )
    assert exc_tamper.value.reason_code == ReasonCode.ERR_HASH_MISMATCH

    missing_snaps = {k: v for k, v in real_snaps.items() if k != "config.json"}
    with pytest.raises(ModelTrustError) as exc_missing:
        evaluate_and_admit(
            artifact_dir=valid_bundle.model_dir,
            manifest=valid_bundle.manifest,
            policy=valid_bundle.policy,
            trust_state=valid_bundle.trust_state,
            scanners=(BuiltinSafeTensorsScanner(),),
            issuer_id=valid_bundle.issuer_id,
            issuer_key_id=valid_bundle.issuer_key_id,
            issuer_private_pem=valid_bundle.issuer_priv,
            now=valid_bundle.now,
            snapshots=missing_snaps,
        )
    assert exc_missing.value.reason_code == ReasonCode.ERR_MISSING_FILE


def test_generate_demo_creates_valid_bundle_without_private_keys_and_enforces_ttl(
    tmp_path: Path,
) -> None:
    from datetime import UTC, datetime

    from examples.generate_demo import generate_demo

    from modeltrust.admission import revalidate_receipt
    from modeltrust.loader import load_verified_safetensors_numpy
    from modeltrust.manifest import load_manifest
    from modeltrust.policy import load_policy
    from modeltrust.receipt import load_receipt
    from modeltrust.trust import load_trust_state

    demo_dir = tmp_path / "fresh_demo"
    fixed_ts = datetime(2028, 6, 15, 12, 0, 0, tzinfo=UTC)
    generate_demo(demo_dir, now=fixed_ts)

    for p in demo_dir.rglob("*"):
        if p.is_file():
            content = p.read_text(encoding="utf-8", errors="ignore")
            assert "PRIVATE KEY" not in content, f"Private key leaked in {p}"

    cp = demo_dir / "control_plane"
    manifest = load_manifest(cp / "manifest.json")
    receipt = load_receipt(cp / "receipt.json")
    policy = load_policy(cp / "policy.yaml")
    trust_state = load_trust_state(cp / "trust_state.yaml")

    decision = revalidate_receipt(
        receipt=receipt,
        manifest=manifest,
        policy=policy,
        trust_state=trust_state,
        now=fixed_ts,
    )
    assert decision.allowed is True

    loaded = load_verified_safetensors_numpy(
        artifact_dir=demo_dir / "model_package",
        manifest=manifest,
        receipt=receipt,
        policy=policy,
        trust_state=trust_state,
        now=fixed_ts,
    )
    assert set(loaded.merged_tensors()) == {"embed.weight", "head.weight"}

    # Strict 30-day TTL must still reject expired receipts
    with pytest.raises(ModelTrustError) as exc_exp:
        revalidate_receipt(
            receipt=receipt,
            manifest=manifest,
            policy=policy,
            trust_state=trust_state,
            now=fixed_ts + timedelta(days=30, seconds=1),
        )
    assert exc_exp.value.reason_code == ReasonCode.ERR_RECEIPT_EXPIRED


def test_fs_safe_open_regular_file_nofollow_rejects_symlink_or_junction(
    tmp_path: Path,
) -> None:
    from modeltrust.fs_safe import open_regular_file_nofollow

    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    real_file = real_dir / "secret.txt"
    real_file.write_text("ok", encoding="utf-8")

    alias_dir = tmp_path / "alias_dir"
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(real_dir), str(alias_dir))
    else:
        os.symlink(real_dir, alias_dir)

    with pytest.raises(ModelTrustError) as exc_anc:
        open_regular_file_nofollow(
            alias_dir / "secret.txt",
            os.O_RDONLY | getattr(os, "O_BINARY", 0),
            error_code=ReasonCode.ERR_IO_OR_RACE,
            label="test",
        )
    assert exc_anc.value.reason_code == ReasonCode.ERR_SYMLINK_REJECTED
