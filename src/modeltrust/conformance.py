"""Admission conformance suite executing all 20 deterministic positive & attack scenarios."""

from __future__ import annotations

import base64
import json
import os
import platform
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save as safetensors_save_bytes

from modeltrust import loader as loader_mod
from modeltrust.admission import evaluate_and_admit, revalidate_receipt
from modeltrust.crypto import (
    generate_ecdsa_p256_keypair,
    generate_ed25519_keypair,
)
from modeltrust.errors import ModelTrustError, ReasonCode
from modeltrust.evidence import (
    BuiltinSafeTensorsScanner,
    ModelAuditAdapter,
    OpenSSFModelSigningAdapter,
    load_authenticated_evidence,
    make_evidence_record,
    sign_with_openssf_ecdsa,
)
from modeltrust.loader import load_verified_safetensors_numpy
from modeltrust.manifest import build_manifest
from modeltrust.policy import AdmissionPolicy, ArtifactLimits, LoaderRestrictions
from modeltrust.receipt import AdmissionReceipt
from modeltrust.trust import KeyRecord, RevocationRecord, TrustState


@dataclass(frozen=True)
class ConformanceResult:
    scenario_id: str
    description: str
    expected_allowed: bool
    actual_allowed: bool
    expected_reason_code: str
    actual_reason_code: str
    unauthorized_tensor_load_occurred: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "description": self.description,
            "expected_allowed": self.expected_allowed,
            "actual_allowed": self.actual_allowed,
            "expected_reason_code": self.expected_reason_code,
            "actual_reason_code": self.actual_reason_code,
            "unauthorized_tensor_load_occurred": self.unauthorized_tensor_load_occurred,
            "passed": self.passed,
        }


def _make_base_env(
    root: Path,
    now: datetime,
) -> tuple[
    Path,
    Any,
    AdmissionPolicy,
    TrustState,
    AdmissionReceipt,
    str,
    str,
    str,
    str,
    str,
    Path,
]:
    pkg = root / "model_pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    s1 = safetensors_save_bytes({"w1": np.array([[1.0, 2.0]], dtype=np.float32)})
    s2 = safetensors_save_bytes({"w2": np.array([[3.0, 4.0]], dtype=np.float32)})
    (pkg / "model-00001-of-00002.safetensors").write_bytes(s1)
    (pkg / "model-00002-of-00002.safetensors").write_bytes(s2)
    (pkg / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": len(s1) + len(s2)},
                "weight_map": {
                    "w1": "model-00001-of-00002.safetensors",
                    "w2": "model-00002-of-00002.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    (pkg / "config.json").write_text(json.dumps({"hidden_size": 2}), encoding="utf-8")

    iss_kid, iss_priv, iss_pub = generate_ed25519_keypair()
    ec_kid, ec_priv, ec_pub = generate_ecdsa_p256_keypair()

    trust_state = TrustState(
        state_version=1,
        revocation_epoch=0,
        minimum_state_version=1,
        minimum_revocation_epoch=0,
        trusted_issuers=(
            KeyRecord(
                key_id=iss_kid,
                role="issuer",
                owner_id="conformance-issuer",
                public_key_pem=iss_pub,
                active=True,
                not_before=now - timedelta(hours=1),
                not_after=now + timedelta(days=30),
            ),
        ),
        trusted_publishers=(
            KeyRecord(
                key_id=ec_kid,
                role="publisher",
                algorithm="ecdsa",
                owner_id="conformance-oms-publisher",
                public_key_pem=ec_pub,
                active=True,
                not_before=now - timedelta(hours=1),
                not_after=now + timedelta(days=30),
            ),
        ),
    )

    policy = AdmissionPolicy(
        policy_id="conformance-strict",
        policy_revision=1,
        trusted_publishers=("conformance-oms-publisher",),
        require_publisher_signature=True,
        required_scanners=("modeltrust-safetensors-static", "promptfoo-modelaudit"),
        min_scanner_versions={"modeltrust-safetensors-static": "0.1.0"},
        max_evidence_age_seconds=3600,
        receipt_ttl_seconds=3600,
        artifact_limits=ArtifactLimits(
            max_files=16, max_file_bytes=1024 * 1024, max_total_bytes=4 * 1024 * 1024
        ),
        loader_restrictions=LoaderRestrictions(max_snapshot_bytes=4 * 1024 * 1024, max_tensors=64),
    )

    manifest = build_manifest(pkg, limits=policy.artifact_limits)
    oms_sig = root / "model.oms.sig"
    sign_with_openssf_ecdsa(
        artifact_dir=pkg,
        manifest=manifest,
        limits=policy.artifact_limits,
        ecdsa_private_pem=ec_priv,
        signature_out=oms_sig,
    )
    prov = OpenSSFModelSigningAdapter().verify(
        oms_sig,
        manifest,
        trust_state,
        limits=policy.artifact_limits,
        now=now,
        artifact_dir=pkg,
        publisher_id="conformance-oms-publisher",
        key_id=ec_kid,
    )
    decision = evaluate_and_admit(
        artifact_dir=pkg,
        manifest=manifest,
        policy=policy,
        trust_state=trust_state,
        scanners=(BuiltinSafeTensorsScanner(), ModelAuditAdapter()),
        issuer_id="conformance-issuer",
        issuer_key_id=iss_kid,
        issuer_private_pem=iss_priv,
        provenance=prov,
        now=now,
    )
    assert decision.receipt is not None
    return (
        pkg,
        manifest,
        policy,
        trust_state,
        decision.receipt,
        iss_kid,
        iss_priv,
        ec_kid,
        ec_priv,
        ec_pub,
        oms_sig,
    )


def _run_expecting_load(
    scenario_id: str,
    description: str,
    fn: Any,
    *,
    expected_allowed: bool,
    expected_code: ReasonCode,
) -> ConformanceResult:
    loaded_tensors = False
    actual_allowed = False
    actual_code = ReasonCode.OK
    try:
        res = fn()
        if res is not None and hasattr(res, "shards"):
            loaded_tensors = bool(res.merged_tensors())
        actual_allowed = True
    except ModelTrustError as exc:
        actual_code = exc.reason_code
    unauthorized_load = loaded_tensors and not expected_allowed
    passed = (
        actual_allowed == expected_allowed
        and actual_code == expected_code
        and not unauthorized_load
    )
    return ConformanceResult(
        scenario_id=scenario_id,
        description=description,
        expected_allowed=expected_allowed,
        actual_allowed=actual_allowed,
        expected_reason_code=expected_code.value,
        actual_reason_code=actual_code.value,
        unauthorized_tensor_load_occurred=unauthorized_load,
        passed=passed,
    )


def run_conformance_suite(work_root: Path) -> dict[str, Any]:
    """Execute all 20 admission conformance scenarios and return structured report."""
    now = datetime(2026, 12, 3, 12, 0, 0, tzinfo=UTC)
    results: list[ConformanceResult] = []

    template_root = work_root / "_template"
    template_root.mkdir(parents=True, exist_ok=True)
    base_pkg, man, pol, ts, rec, iss_kid, iss_priv, ec_kid, _, _, oms_sig = _make_base_env(
        template_root, now
    )

    def clone_pkg(name: str) -> Path:
        dst = work_root / name / "model_pkg"
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(base_pkg, dst)
        return dst

    # 1. Valid artifact and receipt (positive control)
    pkg = clone_pkg("01_valid")
    results.append(
        _run_expecting_load(
            "C01_valid_artifact_and_receipt",
            "Valid multi-shard SafeTensors + ModelAudit + OMS ECDSA + verified load",
            lambda: load_verified_safetensors_numpy(
                artifact_dir=pkg, manifest=man, receipt=rec, policy=pol, trust_state=ts, now=now
            ),
            expected_allowed=True,
            expected_code=ReasonCode.OK,
        )
    )

    # 2. Modified weights
    pkg2 = clone_pkg("02_mod_weights")
    (pkg2 / "model-00001-of-00002.safetensors").write_bytes(
        safetensors_save_bytes({"w1": np.array([[9.0, 9.0]], dtype=np.float32)})
    )
    results.append(
        _run_expecting_load(
            "C02_modified_weights",
            "Modified SafeTensors shard weights rejected at load",
            lambda: load_verified_safetensors_numpy(
                artifact_dir=pkg2, manifest=man, receipt=rec, policy=pol, trust_state=ts, now=now
            ),
            expected_allowed=False,
            expected_code=ReasonCode.ERR_HASH_MISMATCH,
        )
    )

    # 3. Modified config
    pkg3 = clone_pkg("03_mod_config")
    (pkg3 / "config.json").write_text(json.dumps({"hidden_size": 999}), encoding="utf-8")
    results.append(
        _run_expecting_load(
            "C03_modified_config",
            "Modified config.json rejected at load",
            lambda: load_verified_safetensors_numpy(
                artifact_dir=pkg3, manifest=man, receipt=rec, policy=pol, trust_state=ts, now=now
            ),
            expected_allowed=False,
            expected_code=ReasonCode.ERR_HASH_MISMATCH,
        )
    )

    # 4. Missing shard
    pkg4 = clone_pkg("04_missing_shard")
    (pkg4 / "model-00002-of-00002.safetensors").unlink()
    results.append(
        _run_expecting_load(
            "C04_missing_shard",
            "Missing shard rejected before loading",
            lambda: load_verified_safetensors_numpy(
                artifact_dir=pkg4, manifest=man, receipt=rec, policy=pol, trust_state=ts, now=now
            ),
            expected_allowed=False,
            expected_code=ReasonCode.ERR_MISSING_FILE,
        )
    )

    # 5. Additional unexpected file
    pkg5 = clone_pkg("05_extra_file")
    (pkg5 / "extra.json").write_text("{}", encoding="utf-8")
    results.append(
        _run_expecting_load(
            "C05_additional_shard_or_file",
            "Unexpected additional file rejected before loading",
            lambda: load_verified_safetensors_numpy(
                artifact_dir=pkg5, manifest=man, receipt=rec, policy=pol, trust_state=ts, now=now
            ),
            expected_allowed=False,
            expected_code=ReasonCode.ERR_UNEXPECTED_FILE,
        )
    )

    # 6. Substituted shard (valid SafeTensors with different tensor/data)
    pkg6 = clone_pkg("06_subst_shard")
    (pkg6 / "model-00002-of-00002.safetensors").write_bytes(
        safetensors_save_bytes({"w2": np.array([[7.0, 8.0]], dtype=np.float32)})
    )
    results.append(
        _run_expecting_load(
            "C06_substituted_shard",
            "Substituted shard rejected at load",
            lambda: load_verified_safetensors_numpy(
                artifact_dir=pkg6, manifest=man, receipt=rec, policy=pol, trust_state=ts, now=now
            ),
            expected_allowed=False,
            expected_code=ReasonCode.ERR_HASH_MISMATCH,
        )
    )

    # 7. Invalid publisher signature (OMS)
    bad_sig = work_root / "07_bad_pub_sig.oms.sig"
    bad_obj = json.loads(oms_sig.read_text(encoding="utf-8"))
    bad_obj["dsseEnvelope"]["signatures"][0]["sig"] = base64.b64encode(b"x" * 64).decode("ascii")
    bad_sig.write_text(json.dumps(bad_obj), encoding="utf-8")
    results.append(
        _run_expecting_load(
            "C07_invalid_publisher_signature",
            "Invalid OpenSSF Model Signing publisher signature rejected",
            lambda: OpenSSFModelSigningAdapter().verify(
                bad_sig,
                man,
                ts,
                limits=pol.artifact_limits,
                now=now,
                artifact_dir=base_pkg,
                publisher_id="conformance-oms-publisher",
                key_id=ec_kid,
            ),
            expected_allowed=False,
            expected_code=ReasonCode.ERR_PUBLISHER_UNTRUSTED,
        )
    )

    # 8. Forged unsigned scanner evidence
    forged_ev = make_evidence_record(
        scanner_id="promptfoo-modelaudit",
        scanner_version="0.2.59",
        manifest_sha256=man.manifest_sha256,
        collected_at=now,
        freshness_ttl_seconds=3600,
        verdict="PASS",
        source_kind="real_external",
    )
    forged_path = work_root / "08_forged.json"
    forged_path.write_text(json.dumps(forged_ev.model_dump(mode="json")), encoding="utf-8")
    results.append(
        _run_expecting_load(
            "C08_forged_scanner_evidence",
            "Unsigned caller-supplied scanner JSON rejected",
            lambda: load_authenticated_evidence(forged_path, ts, now=now),
            expected_allowed=False,
            expected_code=ReasonCode.ERR_EVIDENCE_FORGED,
        )
    )

    # 9. Unknown receipt issuer
    u_kid, u_priv, _ = generate_ed25519_keypair()
    results.append(
        _run_expecting_load(
            "C09_unknown_receipt_issuer",
            "Unknown receipt issuer rejected during admission",
            lambda: evaluate_and_admit(
                artifact_dir=base_pkg,
                manifest=man,
                policy=pol,
                trust_state=ts,
                scanners=(BuiltinSafeTensorsScanner(),),
                issuer_id="rogue-issuer",
                issuer_key_id=u_kid,
                issuer_private_pem=u_priv,
                now=now,
            ),
            expected_allowed=False,
            expected_code=ReasonCode.ERR_UNTRUSTED_ISSUER,
        )
    )

    # 10. Receipt tampering
    tampered_rec = AdmissionReceipt(
        payload=rec.payload.model_copy(update={"receipt_id": "tampered-receipt-id"}),
        signature_b64=rec.signature_b64,
    )
    results.append(
        _run_expecting_load(
            "C10_receipt_tampering",
            "Tampered receipt payload fails Ed25519 signature check",
            lambda: load_verified_safetensors_numpy(
                artifact_dir=base_pkg,
                manifest=man,
                receipt=tampered_rec,
                policy=pol,
                trust_state=ts,
                now=now,
            ),
            expected_allowed=False,
            expected_code=ReasonCode.ERR_RECEIPT_INVALID_SIGNATURE,
        )
    )

    # 11. Policy change
    pol_v2 = pol.model_copy(update={"policy_revision": 2})
    results.append(
        _run_expecting_load(
            "C11_policy_change",
            "Policy revision change invalidates prior receipt",
            lambda: load_verified_safetensors_numpy(
                artifact_dir=base_pkg,
                manifest=man,
                receipt=rec,
                policy=pol_v2,
                trust_state=ts,
                now=now,
            ),
            expected_allowed=False,
            expected_code=ReasonCode.ERR_POLICY_MISMATCH,
        )
    )

    # 12. Trust-store change
    ts_v2 = ts.model_copy(update={"state_version": 2, "revocation_epoch": 1})
    results.append(
        _run_expecting_load(
            "C12_trust_store_change",
            "Trust-state modification invalidates prior receipt",
            lambda: load_verified_safetensors_numpy(
                artifact_dir=base_pkg,
                manifest=man,
                receipt=rec,
                policy=pol,
                trust_state=ts_v2,
                now=now,
            ),
            expected_allowed=False,
            expected_code=ReasonCode.ERR_TRUST_STATE_MISMATCH,
        )
    )

    # 13. Publisher revocation
    ts_pub_rev = ts.model_copy(
        update={
            "state_version": 2,
            "revocation_epoch": 1,
            "revocations": (
                RevocationRecord(
                    target_type="key",
                    target_id=ec_kid,
                    reason="publisher key compromised",
                    revoked_at=now,
                ),
            ),
        }
    )
    results.append(
        _run_expecting_load(
            "C13_publisher_revocation",
            "Revoked OMS publisher key rejected",
            lambda: OpenSSFModelSigningAdapter().verify(
                oms_sig,
                man,
                ts_pub_rev,
                limits=pol.artifact_limits,
                now=now,
                artifact_dir=base_pkg,
                publisher_id="conformance-oms-publisher",
                key_id=ec_kid,
            ),
            expected_allowed=False,
            expected_code=ReasonCode.ERR_KEY_REVOKED,
        )
    )

    # 14. Receipt revocation
    ts_rec_rev = ts.model_copy(
        update={
            "state_version": 2,
            "revocation_epoch": 1,
            "revocations": (
                RevocationRecord(
                    target_type="receipt",
                    target_id=rec.payload.receipt_id,
                    reason="incident revocation",
                    revoked_at=now,
                ),
            ),
        }
    )
    results.append(
        _run_expecting_load(
            "C14_receipt_revocation",
            "Explicitly revoked receipt ID rejected at load",
            lambda: load_verified_safetensors_numpy(
                artifact_dir=base_pkg,
                manifest=man,
                receipt=rec,
                policy=pol,
                trust_state=ts_rec_rev,
                now=now,
            ),
            expected_allowed=False,
            expected_code=ReasonCode.ERR_RECEIPT_REVOKED,
        )
    )

    # 15. Expired receipt
    results.append(
        _run_expecting_load(
            "C15_expired_receipt",
            "Expired receipt rejected at load",
            lambda: load_verified_safetensors_numpy(
                artifact_dir=base_pkg,
                manifest=man,
                receipt=rec,
                policy=pol,
                trust_state=ts,
                now=rec.payload.expires_at + timedelta(seconds=1),
            ),
            expected_allowed=False,
            expected_code=ReasonCode.ERR_RECEIPT_EXPIRED,
        )
    )

    # 16. Stale scanner evidence
    stale_ev = make_evidence_record(
        scanner_id="modeltrust-safetensors-static",
        scanner_version="0.1.0",
        manifest_sha256=man.manifest_sha256,
        collected_at=now - timedelta(hours=2),
        freshness_ttl_seconds=3600,
        verdict="PASS",
        source_kind="real_builtin",
    )
    pol_builtin = pol.model_copy(
        update={
            "require_publisher_signature": False,
            "required_scanners": ("modeltrust-safetensors-static",),
        }
    )
    results.append(
        _run_expecting_load(
            "C16_stale_scanner_evidence",
            "Stale scanner evidence rejected before receipt issuance",
            lambda: evaluate_and_admit(
                artifact_dir=base_pkg,
                manifest=man,
                policy=pol_builtin,
                trust_state=ts,
                evidence=(stale_ev,),
                issuer_id="conformance-issuer",
                issuer_key_id=iss_kid,
                issuer_private_pem=iss_priv,
                now=now,
            ),
            expected_allowed=False,
            expected_code=ReasonCode.ERR_EVIDENCE_STALE,
        )
    )

    # 17. Trusted-state rollback
    results.append(
        _run_expecting_load(
            "C17_trusted_state_rollback",
            "Trust state below monotonic floor rejected",
            lambda: load_verified_safetensors_numpy(
                artifact_dir=base_pkg,
                manifest=man,
                receipt=rec,
                policy=pol,
                trust_state=ts,
                min_state_version=2,
                now=now,
            ),
            expected_allowed=False,
            expected_code=ReasonCode.ERR_TRUST_STATE_ROLLBACK,
        )
    )

    # 18. Verification-to-loading file substitution
    pkg18 = clone_pkg("18_toctou")

    def _swap_after_reval(**kwargs: Any) -> Any:
        r = revalidate_receipt(**kwargs)
        (pkg18 / "model-00001-of-00002.safetensors").write_bytes(
            safetensors_save_bytes({"w1": np.array([[0.0, 0.0]], dtype=np.float32)})
        )
        return r

    with patch.object(loader_mod, "revalidate_receipt", side_effect=_swap_after_reval):
        results.append(
            _run_expecting_load(
                "C18_verification_to_loading_substitution",
                "Source substitution between receipt revalidation and snapshot blocked",
                lambda: load_verified_safetensors_numpy(
                    artifact_dir=pkg18,
                    manifest=man,
                    receipt=rec,
                    policy=pol,
                    trust_state=ts,
                    now=now,
                ),
                expected_allowed=False,
                expected_code=ReasonCode.ERR_HASH_MISMATCH,
            )
        )

    # 19. Scanner failure (disallowed auto_map in config.json)
    pkg_fail = work_root / "19_scan_fail" / "pkg"
    pkg_fail.mkdir(parents=True, exist_ok=True)
    (pkg_fail / "w.safetensors").write_bytes(
        safetensors_save_bytes({"w": np.array([1.0], dtype=np.float32)})
    )
    (pkg_fail / "config.json").write_text(
        json.dumps({"auto_map": {"AutoModel": "custom.Evil"}}),
        encoding="utf-8",
    )
    man_fail = build_manifest(pkg_fail, limits=pol.artifact_limits)
    results.append(
        _run_expecting_load(
            "C19_scanner_failure",
            "Built-in scanner detects disallowed auto_map and blocks admission",
            lambda: evaluate_and_admit(
                artifact_dir=pkg_fail,
                manifest=man_fail,
                policy=pol_builtin,
                trust_state=ts,
                scanners=(BuiltinSafeTensorsScanner(),),
                issuer_id="conformance-issuer",
                issuer_key_id=iss_kid,
                issuer_private_pem=iss_priv,
                now=now,
            ),
            expected_allowed=False,
            expected_code=ReasonCode.ERR_SCAN_FAILED,
        )
    )

    # 20. Oversized / malformed artifact
    pkg_big = work_root / "20_oversized" / "pkg"
    pkg_big.mkdir(parents=True, exist_ok=True)
    (pkg_big / "big.safetensors").write_bytes(
        safetensors_save_bytes({"big": np.zeros(1024, dtype=np.float32)})
    )
    results.append(
        _run_expecting_load(
            "C20_oversized_artifact",
            "Artifact exceeding policy max_file_bytes rejected",
            lambda: build_manifest(
                pkg_big,
                limits=ArtifactLimits(max_files=4, max_file_bytes=64, max_total_bytes=128),
            ),
            expected_allowed=False,
            expected_code=ReasonCode.ERR_BUDGET_EXCEEDED,
        )
    )

    passed_count = sum(1 for r in results if r.passed)
    return {
        "suite": "modeltrust-admission-conformance-m2",
        "platform": platform.system(),
        "os_name": os.name,
        "python_version": platform.python_version(),
        "total_scenarios": len(results),
        "passed_scenarios": passed_count,
        "failed_scenarios": len(results) - passed_count,
        "any_unauthorized_tensor_load": any(
            r.unauthorized_tensor_load_occurred for r in results
        ),
        "scenarios": [r.to_dict() for r in results],
    }
