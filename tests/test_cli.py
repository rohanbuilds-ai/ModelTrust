"""End-to-end CLI tests covering manifest, scan, admit, verify-receipt, load, and failures."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from modeltrust.cli import run_cli
from modeltrust.errors import ExitCode, ReasonCode
from tests.conftest import BundleFixture


def test_cli_end_to_end_workflow_and_tamper_detection(
    valid_bundle: BundleFixture,
    tmp_path: Path,
    capsys: object,
) -> None:
    work = tmp_path / "cli_work"
    work.mkdir()

    # Generate fresh issuer key via CLI
    rc = run_cli(
        [
            "keygen",
            "--role",
            "issuer",
            "--owner",
            "cli-issuer",
            "--prefix",
            "iss",
            "--out-dir",
            str(work),
        ]
    )
    assert rc == ExitCode.OK
    kg_out = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]

    # Build trust state & policy referencing the CLI-generated issuer key
    pub_pem = Path(kg_out["public_key_path"]).read_text(encoding="utf-8")
    from modeltrust.trust import KeyRecord, TrustState

    trust_state = TrustState(
        state_version=1,
        revocation_epoch=0,
        trusted_issuers=(
            KeyRecord(
                key_id=kg_out["key_id"],
                role="issuer",
                owner_id="cli-issuer",
                public_key_pem=pub_pem,
                active=True,
                not_before=valid_bundle.trust_state.trusted_issuers[0].not_before,
                not_after=valid_bundle.trust_state.trusted_issuers[0].not_after,
            ),
        ),
        trusted_publishers=valid_bundle.trust_state.trusted_publishers,
    )
    policy_path = work / "policy.yaml"
    trust_path = work / "trust_state.yaml"
    manifest_path = work / "manifest.json"
    receipt_path = work / "receipt.json"
    policy_path.write_text(
        yaml.safe_dump(valid_bundle.policy.model_dump(mode="json")), encoding="utf-8"
    )
    trust_path.write_text(
        yaml.safe_dump(trust_state.model_dump(mode="json")), encoding="utf-8"
    )

    assert run_cli(["manifest", str(valid_bundle.model_dir), "--out", str(manifest_path)]) == 0
    _ = capsys.readouterr()  # type: ignore[attr-defined]

    rc_admit = run_cli(
        [
            "admit",
            str(valid_bundle.model_dir),
            "--manifest",
            str(manifest_path),
            "--policy",
            str(policy_path),
            "--trust-state",
            str(trust_path),
            "--issuer-id",
            "cli-issuer",
            "--issuer-key",
            kg_out["private_key_path"],
            "--issuer-pub",
            kg_out["public_key_path"],
            "--scan-builtin",
            "--publisher-sig",
            str(valid_bundle.publisher_sig_path),
            "--out",
            str(receipt_path),
        ]
    )
    assert rc_admit == ExitCode.OK
    _ = capsys.readouterr()  # type: ignore[attr-defined]

    rc_ver = run_cli(
        [
            "verify-receipt",
            "--receipt",
            str(receipt_path),
            "--manifest",
            str(manifest_path),
            "--policy",
            str(policy_path),
            "--trust-state",
            str(trust_path),
        ]
    )
    assert rc_ver == ExitCode.OK
    _ = capsys.readouterr()  # type: ignore[attr-defined]

    rc_load = run_cli(
        [
            "load",
            str(valid_bundle.model_dir),
            "--manifest",
            str(manifest_path),
            "--receipt",
            str(receipt_path),
            "--policy",
            str(policy_path),
            "--trust-state",
            str(trust_path),
        ]
    )
    assert rc_load == ExitCode.OK
    load_out = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert load_out["tensor_count"] == 2

    # Tamper weight file -> load must fail with INTEGRITY_ERROR & ERR_HASH_MISMATCH
    (valid_bundle.model_dir / "model-00001-of-00002.safetensors").write_bytes(b"tampered")
    rc_bad = run_cli(
        [
            "load",
            str(valid_bundle.model_dir),
            "--manifest",
            str(manifest_path),
            "--receipt",
            str(receipt_path),
            "--policy",
            str(policy_path),
            "--trust-state",
            str(trust_path),
        ]
    )
    assert rc_bad == ExitCode.INTEGRITY_ERROR
    bad_out = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert bad_out["reason_code"] == ReasonCode.ERR_HASH_MISMATCH.value
