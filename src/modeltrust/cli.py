"""ModelTrust CLI with deterministic JSON output, stable reason codes, and exit codes."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from modeltrust.admission import evaluate_and_admit, revalidate_receipt
from modeltrust.crypto import generate_ecdsa_p256_keypair, generate_ed25519_keypair, public_key_id
from modeltrust.errors import ExitCode, ModelTrustError, ReasonCode
from modeltrust.evidence import (
    BuiltinSafeTensorsScanner,
    Ed25519PublisherVerifier,
    EvidenceRecord,
    ModelAuditAdapter,
    OpenSSFModelSigningAdapter,
    ScannerAdapter,
    load_authenticated_evidence,
)
from modeltrust.fs_safe import (
    MAX_KEY_BYTES,
    check_ancestors_no_symlink_or_reparse,
    read_bounded_regular_text,
    read_private_key_secure,
    write_private_key_secure,
    write_regular_text_safe,
)
from modeltrust.loader import load_verified_safetensors_numpy
from modeltrust.manifest import build_manifest, load_manifest, verify_and_snapshot_manifest
from modeltrust.policy import ArtifactLimits, load_policy
from modeltrust.receipt import load_receipt
from modeltrust.trust import load_trust_state


def _emit_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    write_regular_text_safe(path, json.dumps(data, indent=2, sort_keys=True) + "\n")


def _load_public_key_pem(path: Path) -> str:
    return read_bounded_regular_text(
        path,
        max_bytes=MAX_KEY_BYTES,
        error_code=ReasonCode.ERR_TRUST_STATE_INVALID,
        label="public key",
    )


def _cmd_keygen(args: argparse.Namespace) -> dict[str, Any]:
    if args.algorithm == "ecdsa" and args.role != "publisher":
        raise ModelTrustError(
            ReasonCode.ERR_TRUST_STATE_INVALID,
            "ECDSA keys are only permitted for 'publisher' role (OMS); issuers require Ed25519",
        )
    out_dir = Path(args.out_dir)
    check_ancestors_no_symlink_or_reparse(out_dir, check_leaf=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.algorithm == "ecdsa":
        key_id, priv_pem, pub_pem = generate_ecdsa_p256_keypair()
    else:
        key_id, priv_pem, pub_pem = generate_ed25519_keypair()

    priv_path = out_dir / f"{args.prefix}.priv.pem"
    pub_path = out_dir / f"{args.prefix}.pub.pem"
    write_private_key_secure(priv_path, priv_pem, exclusive=True)
    write_regular_text_safe(pub_path, pub_pem)
    return {
        "ok": True,
        "reason_code": ReasonCode.OK.value,
        "role": args.role,
        "algorithm": args.algorithm,
        "owner_id": args.owner,
        "key_id": key_id,
        "private_key_path": str(priv_path),
        "public_key_path": str(pub_path),
    }


def _cmd_manifest(args: argparse.Namespace) -> dict[str, Any]:
    limits = ArtifactLimits(
        max_files=args.max_files,
        max_file_bytes=args.max_file_bytes,
        max_total_bytes=args.max_total_bytes,
    )
    manifest = build_manifest(Path(args.artifact_dir), limits=limits)
    data = manifest.model_dump(mode="json")
    if args.out:
        _write_json(Path(args.out), data)
    return {
        "ok": True,
        "reason_code": ReasonCode.OK.value,
        "manifest_sha256": manifest.manifest_sha256,
        "file_count": manifest.file_count,
        "total_bytes": manifest.total_bytes,
        "manifest": data,
    }


def _cmd_scan(args: argparse.Namespace) -> dict[str, Any]:
    manifest = load_manifest(Path(args.manifest))
    limits = ArtifactLimits(
        max_files=args.max_files,
        max_file_bytes=args.max_file_bytes,
        max_total_bytes=args.max_total_bytes,
    )
    scanner: ScannerAdapter = (
        ModelAuditAdapter() if args.scanner == "modelaudit" else BuiltinSafeTensorsScanner()
    )
    record = scanner.scan(
        Path(args.artifact_dir),
        manifest,
        limits=limits,
        freshness_ttl_seconds=args.ttl,
    )
    data = record.model_dump(mode="json")
    if args.out:
        _write_json(Path(args.out), data)
    if record.verdict != "PASS":
        raise ModelTrustError(
            ReasonCode.ERR_SCAN_FAILED,
            f"Scanner {record.scanner_id} failed: {record.findings}",
            details={"evidence": data},
        )
    return {
        "ok": True,
        "reason_code": ReasonCode.OK.value,
        "evidence_sha256": record.evidence_sha256,
        "evidence": data,
    }


def _cmd_admit(args: argparse.Namespace) -> dict[str, Any]:
    artifact_dir = Path(args.artifact_dir)
    manifest = load_manifest(Path(args.manifest))
    policy = load_policy(Path(args.policy))
    trust_state = load_trust_state(Path(args.trust_state))

    # Capture one verified immutable snapshot shared across all scanners and verifiers.
    snapshots = verify_and_snapshot_manifest(
        artifact_dir,
        manifest,
        limits=policy.artifact_limits,
        snapshot_bytes=True,
    )

    scanners: list[ScannerAdapter] = []
    if args.scan_builtin or "builtin" in args.scanner:
        scanners.append(BuiltinSafeTensorsScanner())
    if "modelaudit" in args.scanner:
        scanners.append(ModelAuditAdapter())

    ev_list: list[EvidenceRecord] = [
        load_authenticated_evidence(Path(p), trust_state) for p in args.signed_evidence
    ]

    provenance = None
    if args.publisher_sig and args.oms_sig:
        raise ModelTrustError(
            ReasonCode.ERR_PUBLISHER_UNTRUSTED,
            "Specify either --publisher-sig or --oms-sig, not both",
        )
    if args.publisher_sig:
        provenance = Ed25519PublisherVerifier().verify(
            Path(args.publisher_sig),
            manifest,
            trust_state,
            snapshots=snapshots,
        )
    elif args.oms_sig:
        provenance = OpenSSFModelSigningAdapter().verify(
            Path(args.oms_sig),
            manifest,
            trust_state,
            limits=policy.artifact_limits,
            snapshots=snapshots,
            publisher_id=args.publisher_id,
            key_id=args.publisher_key_id,
            sigstore_trust_config=(
                Path(args.sigstore_trust_config) if args.sigstore_trust_config else None
            ),
        )

    priv_pem = read_private_key_secure(Path(args.issuer_key))
    pub_pem = _load_public_key_pem(Path(args.issuer_pub))
    issuer_key_id = public_key_id(pub_pem)

    decision = evaluate_and_admit(
        artifact_dir=artifact_dir,
        manifest=manifest,
        policy=policy,
        trust_state=trust_state,
        evidence=tuple(ev_list),
        scanners=tuple(scanners),
        issuer_id=args.issuer_id,
        issuer_key_id=issuer_key_id,
        issuer_private_pem=priv_pem,
        provenance=provenance,
        min_state_version=args.min_state_version,
        min_revocation_epoch=args.min_revocation_epoch,
        snapshots=snapshots,
    )
    assert decision.receipt is not None
    receipt_data = decision.receipt.model_dump(mode="json")
    if args.out:
        _write_json(Path(args.out), receipt_data)
    return {
        "ok": True,
        "reason_code": decision.reason_code.value,
        "message": decision.message,
        "manifest_sha256": decision.manifest_sha256,
        "policy_sha256": decision.policy_sha256,
        "trust_state_sha256": decision.trust_state_sha256,
        "receipt_id": decision.receipt.payload.receipt_id,
        "receipt": receipt_data,
    }


def _load_gate_inputs(
    args: argparse.Namespace,
) -> tuple[Any, Any, Any, Any, tuple[EvidenceRecord, ...] | None]:
    receipt = load_receipt(Path(args.receipt))
    manifest = load_manifest(Path(args.manifest))
    policy = load_policy(Path(args.policy))
    trust_state = load_trust_state(Path(args.trust_state))
    ev_tuple = (
        tuple(load_authenticated_evidence(Path(p), trust_state) for p in args.signed_evidence)
        if args.signed_evidence
        else None
    )
    return receipt, manifest, policy, trust_state, ev_tuple


def _cmd_verify_receipt(args: argparse.Namespace) -> dict[str, Any]:
    receipt, manifest, policy, trust_state, ev_tuple = _load_gate_inputs(args)

    decision = revalidate_receipt(
        receipt=receipt,
        manifest=manifest,
        policy=policy,
        trust_state=trust_state,
        evidence=ev_tuple,
        min_state_version=args.min_state_version,
        min_revocation_epoch=args.min_revocation_epoch,
    )
    return {
        "ok": True,
        "reason_code": decision.reason_code.value,
        "message": decision.message,
        "receipt_id": receipt.payload.receipt_id,
        "manifest_sha256": decision.manifest_sha256,
        "policy_sha256": decision.policy_sha256,
        "trust_state_sha256": decision.trust_state_sha256,
    }


def _cmd_load(args: argparse.Namespace) -> dict[str, Any]:
    receipt, manifest, policy, trust_state, ev_tuple = _load_gate_inputs(args)

    result = load_verified_safetensors_numpy(
        artifact_dir=Path(args.artifact_dir),
        manifest=manifest,
        receipt=receipt,
        policy=policy,
        trust_state=trust_state,
        evidence=ev_tuple,
        min_state_version=args.min_state_version,
        min_revocation_epoch=args.min_revocation_epoch,
    )
    merged = result.merged_tensors()
    tensor_summary = {
        name: {"shape": list(arr.shape), "dtype": str(arr.dtype)}
        for name, arr in sorted(merged.items())
    }
    return {
        "ok": True,
        "reason_code": ReasonCode.OK.value,
        "receipt_id": result.receipt_id,
        "manifest_sha256": result.manifest_sha256,
        "shard_count": len(result.shards),
        "tensor_count": len(merged),
        "tensors": tensor_summary,
        "snapshot_digests": result.snapshot_digests,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="modeltrust",
        description="Policy-bound signed admission receipts and verified SafeTensors NumPy loader.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_kg = sub.add_parser("keygen", help="Generate an Ed25519 or ECDSA keypair.")
    p_kg.add_argument("--role", choices=["issuer", "publisher", "scanner"], required=True)
    p_kg.add_argument("--algorithm", choices=["ed25519", "ecdsa"], default="ed25519")
    p_kg.add_argument("--owner", required=True)
    p_kg.add_argument("--prefix", default="key")
    p_kg.add_argument("--out-dir", required=True)

    p_man = sub.add_parser("manifest", help="Build a deterministic multi-file artifact manifest.")
    p_man.add_argument("artifact_dir")
    p_man.add_argument("--out")
    p_man.add_argument("--max-files", type=int, default=128)
    p_man.add_argument("--max-file-bytes", type=int, default=64 * 1024 * 1024)
    p_man.add_argument("--max-total-bytes", type=int, default=256 * 1024 * 1024)

    p_scan = sub.add_parser("scan", help="Run a real static scanner over an artifact manifest.")
    p_scan.add_argument("artifact_dir")
    p_scan.add_argument("--manifest", required=True)
    p_scan.add_argument("--scanner", choices=["builtin", "modelaudit"], default="builtin")
    p_scan.add_argument("--out")
    p_scan.add_argument("--ttl", type=int, default=3600)
    p_scan.add_argument("--max-files", type=int, default=128)
    p_scan.add_argument("--max-file-bytes", type=int, default=64 * 1024 * 1024)
    p_scan.add_argument("--max-total-bytes", type=int, default=256 * 1024 * 1024)

    p_admit = sub.add_parser("admit", help="Evaluate policy/evidence and sign admission receipt.")
    p_admit.add_argument("artifact_dir")
    p_admit.add_argument("--manifest", required=True)
    p_admit.add_argument("--policy", required=True)
    p_admit.add_argument("--trust-state", required=True)
    p_admit.add_argument("--issuer-id", required=True)
    p_admit.add_argument("--issuer-key", required=True)
    p_admit.add_argument("--issuer-pub", required=True)
    p_admit.add_argument(
        "--scanner", action="append", choices=["builtin", "modelaudit"], default=[]
    )
    p_admit.add_argument("--scan-builtin", action="store_true")
    p_admit.add_argument("--signed-evidence", action="append", default=[])
    p_admit.add_argument("--publisher-sig")
    p_admit.add_argument("--oms-sig")
    p_admit.add_argument("--publisher-id")
    p_admit.add_argument("--publisher-key-id")
    p_admit.add_argument("--sigstore-trust-config")
    p_admit.add_argument("--min-state-version", type=int, default=1)
    p_admit.add_argument("--min-revocation-epoch", type=int, default=0)
    p_admit.add_argument("--out")

    p_ver = sub.add_parser("verify-receipt", help="Revalidate an admission receipt.")
    p_ver.add_argument("--receipt", required=True)
    p_ver.add_argument("--manifest", required=True)
    p_ver.add_argument("--policy", required=True)
    p_ver.add_argument("--trust-state", required=True)
    p_ver.add_argument("--signed-evidence", action="append", default=[])
    p_ver.add_argument("--min-state-version", type=int, default=1)
    p_ver.add_argument("--min-revocation-epoch", type=int, default=0)

    p_load = sub.add_parser("load", help="Revalidate and load verified SafeTensors via NumPy.")
    p_load.add_argument("artifact_dir")
    p_load.add_argument("--manifest", required=True)
    p_load.add_argument("--receipt", required=True)
    p_load.add_argument("--policy", required=True)
    p_load.add_argument("--trust-state", required=True)
    p_load.add_argument("--signed-evidence", action="append", default=[])
    p_load.add_argument("--min-state-version", type=int, default=1)
    p_load.add_argument("--min-revocation-epoch", type=int, default=0)

    return parser


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Execute CLI command, emitting JSON and returning a documented ExitCode."""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else ExitCode.INPUT_OR_PATH_ERROR
        return int(ExitCode.OK if code == 0 else ExitCode.INPUT_OR_PATH_ERROR)

    handlers = {
        "keygen": _cmd_keygen,
        "manifest": _cmd_manifest,
        "scan": _cmd_scan,
        "admit": _cmd_admit,
        "verify-receipt": _cmd_verify_receipt,
        "load": _cmd_load,
    }
    try:
        output = handlers[args.command](args)
        _emit_json(output)
        return int(ExitCode.OK)
    except ModelTrustError as exc:
        _emit_json(exc.to_dict())
        return int(exc.exit_code)
    except Exception as exc:  # pragma: no cover - defensive fail-closed catch
        _emit_json(
            {
                "ok": False,
                "reason_code": "INTERNAL_ERROR",
                "message": f"Unexpected internal failure: {exc}",
            }
        )
        return int(ExitCode.INTERNAL_ERROR)


def main() -> None:
    sys.exit(run_cli())
