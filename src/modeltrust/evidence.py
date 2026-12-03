"""Typed scanner and provenance integration boundaries (built-in, ModelAudit, and OMS)."""

from __future__ import annotations

import base64
import contextlib
import importlib
import importlib.metadata
import importlib.util
import os
import signal
import subprocess
import sys
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import IO, Any, Literal, Protocol

from pydantic import BaseModel, Field, ValidationError, field_validator

from modeltrust.crypto import (
    PUBLISHER_SIGNATURE_DOMAIN,
    SCANNER_EVIDENCE_SIGNATURE_DOMAIN,
    canonical_json_bytes,
    canonical_sha256,
    normalize_utc,
    sign_ed25519,
    utc_now,
    verify_ed25519,
)
from modeltrust.errors import ModelTrustError, ReasonCode
from modeltrust.fs_safe import (
    MAX_CONFIG_BYTES,
    load_structured_file,
    read_bounded_regular_text,
    write_private_key_secure,
    write_regular_text_safe,
)
from modeltrust.manifest import (
    ArtifactManifest,
    staged_readonly_snapshot,
    validate_safetensors_bytes,
    verify_and_snapshot_manifest,
)
from modeltrust.parsing import strict_parse_json
from modeltrust.policy import ArtifactLimits
from modeltrust.trust import TrustState

EvidenceSourceKind = Literal["real_builtin", "real_external", "mock", "deferred"]
ScanVerdict = Literal["PASS", "WARN", "FAIL", "ERROR"]

PUBLISHER_SIG_FILENAME = "publisher_signature.json"
MAX_SCANNER_OUTPUT_BYTES = 4 * 1024 * 1024
DEFAULT_SCANNER_TIMEOUT_SECONDS = 30


class EvidenceRecord(BaseModel):
    """Canonical security scanner evidence record bound to manifest, tool, config, and time."""

    model_config = {"frozen": True, "extra": "forbid"}

    evidence_version: Literal["1"] = "1"
    scanner_id: str = Field(min_length=1)
    scanner_version: str = Field(min_length=1)
    config_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    collected_at: datetime
    freshness_ttl_seconds: int = Field(gt=0)
    verdict: ScanVerdict
    source_kind: EvidenceSourceKind
    findings: tuple[str, ...] = ()
    evidence_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    @field_validator("collected_at", mode="before")
    @classmethod
    def _normalize_dt(cls, value: datetime | str) -> datetime:
        return normalize_utc(value)

    def compute_digest(self) -> str:
        payload = {
            "evidence_version": self.evidence_version,
            "scanner_id": self.scanner_id,
            "scanner_version": self.scanner_version,
            "config_sha256": self.config_sha256,
            "manifest_sha256": self.manifest_sha256,
            "collected_at": self.collected_at,
            "freshness_ttl_seconds": self.freshness_ttl_seconds,
            "verdict": self.verdict,
            "source_kind": self.source_kind,
            "findings": list(self.findings),
        }
        return canonical_sha256(payload)


def make_evidence_record(
    *,
    scanner_id: str,
    scanner_version: str,
    manifest_sha256: str,
    collected_at: datetime,
    freshness_ttl_seconds: int,
    verdict: ScanVerdict,
    source_kind: EvidenceSourceKind,
    findings: tuple[str, ...] = (),
    config_sha256: str | None = None,
) -> EvidenceRecord:
    """Create a self-hashed EvidenceRecord bound to tool version and configuration."""
    norm_dt = normalize_utc(collected_at)
    cfg_sha = config_sha256 or canonical_sha256({"scanner_id": scanner_id, "default": True})
    digest = canonical_sha256(
        {
            "evidence_version": "1",
            "scanner_id": scanner_id,
            "scanner_version": scanner_version,
            "config_sha256": cfg_sha,
            "manifest_sha256": manifest_sha256,
            "collected_at": norm_dt,
            "freshness_ttl_seconds": freshness_ttl_seconds,
            "verdict": verdict,
            "source_kind": source_kind,
            "findings": list(findings),
        }
    )
    return EvidenceRecord(
        scanner_id=scanner_id,
        scanner_version=scanner_version,
        config_sha256=cfg_sha,
        manifest_sha256=manifest_sha256,
        collected_at=norm_dt,
        freshness_ttl_seconds=freshness_ttl_seconds,
        verdict=verdict,
        source_kind=source_kind,
        findings=findings,
        evidence_sha256=digest,
    )


class SignedEvidenceEnvelope(BaseModel):
    """Ed25519-authenticated scanner evidence envelope verified against TrustState."""

    model_config = {"frozen": True, "extra": "forbid"}

    envelope_version: Literal["1"] = "1"
    evidence: EvidenceRecord
    signer_role: Literal["scanner", "issuer"] = "scanner"
    signer_id: str = Field(min_length=1)
    signer_key_id: str = Field(min_length=16)
    signature_b64: str = Field(min_length=16)


def sign_evidence_record(
    *,
    evidence: EvidenceRecord,
    signer_id: str,
    signer_key_id: str,
    signer_private_pem: str,
    signer_role: Literal["scanner", "issuer"] = "scanner",
) -> SignedEvidenceEnvelope:
    """Sign an EvidenceRecord using an operator-trusted scanner or issuer Ed25519 key."""
    if evidence.compute_digest() != evidence.evidence_sha256:
        raise ModelTrustError(
            ReasonCode.ERR_EVIDENCE_MISMATCH,
            "Cannot sign EvidenceRecord with invalid self-digest",
        )
    payload_bytes = canonical_json_bytes(evidence.model_dump(mode="json"))
    sig = sign_ed25519(
        signer_private_pem,
        payload_bytes,
        domain=SCANNER_EVIDENCE_SIGNATURE_DOMAIN,
    )
    return SignedEvidenceEnvelope(
        evidence=evidence,
        signer_role=signer_role,
        signer_id=signer_id,
        signer_key_id=signer_key_id,
        signature_b64=sig,
    )


def verify_signed_evidence(
    envelope: SignedEvidenceEnvelope,
    trust_state: TrustState,
    *,
    at: datetime,
) -> EvidenceRecord:
    """Verify authenticated scanner evidence against TrustState; reject unsigned or forged JSON."""
    ev = envelope.evidence
    if ev.compute_digest() != ev.evidence_sha256:
        raise ModelTrustError(
            ReasonCode.ERR_EVIDENCE_MISMATCH,
            "Signed evidence self-digest mismatch",
        )
    if envelope.signer_role == "scanner":
        key_rec = trust_state.resolve_scanner_key(
            envelope.signer_key_id, envelope.signer_id, at=at
        )
    else:
        key_rec = trust_state.resolve_issuer(
            envelope.signer_key_id, envelope.signer_id, at=at
        )
    if ev.collected_at < key_rec.not_before or ev.collected_at >= key_rec.not_after:
        raise ModelTrustError(
            ReasonCode.ERR_KEY_EXPIRED,
            "Scanner evidence collected_at lies outside signing key validity window",
            details={"signer_key_id": envelope.signer_key_id},
        )
    payload_bytes = canonical_json_bytes(ev.model_dump(mode="json"))
    if not verify_ed25519(
        key_rec.public_key_pem,
        payload_bytes,
        envelope.signature_b64,
        domain=SCANNER_EVIDENCE_SIGNATURE_DOMAIN,
    ):
        raise ModelTrustError(
            ReasonCode.ERR_EVIDENCE_FORGED,
            "Scanner evidence Ed25519 signature verification failed",
            details={"scanner_id": ev.scanner_id, "signer_key_id": envelope.signer_key_id},
        )
    return ev


def load_authenticated_evidence(
    path: Path,
    trust_state: TrustState,
    *,
    now: datetime | None = None,
) -> EvidenceRecord:
    """Load and cryptographically verify a SignedEvidenceEnvelope; reject unsigned raw JSON."""
    at = normalize_utc(now) if now is not None else utc_now()
    data = load_structured_file(
        path,
        error_code=ReasonCode.ERR_EVIDENCE_FORGED,
        label="signed evidence",
    )
    if "signature_b64" not in data or "evidence" not in data:
        raise ModelTrustError(
            ReasonCode.ERR_EVIDENCE_FORGED,
            f"Unsigned caller-supplied evidence JSON rejected: {path}",
        )
    try:
        envelope = SignedEvidenceEnvelope.model_validate(data)
    except ValidationError as exc:
        raise ModelTrustError(
            ReasonCode.ERR_EVIDENCE_FORGED,
            f"Malformed signed evidence envelope in {path}: {exc}",
        ) from exc
    return verify_signed_evidence(envelope, trust_state, at=at)


class PublisherSignatureBundle(BaseModel):
    """Detached Ed25519 publisher signature over a manifest digest."""

    model_config = {"frozen": True, "extra": "forbid"}

    bundle_version: Literal["1"] = "1"
    publisher_id: str = Field(min_length=1)
    key_id: str = Field(min_length=16)
    manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    signed_at: datetime
    signature_b64: str = Field(min_length=16)

    @field_validator("signed_at", mode="before")
    @classmethod
    def _normalize_dt(cls, value: datetime | str) -> datetime:
        return normalize_utc(value)


def sign_manifest_as_publisher(
    *,
    manifest_sha256: str,
    publisher_id: str,
    key_id: str,
    private_pem: str,
    signed_at: datetime | None = None,
) -> PublisherSignatureBundle:
    """Sign a manifest digest using a publisher Ed25519 key (distinct from receipt issuers)."""
    ts = normalize_utc(signed_at) if signed_at is not None else utc_now()
    payload = canonical_sha256(
        {
            "bundle_version": "1",
            "publisher_id": publisher_id,
            "key_id": key_id,
            "manifest_sha256": manifest_sha256,
            "signed_at": ts,
        }
    ).encode("ascii")
    sig_b64 = sign_ed25519(private_pem, payload, domain=PUBLISHER_SIGNATURE_DOMAIN)
    return PublisherSignatureBundle(
        publisher_id=publisher_id,
        key_id=key_id,
        manifest_sha256=manifest_sha256,
        signed_at=ts,
        signature_b64=sig_b64,
    )


class ProvenanceVerification(BaseModel):
    """Normalized provenance verification result."""

    model_config = {"frozen": True, "extra": "forbid"}

    verifier_id: str
    verifier_version: str
    manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    verified: bool
    publisher_id: str | None = None
    key_id: str | None = None
    source_kind: EvidenceSourceKind
    detail: str
    provenance_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class ScannerAdapter(Protocol):
    """Typed integration boundary for static model scanners."""

    scanner_id: str
    scanner_version: str

    def scan(
        self,
        root: Path,
        manifest: ArtifactManifest,
        *,
        limits: ArtifactLimits,
        max_tensors: int = 4096,
        freshness_ttl_seconds: int = 3600,
        now: datetime | None = None,
        snapshots: dict[str, bytes] | None = None,
    ) -> EvidenceRecord: ...


class ProvenanceVerifierAdapter(Protocol):
    """Typed integration boundary for publisher/model signature verifiers."""

    verifier_id: str
    verifier_version: str

    def verify(
        self,
        signature_path: Path,
        manifest: ArtifactManifest,
        trust_state: TrustState,
        *,
        limits: ArtifactLimits | None = None,
        now: datetime | None = None,
        snapshots: dict[str, bytes] | None = None,
        artifact_dir: Path | None = None,
    ) -> ProvenanceVerification: ...


class BuiltinSafeTensorsScanner:
    """Real built-in static structural inspector for SafeTensors and JSON metadata."""

    scanner_id: str = "modeltrust-safetensors-static"
    scanner_version: str = "0.1.0"

    _SUSPICIOUS_CONFIG_KEYS = frozenset({"auto_map", "custom_pipelines", "trust_remote_code"})

    def scan(
        self,
        root: Path,
        manifest: ArtifactManifest,
        *,
        limits: ArtifactLimits,
        max_tensors: int = 4096,
        freshness_ttl_seconds: int = 3600,
        now: datetime | None = None,
        snapshots: dict[str, bytes] | None = None,
    ) -> EvidenceRecord:
        ts = normalize_utc(now) if now is not None else utc_now()
        active_snapshots = (
            snapshots
            if snapshots is not None
            else verify_and_snapshot_manifest(
                root,
                manifest,
                limits=limits,
                snapshot_bytes=True,
            )
        )
        findings: list[str] = []
        total_tensors = 0

        for entry in manifest.entries:
            data = active_snapshots[entry.path]
            if entry.role == "weights":
                info = validate_safetensors_bytes(
                    data,
                    filename=entry.path,
                    max_tensors=max_tensors,
                )
                total_tensors += info.tensor_count
                if total_tensors > max_tensors:
                    raise ModelTrustError(
                        ReasonCode.ERR_BUDGET_EXCEEDED,
                        f"Total tensor count {total_tensors} exceeds max_tensors {max_tensors}",
                    )
            elif entry.role in ("config", "metadata"):
                try:
                    raw_text = data.decode("utf-8")
                    parsed = strict_parse_json(
                        raw_text,
                        error_code=ReasonCode.ERR_MANIFEST_INVALID,
                        label=entry.path,
                    )
                except ModelTrustError as exc:
                    findings.append(f"INVALID_JSON:{entry.path}:{exc.message}")
                    continue
                except UnicodeDecodeError as exc:
                    findings.append(f"INVALID_UTF8:{entry.path}:{exc}")
                    continue
                for bad_key in sorted(self._SUSPICIOUS_CONFIG_KEYS):
                    if bad_key in parsed:
                        findings.append(f"DISALLOWED_REMOTE_CODE_KEY:{entry.path}:{bad_key}")

        cfg_sha = canonical_sha256(
            {
                "scanner_id": self.scanner_id,
                "max_tensors": max_tensors,
                "max_files": limits.max_files,
                "max_file_bytes": limits.max_file_bytes,
                "max_total_bytes": limits.max_total_bytes,
                "suspicious_keys": sorted(self._SUSPICIOUS_CONFIG_KEYS),
            }
        )
        verdict: ScanVerdict = "FAIL" if findings else "PASS"
        return make_evidence_record(
            scanner_id=self.scanner_id,
            scanner_version=self.scanner_version,
            config_sha256=cfg_sha,
            manifest_sha256=manifest.manifest_sha256,
            collected_at=ts,
            freshness_ttl_seconds=freshness_ttl_seconds,
            verdict=verdict,
            source_kind="real_builtin",
            findings=tuple(findings),
        )


class Ed25519PublisherVerifier:
    """Real Ed25519 detached publisher-signature verifier."""

    verifier_id: str = "modeltrust-ed25519-publisher"
    verifier_version: str = "0.1.0"

    def verify(
        self,
        signature_path: Path,
        manifest: ArtifactManifest,
        trust_state: TrustState,
        *,
        limits: ArtifactLimits | None = None,
        now: datetime | None = None,
        snapshots: dict[str, bytes] | None = None,
        artifact_dir: Path | None = None,
    ) -> ProvenanceVerification:
        del limits, snapshots, artifact_dir
        ts = normalize_utc(now) if now is not None else utc_now()
        data = load_structured_file(
            signature_path,
            error_code=ReasonCode.ERR_PUBLISHER_UNTRUSTED,
            label="publisher signature",
        )
        try:
            bundle = PublisherSignatureBundle.model_validate(data)
        except ValidationError as exc:
            raise ModelTrustError(
                ReasonCode.ERR_PUBLISHER_UNTRUSTED,
                f"Malformed publisher signature bundle: {exc}",
            ) from exc

        if bundle.manifest_sha256 != manifest.manifest_sha256:
            raise ModelTrustError(
                ReasonCode.ERR_HASH_MISMATCH,
                "Publisher signature manifest_sha256 does not match artifact manifest",
            )

        pub_key = trust_state.resolve_publisher(
            bundle.key_id,
            bundle.publisher_id,
            at=ts,
            algorithm="ed25519",
        )
        payload = canonical_sha256(
            {
                "bundle_version": bundle.bundle_version,
                "publisher_id": bundle.publisher_id,
                "key_id": bundle.key_id,
                "manifest_sha256": bundle.manifest_sha256,
                "signed_at": bundle.signed_at,
            }
        ).encode("ascii")

        if not verify_ed25519(
            pub_key.public_key_pem,
            payload,
            bundle.signature_b64,
            domain=PUBLISHER_SIGNATURE_DOMAIN,
        ):
            raise ModelTrustError(
                ReasonCode.ERR_PUBLISHER_UNTRUSTED,
                "Publisher Ed25519 signature verification failed",
            )

        prov_digest = canonical_sha256(bundle.model_dump(mode="json"))
        return ProvenanceVerification(
            verifier_id=self.verifier_id,
            verifier_version=self.verifier_version,
            manifest_sha256=manifest.manifest_sha256,
            verified=True,
            publisher_id=bundle.publisher_id,
            key_id=bundle.key_id,
            source_kind="real_builtin",
            detail="Verified Ed25519 publisher signature",
            provenance_sha256=prov_digest,
        )


def _installed_package_version(package_name: str, fallback: str = "external") -> str:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return fallback


def _build_scrubbed_subprocess_env() -> dict[str, str]:
    """Build a minimal non-secret environment allowlist for child scanner processes."""
    allowed_keys = (
        "PATH",
        "SYSTEMROOT",
        "COMSPEC",
        "PATHEXT",
        "WINDIR",
        "TMP",
        "TEMP",
        "TMPDIR",
        "HOME",
        "USERPROFILE",
        "LANG",
        "LC_ALL",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "VIRTUAL_ENV",
    )
    env: dict[str, str] = {}
    for key in allowed_keys:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    env["PYTHONNOUSERSITE"] = "1"
    env["PROMPTFOO_DISABLE_TELEMETRY"] = "1"
    env["NO_ANALYTICS"] = "1"
    env["DO_NOT_TRACK"] = "1"
    env["CI"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["NO_PROXY"] = "*"
    return env


def _terminate_subprocess(proc: subprocess.Popen[bytes]) -> None:
    """Best-effort termination of child process (and POSIX process group)."""
    if sys.platform != "win32":
        killpg = getattr(os, "killpg", None)
        sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
        if killpg is not None:
            with contextlib.suppress(OSError):
                killpg(proc.pid, sigkill)
                return
    with contextlib.suppress(OSError):
        proc.kill()


def _run_bounded_subprocess(
    cmd: list[str],
    *,
    env: dict[str, str],
    timeout_seconds: int,
    max_output_bytes: int,
) -> tuple[int, bytes, bytes]:
    """Run subprocess while bounding both stream sizes incrementally during execution."""
    popen_kwargs: dict[str, Any] = {}
    if sys.platform != "win32":
        popen_kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(  # noqa: S603
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            **popen_kwargs,
        )
    except OSError as exc:
        raise ModelTrustError(
            ReasonCode.ERR_SCAN_FAILED,
            f"ModelAudit subprocess execution failed: {exc}",
        ) from exc

    overflowed = threading.Event()
    stdout_buf = bytearray()
    stderr_buf = bytearray()

    def _drain(stream: IO[bytes] | None, target: bytearray) -> None:
        if stream is None:
            return
        try:
            while not overflowed.is_set():
                chunk = stream.read(min(65536, max_output_bytes - len(target) + 1))
                if not chunk:
                    break
                target.extend(chunk)
                if len(target) > max_output_bytes:
                    overflowed.set()
                    _terminate_subprocess(proc)
                    break
        finally:
            stream.close()

    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_buf), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_buf), daemon=True)
    t_out.start()
    t_err.start()

    try:
        returncode = proc.wait(timeout=timeout_seconds + 5)
    except subprocess.TimeoutExpired as exc:
        _terminate_subprocess(proc)
        proc.wait(timeout=5)
        t_out.join(timeout=2)
        t_err.join(timeout=2)
        raise ModelTrustError(
            ReasonCode.ERR_SCAN_FAILED,
            f"ModelAudit scan timed out after {timeout_seconds}s",
        ) from exc

    t_out.join(timeout=5)
    t_err.join(timeout=5)
    if (
        overflowed.is_set()
        or len(stdout_buf) > max_output_bytes
        or len(stderr_buf) > max_output_bytes
    ):
        raise ModelTrustError(
            ReasonCode.ERR_BUDGET_EXCEEDED,
            "ModelAudit output exceeded bounded max_output_bytes",
        )
    return returncode, bytes(stdout_buf), bytes(stderr_buf)


class ModelAuditAdapter:
    """Real Promptfoo ModelAudit integration running in a bounded, offline subprocess."""

    scanner_id: str = "promptfoo-modelaudit"

    def __init__(
        self,
        *,
        timeout_seconds: int = DEFAULT_SCANNER_TIMEOUT_SECONDS,
        max_output_bytes: int = MAX_SCANNER_OUTPUT_BYTES,
    ) -> None:
        if timeout_seconds <= 0 or max_output_bytes <= 0:
            raise ModelTrustError(
                ReasonCode.ERR_POLICY_INVALID,
                "ModelAuditAdapter timeout_seconds and max_output_bytes must be positive",
            )
        self.timeout_seconds = timeout_seconds
        self.max_output_bytes = max_output_bytes
        self.scanner_version = _installed_package_version("modelaudit", "unavailable")

    def is_available(self) -> bool:
        return importlib.util.find_spec("modelaudit") is not None

    def scan(
        self,
        root: Path,
        manifest: ArtifactManifest,
        *,
        limits: ArtifactLimits,
        max_tensors: int = 4096,
        freshness_ttl_seconds: int = 3600,
        now: datetime | None = None,
        snapshots: dict[str, bytes] | None = None,
    ) -> EvidenceRecord:
        del max_tensors
        if not self.is_available():
            raise ModelTrustError(
                ReasonCode.ERR_INTEGRATION_UNAVAILABLE,
                "Promptfoo modelaudit is not installed (install optional extra 'modelaudit')",
            )

        active_snapshots = (
            snapshots
            if snapshots is not None
            else verify_and_snapshot_manifest(
                root,
                manifest,
                limits=limits,
                snapshot_bytes=True,
            )
        )
        ts = normalize_utc(now) if now is not None else utc_now()
        pkg_version = _installed_package_version("modelaudit", "unknown")
        self.scanner_version = pkg_version

        scan_flags = (
            "--format",
            "json",
            "--quiet",
            "--no-triage",
            "--strict",
            "--no-cache",
            "--timeout",
            str(self.timeout_seconds),
            "--max-size",
            str(limits.max_total_bytes),
        )
        cfg_sha = canonical_sha256(
            {
                "scanner_id": self.scanner_id,
                "scanner_version": pkg_version,
                "flags": list(scan_flags),
                "max_files": limits.max_files,
                "max_total_bytes": limits.max_total_bytes,
            }
        )

        env = _build_scrubbed_subprocess_env()

        with staged_readonly_snapshot(active_snapshots) as staged_dir:
            cmd = [
                sys.executable,
                "-E",
                "-s",
                "-m",
                "modelaudit",
                "scan",
                str(staged_dir),
                *scan_flags,
            ]
            returncode, stdout_bytes, stderr_bytes = _run_bounded_subprocess(
                cmd,
                env=env,
                timeout_seconds=self.timeout_seconds,
                max_output_bytes=self.max_output_bytes,
            )

        if returncode not in (0, 1):
            stderr_preview = stderr_bytes.decode("utf-8", errors="replace")[:300]
            raise ModelTrustError(
                ReasonCode.ERR_SCAN_FAILED,
                f"ModelAudit exited with error code {returncode}: {stderr_preview}",
            )

        stdout_text = stdout_bytes.decode("utf-8", errors="replace")
        report = strict_parse_json(
            stdout_text,
            error_code=ReasonCode.ERR_SCAN_FAILED,
            label="modelaudit JSON output",
        )

        if report.get("has_errors") is True or report.get("incomplete_coverage") is True:
            raise ModelTrustError(
                ReasonCode.ERR_SCAN_FAILED,
                "ModelAudit reported scan errors or incomplete coverage (fail-closed)",
            )
        files_scanned = report.get("files_scanned")
        if not isinstance(files_scanned, int) or files_scanned < manifest.file_count:
            raise ModelTrustError(
                ReasonCode.ERR_SCAN_FAILED,
                f"ModelAudit scanned {files_scanned} files, expected {manifest.file_count}",
            )

        issues = report.get("issues", [])
        if not isinstance(issues, list):
            raise ModelTrustError(
                ReasonCode.ERR_SCAN_FAILED,
                "ModelAudit issues field is not a list",
            )
        findings = tuple(
            str(item.get("message", item)) if isinstance(item, dict) else str(item)
            for item in issues[:32]
        )
        verdict: ScanVerdict = (
            "PASS"
            if returncode == 0 and report.get("success") is True and not findings
            else "FAIL"
        )
        return make_evidence_record(
            scanner_id=self.scanner_id,
            scanner_version=pkg_version,
            config_sha256=cfg_sha,
            manifest_sha256=manifest.manifest_sha256,
            collected_at=ts,
            freshness_ttl_seconds=freshness_ttl_seconds,
            verdict=verdict,
            source_kind="real_external",
            findings=findings,
        )


def sign_with_openssf_ecdsa(
    *,
    artifact_dir: Path,
    manifest: ArtifactManifest,
    limits: ArtifactLimits,
    ecdsa_private_pem: str,
    signature_out: Path,
) -> None:
    """Sign a verified immutable artifact snapshot using OpenSSF model_signing ECDSA."""
    if importlib.util.find_spec("model_signing") is None:
        raise ModelTrustError(
            ReasonCode.ERR_INTEGRATION_UNAVAILABLE,
            "OpenSSF model-signing is not installed (install optional extra 'signing')",
        )
    ms_hash: Any = importlib.import_module("model_signing.hashing")
    ms_sign: Any = importlib.import_module("model_signing.signing")

    snapshots = verify_and_snapshot_manifest(
        artifact_dir,
        manifest,
        limits=limits,
        snapshot_bytes=True,
    )
    with (
        staged_readonly_snapshot(snapshots) as staged_dir,
        tempfile.TemporaryDirectory(prefix="modeltrust-oms-key-") as key_dir,
    ):
        priv_path = Path(key_dir) / "ecdsa.priv.pem"
        write_private_key_secure(priv_path, ecdsa_private_pem, exclusive=True)
        staged_out = Path(key_dir) / "signature.oms.json"
        (
            ms_sign.Config()
            .use_elliptic_key_signer(private_key=priv_path)
            .set_hashing_config(ms_hash.Config().set_allow_symlinks(False))
            .sign(staged_dir, staged_out)
        )
        write_regular_text_safe(signature_out, staged_out.read_text(encoding="utf-8"))


class OpenSSFModelSigningAdapter:
    """Real OpenSSF model_signing ECDSA publisher verification adapter (Sigstore disabled v0.1)."""

    verifier_id: str = "openssf-model-signing"

    def __init__(self) -> None:
        self.verifier_version = _installed_package_version("model-signing", "unavailable")

    def is_available(self) -> bool:
        return importlib.util.find_spec("model_signing") is not None

    def _validate_oms_bundle_policy(
        self,
        signature_path: Path,
        manifest: ArtifactManifest,
    ) -> tuple[dict[str, Any], str]:
        """Read once via O_NOFOLLOW, validate OMS bundle, and return parsed dict + raw text."""
        raw_text = read_bounded_regular_text(
            signature_path,
            max_bytes=MAX_CONFIG_BYTES,
            error_code=ReasonCode.ERR_PUBLISHER_UNTRUSTED,
            label="OMS signature bundle",
        )
        bundle = strict_parse_json(
            raw_text,
            error_code=ReasonCode.ERR_PUBLISHER_UNTRUSTED,
            label="OMS signature bundle",
        )
        dsse = bundle.get("dsseEnvelope")
        if not isinstance(dsse, dict) or not isinstance(dsse.get("payload"), str):
            raise ModelTrustError(
                ReasonCode.ERR_PUBLISHER_UNTRUSTED,
                "OMS signature missing dsseEnvelope.payload",
            )
        try:
            payload_raw = base64.b64decode(dsse["payload"].encode("ascii"), validate=True).decode(
                "utf-8"
            )
        except Exception as exc:
            raise ModelTrustError(
                ReasonCode.ERR_PUBLISHER_UNTRUSTED,
                f"Invalid base64/UTF-8 in OMS DSSE payload: {exc}",
            ) from exc
        statement = strict_parse_json(
            payload_raw,
            error_code=ReasonCode.ERR_PUBLISHER_UNTRUSTED,
            label="OMS in-toto statement",
        )
        predicate = statement.get("predicate")
        if not isinstance(predicate, dict):
            raise ModelTrustError(
                ReasonCode.ERR_PUBLISHER_UNTRUSTED,
                "OMS statement missing predicate",
            )
        serialization = predicate.get("serialization", {})
        if isinstance(serialization, dict) and serialization.get("allow_symlinks") is True:
            raise ModelTrustError(
                ReasonCode.ERR_SYMLINK_REJECTED,
                "OMS bundle with allow_symlinks=true is rejected by ModelTrust policy",
            )
        resources = predicate.get("resources")
        if not isinstance(resources, list) or len(resources) != manifest.file_count:
            raise ModelTrustError(
                ReasonCode.ERR_HASH_MISMATCH,
                "OMS bundle resource count does not match artifact manifest",
            )
        return bundle, raw_text

    def verify(
        self,
        signature_path: Path,
        manifest: ArtifactManifest,
        trust_state: TrustState,
        *,
        limits: ArtifactLimits | None = None,
        now: datetime | None = None,
        snapshots: dict[str, bytes] | None = None,
        artifact_dir: Path | None = None,
        publisher_id: str | None = None,
        key_id: str | None = None,
        sigstore_trust_config: Path | None = None,
    ) -> ProvenanceVerification:
        if not self.is_available():
            raise ModelTrustError(
                ReasonCode.ERR_INTEGRATION_UNAVAILABLE,
                "OpenSSF model-signing is not installed (install optional extra 'signing')",
            )
        if sigstore_trust_config is not None or (publisher_id is not None and key_id is None):
            raise ModelTrustError(
                ReasonCode.ERR_INTEGRATION_UNAVAILABLE,
                "Sigstore OIDC verification is disabled in v0.1.0 "
                "(not verified offline in CI); use ECDSA publisher keys instead",
            )
        if publisher_id is None or key_id is None:
            raise ModelTrustError(
                ReasonCode.ERR_PUBLISHER_UNTRUSTED,
                "OMS ECDSA verification requires both publisher_id and key_id",
            )

        ms_verify: Any = importlib.import_module("model_signing.verifying")

        ts = normalize_utc(now) if now is not None else utc_now()
        pkg_version = _installed_package_version("model-signing", "unknown")
        self.verifier_version = pkg_version

        effective_limits = limits or ArtifactLimits()
        if snapshots is not None:
            active_snapshots = snapshots
        elif artifact_dir is not None:
            active_snapshots = verify_and_snapshot_manifest(
                artifact_dir,
                manifest,
                limits=effective_limits,
                snapshot_bytes=True,
            )
        else:
            raise ModelTrustError(
                ReasonCode.ERR_MANIFEST_INVALID,
                "OMS verification requires snapshots or artifact_dir",
            )

        bundle_data, raw_sig_text = self._validate_oms_bundle_policy(signature_path, manifest)

        pub_rec = trust_state.resolve_publisher(
            key_id,
            publisher_id,
            at=ts,
            algorithm="ecdsa",
        )
        with (
            staged_readonly_snapshot(active_snapshots) as staged_dir,
            tempfile.TemporaryDirectory(prefix="modeltrust-oms-pub-") as pub_dir,
        ):
            pub_path = Path(pub_dir) / "ecdsa.pub.pem"
            staged_sig_path = Path(pub_dir) / "validated.oms.sig"
            write_regular_text_safe(pub_path, pub_rec.public_key_pem)
            write_regular_text_safe(staged_sig_path, raw_sig_text)
            try:
                (
                    ms_verify.Config()
                    .use_elliptic_key_verifier(public_key=pub_path)
                    .set_ignore_unsigned_files(False)
                    .verify(staged_dir, staged_sig_path)
                )
            except Exception as exc:
                raise ModelTrustError(
                    ReasonCode.ERR_PUBLISHER_UNTRUSTED,
                    f"OMS ECDSA verification failed: {exc}",
                ) from exc

        return ProvenanceVerification(
            verifier_id=self.verifier_id,
            verifier_version=pkg_version,
            manifest_sha256=manifest.manifest_sha256,
            verified=True,
            publisher_id=pub_rec.owner_id,
            key_id=pub_rec.key_id,
            source_kind="real_external",
            detail=f"Verified OpenSSF model_signing ECDSA signature ({pkg_version})",
            provenance_sha256=canonical_sha256(bundle_data),
        )


class MockScannerAdapter:
    """Test-only mock scanner tagged 'mock' and always rejected at admission."""

    scanner_id: str = "mock-scanner"
    scanner_version: str = "0.0.0-mock"

    def scan(
        self,
        root: Path,
        manifest: ArtifactManifest,
        *,
        limits: ArtifactLimits,
        max_tensors: int = 4096,
        freshness_ttl_seconds: int = 3600,
        now: datetime | None = None,
        snapshots: dict[str, bytes] | None = None,
    ) -> EvidenceRecord:
        del root, limits, max_tensors, snapshots
        ts = normalize_utc(now) if now is not None else utc_now()
        return make_evidence_record(
            scanner_id=self.scanner_id,
            scanner_version=self.scanner_version,
            manifest_sha256=manifest.manifest_sha256,
            collected_at=ts,
            freshness_ttl_seconds=freshness_ttl_seconds,
            verdict="PASS",
            source_kind="mock",
            findings=(),
        )


def load_evidence_record(path: Path) -> EvidenceRecord:
    """Load and self-verify an EvidenceRecord file (for inspection only; not trusted for admit)."""
    data = load_structured_file(
        path,
        error_code=ReasonCode.ERR_EVIDENCE_MISMATCH,
        label="evidence",
    )
    try:
        record = EvidenceRecord.model_validate(data)
    except ValidationError as exc:
        raise ModelTrustError(
            ReasonCode.ERR_EVIDENCE_MISMATCH,
            f"Malformed evidence record in {path}: {exc}",
        ) from exc
    if record.compute_digest() != record.evidence_sha256:
        raise ModelTrustError(
            ReasonCode.ERR_EVIDENCE_MISMATCH,
            f"Evidence self-digest mismatch in {path}",
        )
    return record
