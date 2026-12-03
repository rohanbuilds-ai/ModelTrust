# Changelog

All notable changes to ModelTrust are documented in this file.

## [0.1.0] - 2026-12-03

Initial public release candidate of **ModelTrust Gate**: policy-bound signed admission receipts and verified SafeTensors NumPy loading.

### Added
- **Deterministic multi-file manifests (`modeltrust.manifest`):** SHA-256 inventory, relative path traversal/NFC/Windows-reserved-name/case-collision rejection, `O_NOFOLLOW` + ancestor symlink/reparse-point checks, shard index validation, and count/byte/per-file budgets.
- **Versioned policy & operator trust state (`modeltrust.policy`, `modeltrust.trust`):** Canonical SHA-256 bindings over `AdmissionPolicy`, `TrustState`, monotonic `min_state_version` / `min_revocation_epoch` anti-rollback checks, and disjoint Ed25519/ECDSA key separation across `issuer`, `publisher`, and `scanner` roles.
- **Ed25519 admission receipts & verified SafeTensors NumPy loader (`modeltrust.receipt`, `modeltrust.admission`, `modeltrust.loader`):** Domain-separated Ed25519 signatures bound to manifest, policy, trust/revocation state, evidence records/freshness, and loader restrictions; single-pass immutable snapshot loading into `safetensors.numpy.load` without reopening mutable paths.
- **Real security integrations (`modeltrust.evidence`):**
  - `BuiltinSafeTensorsScanner` and `Ed25519PublisherVerifier`.
  - Optional `ModelAuditAdapter` (`modelaudit==0.2.59`) executing offline in a scrubbed, output-bounded subprocess over the exact verified snapshot.
  - Optional `OpenSSFModelSigningAdapter` (`model-signing==1.1.1`) verifying ECDSA DSSE/in-toto bundles over the verified snapshot (`set_ignore_unsigned_files(False)`, rejecting `allow_symlinks=true`).
- **Authenticated external evidence (`SignedEvidenceEnvelope`) & CLI (`modeltrust`):** Commands `keygen`, `manifest`, `scan`, `admit`, `verify-receipt`, `load` with deterministic JSON output, stable `ReasonCode`s, and documented `ExitCode`s.
- **Adversarial conformance suite (`modeltrust.conformance`) & synthetic demo generator (`examples/generate_demo.py`).**

### Security
- Rejected unsigned caller-supplied evidence JSON (`ERR_EVIDENCE_FORGED`) and mock/deferred evidence (`ERR_EVIDENCE_UNTRUSTED_MOCK`).
- Disabled untested Sigstore OIDC verification path in `v0.1.0` fail-closed (`ERR_INTEGRATION_UNAVAILABLE`); retained tested OpenSSF ECDSA integration.
- Hardened `strict_parse_json` / `strict_parse_yaml` against duplicate keys, `NaN`/`Infinity`, YAML anchors/aliases, and excessive nesting depth (`> 64`).
- Eliminated OMS signature bundle TOCTOU by verifying staged immutable bundle bytes; added scrubbed subprocess env + incremental stdout/stderr stream truncation; enforced issuer validity at both `issued_at` and verification time; enforced per-file remaining byte budgets and exclusive `keygen` writes (`O_EXCL` / `fchmod 0o600` on POSIX).
- Upgraded `cryptography` to `>=50.0.0,<52.0.0` (`51.0.0` locked) and `pyopenssl` to `26.5.1`, resolving known CVEs in `cryptography 46.0.7`.

### Known Limitations
- SafeTensors models only; snapshots must fit within host RAM (`LoaderRestrictions.max_snapshot_bytes`).
- Sigstore OIDC verification and rootless Docker CI are deferred to `v0.2.0`.
- Subprocess scanner isolation uses env scrubbing, timeouts, and stream caps rather than OS seccomp/cgroup/Job-Object sandboxing.
