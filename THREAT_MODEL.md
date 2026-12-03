# ModelTrust Threat Model (`v0.1.0`)

## 1. Protected Assets

- Host and Python runtime loading model artifacts (`modeltrust.loader`).
- Integrity and authenticity of multi-file SafeTensors model packages (`*.safetensors`, `model.safetensors.index.json`, `config.json`).
- Operator admission state (`AdmissionPolicy`, `TrustState`, revocations), private keys, and signed `AdmissionReceipt` tokens.

## 2. Trust Boundaries & Hardened Controls

1. **Untrusted Model & Config Filesystem Paths (`fs_safe.py`, `manifest.py`):**
   - Model directories, files, filenames, shard index JSONs, and config/receipt/output paths are treated as untrusted input.
   - Defenses: ancestor + leaf symlink/NTFS-junction/reparse-point rejection (`check_ancestors_no_symlink_or_reparse`), `O_NOFOLLOW` + immediate `os.fdopen` + `os.fstat` regularity/size verification, strict POSIX relative path checks, case/Unicode-collision rejection, unsafe extension blocking, duplicate/role-spoofed manifest rejection, and per-file remaining-budget caps before reading into RAM.
2. **Strict Structured Parsing (`parsing.py`):**
   - `strict_parse_json` rejects duplicate keys, `NaN`/`Infinity`/`-Infinity`, and nesting depth `> 64`.
   - `strict_parse_yaml` rejects YAML aliases/anchors, duplicate mapping keys, non-string keys, and nesting depth `> 64`.
3. **Same-Snapshot Scanner & Verifier Execution (`manifest.py`, `evidence.py`, `admission.py`):**
   - `evaluate_and_admit` captures one verified immutable byte snapshot bounded by `min(artifact_limits.max_total_bytes, loader_restrictions.max_snapshot_bytes)`.
   - `BuiltinSafeTensorsScanner`, `ModelAuditAdapter`, and `OpenSSFModelSigningAdapter` operate on that exact snapshot (via `staged_readonly_snapshot` and staged bounded signature bundle copies for external tools), preventing TOCTOU substitution between scanning, signature verification, and receipt issuance.
   - `ModelAuditAdapter` runs `python -E -s -m modelaudit scan ...` in an offline subprocess with a scrubbed non-secret environment allowlist, timeout, and incremental stdout/stderr stream termination (`max_output_bytes`), failing closed on operational errors, incomplete coverage, or findings.
   - `OpenSSFModelSigningAdapter` verifies ECDSA `model_signing` bundles (`set_ignore_unsigned_files(False)`, rejecting `allow_symlinks=true`). Sigstore OIDC verification is disabled fail-closed in `v0.1.0` (`ERR_INTEGRATION_UNAVAILABLE`).
4. **Evidence Authentication, Receipt Binding & Role Key Separation (`trust.py`, `evidence.py`, `receipt.py`):**
   - Unsigned caller-supplied scanner JSON is rejected (`ERR_EVIDENCE_FORGED`); mock/deferred evidence is unconditionally rejected (`ERR_EVIDENCE_UNTRUSTED_MOCK`).
   - `SignedEvidenceEnvelope` checks scanner key validity at both current evaluation time and `collected_at`; `verify_receipt_signature` verifies issuer key validity at both `payload.issued_at` and verification time.
   - `TrustState` enforces disjoint `trusted_issuers` (Ed25519), `trusted_publishers` (Ed25519 or ECDSA), and `trusted_scanners` (Ed25519) key sets with distinct domain-separation tags.
5. **Private-Key Hygiene (`fs_safe.py`, `cli.py`, `.gitignore`):**
   - `write_private_key_secure` creates private keys with `O_NOFOLLOW`, `0o600` open mode + `os.fchmod` on POSIX, and exclusive creation (`O_EXCL`) in `modeltrust keygen`; `read_private_key_secure` rejects POSIX keys readable by group/others (`mode & 0o077 != 0`).
   - `.gitignore` excludes `*.priv.pem`, `*.key`, `*private*.pem`, `.hypothesis/`, `dist/`, and `artifacts/`; `examples/demo/` contains zero private keys.
6. **Verification -> Python Loader (`loader.py`):**
   - `load_verified_safetensors_numpy` executes `revalidate_receipt()` first, enforces `max_snapshot_bytes` before allocation, reads verified files once into immutable `bytes`, parses via `safetensors.numpy.load(raw_bytes)` without reopening disk paths, and returns all shards atomically.

## 3. Verification Decision Point, Isolation & Rollback Assumptions

- **Decision point & concurrent revocation:** `revalidate_receipt()` verifies signatures, policy digest, trust-state digest, revocation-state digest, TTL, and evidence freshness immediately before snapshot acquisition. Concurrent revocations written *after* `revalidate_receipt()` returns cannot preempt an already-running in-memory parse; long-lived services should re-check `revalidate_receipt()` at inference request boundaries.
- **Subprocess OS isolation limitations:** ModelTrust scrubs environment secrets and bounds runtime/output streams for `ModelAuditAdapter`, but does **not** enforce OS-level cgroups, Linux namespaces/seccomp, or Windows Job Objects around child scanner processes. Host-level process confinement and RSS limits are operator responsibilities.
- **Trusted operator state & clock integrity:** ModelTrust assumes `policy.yaml`, `trust_state.yaml`, and trusted public keys are integrity-protected by the operator, callers persist/supply monotonic `min_state_version` / `min_revocation_epoch` rollback floors, and the host UTC clock is accurate.

## 4. Explicit Non-Goals

- Applications that bypass `modeltrust.loader` / `modeltrust load` (e.g. calling `torch.load` or `safetensors` directly).
- Compromised local administrator / root / kernel or in-process Python memory tampering.
- Weight-space poisoning or behavioral backdoors inside structurally valid SafeTensors tensors.
