# ModelTrust Gate — M1 Completion Report

**Date:** 2026-12-03 | **Environment:** Windows 11, Python 3.13.7, `uv 0.13.0` | **Status:** M1 Complete

---

## 1. Delivered Scope

- **Typed `uv` project (`pyproject.toml`, `uv.lock`):** Minimal pinned runtime dependencies (`cryptography==46.0.7`, `numpy==2.3.5`, `pydantic==2.12.5`, `pyyaml==6.0.4`, `safetensors==0.7.0`) and dev dependencies (`pytest`, `hypothesis`, `ruff`, `mypy`, `types-pyyaml`). Configured for Python 3.12 and 3.13 compatibility (`requires-python = ">=3.12,<3.14"`, `ruff` target `py312`, `mypy` `python_version = "3.12"`, `strict = true`).
- **Deterministic Multi-File Manifests (`src/modeltrust/manifest.py`):** Computes SHA-256, file sizes, roles, and canonical `manifest_sha256`; rejects traversal, symlinks/NTFS junctions/reparse points, non-regular files, disallowed extensions (`.pkl`, `.pt`, `.py`, `.onnx`, `.gguf`, `.exe`, etc.), Windows reserved device names, trailing dots/spaces, non-NFC/case-colliding paths, broken/escaping SafeTensors shard indices, and budget violations (`max_files`, `max_file_bytes`, `max_total_bytes`).
- **Versioned Policy & Trusted Operator State (`src/modeltrust/policy.py`, `src/modeltrust/trust.py`):** Enforces canonical `policy_sha256`, `trust_state_sha256`, `revocation_state_sha256`, monotonic `state_version`/`revocation_epoch` anti-rollback checks, explicit revocation records (`receipt`, `key`, `manifest`), and strict separation between `trusted_issuers` and `trusted_publishers`.
- **Policy-Bound Ed25519 Receipts & Fail-Closed Revalidation (`src/modeltrust/receipt.py`, `src/modeltrust/admission.py`):** Uses `cryptography` Ed25519 with domain separation (`modeltrust-receipt-v1\n`) binding artifact manifest, policy, trust state, revocation state, scanner evidence digests/freshness, approved loader, loader restrictions, issuer identity, receipt ID, and TTL. Revalidation rejects tampered artifacts/receipts, forged signatures, publisher keys used as issuers, policy/trust changes, expired/revoked receipts, stale/mismatched/missing evidence, and mock evidence (`ERR_EVIDENCE_UNTRUSTED_MOCK`).
- **Verified SafeTensors NumPy Loader (`src/modeltrust/loader.py`):** Revalidates receipt/policy/trust state, captures bounded immutable `bytes` snapshots in one `O_NOFOLLOW` pass without reopening disk paths, validates SafeTensors headers/offsets, and stages all shards in memory before returning atomically (no partial multi-file loads).
- **Typed Integration Boundaries (`src/modeltrust/evidence.py`):** Real built-in `BuiltinSafeTensorsScanner` and `Ed25519PublisherVerifier`, plus typed adapters for `ModelAuditAdapter` and `OpenSSFModelSigningAdapter` that fail closed (`ERR_INTEGRATION_UNAVAILABLE`) when absent, and `MockScannerAdapter` whose outputs are unconditionally rejected at admission.
- **CLI & Synthetic Demo (`src/modeltrust/cli.py`, `examples/generate_demo.py`, `examples/demo/`):** Commands `keygen`, `manifest`, `scan`, `admit`, `verify-receipt`, `load` with JSON output, `ReasonCode`, and documented `ExitCode` (`0`, `2`, `3`, `4`, `5`).
- **Documentation (`README.md`, `THREAT_MODEL.md`).**

---

## 2. Actual Verification Results

Executed after the final code and test edits:

| Check | Command | Observed Result |
|---|---|---|
| Lockfile integrity | `uv lock --check` | Exit 0 (`Resolved 26 packages`) |
| Test suite (security + Hypothesis) | `uv run pytest -v` | **49 passed in 2.27s** (0 failed, 0 skipped) across `test_adapters.py`, `test_cli.py`, `test_loader_and_toctou.py`, `test_manifest.py`, `test_policy_and_trust.py`, `test_properties.py` |
| Linter | `uv run ruff check src tests examples` | Exit 0 (`All checks passed!`) |
| Strict typecheck | `uv run mypy src tests examples` | Exit 0 (`Success: no issues found in 20 source files`) |
| CLI demo receipt verification | `uv run modeltrust verify-receipt ...` | Exit 0 (`reason_code: "OK"`, `manifest_sha256: 6039a8e2...`) |
| CLI demo verified NumPy load | `uv run modeltrust load ...` | Exit 0 (`reason_code: "OK"`, `shard_count: 2`, `tensor_count: 2`) |

---

## 3. Limitations & Explicit Scope Boundaries

1. **Python version tested:** Executed directly on Python 3.13.7 on Windows 11; Python 3.12 compatibility is enforced via `ruff` (`py312`) and `mypy` (`python_version = "3.12"`) rather than a separate installed 3.12 interpreter.
2. **Symlink vs. Junction testing on Windows:** Unprivileged Windows 11 blocks `os.symlink()`, so `test_build_manifest_rejects_symlink_or_reparse_junction` exercises a real NTFS directory junction (`_winapi.CreateJunction`) on Windows and `os.symlink` on POSIX.
3. **In-memory snapshot constraint:** `load_verified_safetensors_numpy` buffers verified file bytes in RAM (`max_snapshot_bytes`, `max_total_bytes`), making M1 suitable for small/medium models within host RAM limits rather than multi-tens-of-GB streaming mmap workloads.
4. **Concurrent revocation & bypass limits:** ModelTrust does not protect applications that bypass `modeltrust.loader` / `modeltrust load`, cannot preempt an in-memory parse after `revalidate_receipt()` succeeds if a revocation occurs concurrently, assumes operator-protected `policy.yaml` / `trust_state.yaml` plus an externally persisted monotonic floor to stop disk-level rollback, and does not prove learned weights are free of training-time backdoors.

---

## 4. Deferred Integrations & Next Steps (M2)

- **Promptfoo ModelAudit full integration:** `ModelAuditAdapter` provides the typed `ScannerAdapter` boundary and JSON subprocess invocation path when `modelaudit` is on `PATH`, failing closed with `ERR_INTEGRATION_UNAVAILABLE` otherwise; pinned optional-extra integration and conformance testing are deferred to M2.
- **OpenSSF `model_signing` / Sigstore verification:** `OpenSSFModelSigningAdapter` provides the typed `ProvenanceVerifierAdapter` boundary and fails closed (`ERR_INTEGRATION_UNAVAILABLE`); real Fulcio/Rekor/DSSE verification (including shard and symlink policy hardening identified in Phase 0) is deferred to M2.
- **Additional verified loaders & WSL2/Docker matrix:** Extend verified snapshot/descriptor-pinned loading to additional safe loaders (`onnxruntime` with path-confined `external_data`) and run the conformance suite across Ubuntu 24.04 WSL2 and rootless Docker in M2.
