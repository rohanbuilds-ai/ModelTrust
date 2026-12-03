# ModelTrust Gate — M2 Completion Report

**Date:** 2026-12-03 | **Platforms Verified:** Windows 11 (Python 3.13.7) & Ubuntu 24.04 WSL2 (Python 3.12.3) | **Status:** M2 Complete

---

## 1. Real Security Integrations

| Integration | Package & Version | Execution & Trust Binding | Fail-Closed Behavior |
|---|---|---|---|
| **Promptfoo ModelAudit** (`ModelAuditAdapter`) | `modelaudit==0.2.59` (optional extra `modelaudit` / `integrations`) | Runs `python -m modelaudit scan <staged_dir> --format json --quiet --no-triage --strict --no-cache` offline (`PROMPTFOO_DISABLE_TELEMETRY=1`, `NO_ANALYTICS=1`, `DO_NOT_TRACK=1`) on a read-only copy of the verified snapshot; bounds timeout (`30s` default) and output (`4 MiB`), parses strict JSON, and binds `scanner_version`, `config_sha256`, `manifest_sha256`, and `collected_at`. | Fails closed with `ERR_INTEGRATION_UNAVAILABLE` if absent, `ERR_BUDGET_EXCEEDED` on oversized output, `ERR_SCAN_FAILED` on timeout/exit code `2`/`has_errors`/`incomplete_coverage`/insufficient `files_scanned`/findings. |
| **OpenSSF Model Signing** (`OpenSSFModelSigningAdapter`) | `model-signing==1.1.1` (optional extra `signing` / `integrations`) | Verifies `model_signing` DSSE/in-toto bundles via `use_elliptic_key_verifier` (ECDSA keys in `TrustState.trusted_publishers`) or `use_sigstore_verifier` (`TrustState.trusted_sigstore_identities`) over a read-only copy of the exact verified snapshot; enforces `set_ignore_unsigned_files(False)` and rejects `allow_symlinks=true` bundles (`ERR_SYMLINK_REJECTED`). | Fails closed with `ERR_INTEGRATION_UNAVAILABLE` if absent, `ERR_SYMLINK_REJECTED` on symlink-allowing bundle, `ERR_KEY_REVOKED`/`ERR_PUBLISHER_UNTRUSTED`/`ERR_HASH_MISMATCH` on invalid key, revoked key, or tampered files. |

Note: Genuine integration tests ([tests/test_adapters.py](tests/test_adapters.py), [src/modeltrust/conformance.py](src/modeltrust/conformance.py)) run real `modelaudit` and `model_signing` against locally generated synthetic SafeTensors packages and local keys; `MockScannerAdapter` is isolated to negative tests proving mock evidence (`source_kind="mock"`) is unconditionally rejected (`ERR_EVIDENCE_UNTRUSTED_MOCK`).

---

## 2. Core Security Boundary Audit & Fixes

1. **Forged scanner evidence fixed:** Removed raw unsigned `--evidence` acceptance from `modeltrust admit`. Admission now runs trusted scanners directly over the verified snapshot (`--scanner builtin`, `--scanner modelaudit`) or requires an Ed25519 `SignedEvidenceEnvelope` verified against `TrustState` (`load_authenticated_evidence`, rejecting unsigned JSON with `ERR_EVIDENCE_FORGED`).
2. **Parent-directory symlinks & Windows reparse points fixed:** Added `check_ancestors_no_symlink_or_reparse` in [src/modeltrust/fs_safe.py](src/modeltrust/fs_safe.py) enforced on artifact directories, config/policy/trust/receipt files, and key files.
3. **File-descriptor leak on budget/type rejection fixed:** Wrapped `os.open` descriptors immediately in `with os.fdopen(fd, "rb", closefd=True)` inside [src/modeltrust/manifest.py](src/modeltrust/manifest.py) and [src/modeltrust/fs_safe.py](src/modeltrust/fs_safe.py) (discovered via Windows `WinError 32` cleanup failure on oversized-file rejection).
4. **Strict JSON & YAML parsing added:** Implemented [src/modeltrust/parsing.py](src/modeltrust/parsing.py) (`strict_parse_json` rejecting duplicate keys and `NaN`/`Infinity`; `strict_parse_yaml` rejecting YAML anchors/aliases, duplicate keys, and non-string keys).
5. **Same-snapshot consistency:** `evaluate_and_admit` captures one verified byte snapshot via `verify_and_snapshot_manifest(..., snapshot_bytes=True)` and passes it to all scanners (`BuiltinSafeTensorsScanner`, `ModelAuditAdapter`) and verifiers (`OpenSSFModelSigningAdapter`) via `staged_readonly_snapshot`.
6. **Private-key permissions & repo hygiene:** `write_private_key_secure` enforces `0o600` on POSIX, `read_private_key_secure` rejects group/other-readable keys on POSIX, `.gitignore` excludes `*.priv.pem`/`*.key`/`*private*.pem`, and [tests/test_security_audit.py](tests/test_security_audit.py) asserts zero private keys exist under `examples/demo/`.

---

## 3. Cross-Platform Verification Results

| Check | Windows 11 (Python 3.13.7) | Ubuntu 24.04 WSL2 (Python 3.12.3) |
|---|---|---|
| `uv lock --check` | Exit 0 (`Resolved 115 packages`) | Exit 0 (`Resolved 115 packages`) |
| `pytest -v` (full suite + Hypothesis + conformance) | **64 passed in 12.03s** (0 failed, 0 skipped) | **64 passed in 8.63s** (0 failed, 0 skipped) |
| `ruff check src tests examples benchmarks` | Exit 0 (`All checks passed!`) | Exit 0 (`All checks passed!`) |
| `mypy src tests examples benchmarks` (`strict`) | Exit 0 (`27 source files`) | Exit 0 (`27 source files`) |
| Admission conformance (`benchmarks/run_conformance.py`) | **20/20 passed**, 0 unauthorized loads ([conformance_windows.json](results/conformance_windows.json)) | **20/20 passed**, 0 unauthorized loads ([conformance_linux.json](results/conformance_linux.json)) |
| Core-only (no `--extra integrations`) fail-closed check | — | Verified `ModelAuditAdapter` & `OpenSSFModelSigningAdapter` return `ERR_INTEGRATION_UNAVAILABLE` |
| CLI demo (`modeltrust load examples/demo/...`) | Exit 0 (`reason_code: "OK"`, 2 shards / 2 tensors) | Exit 0 (`reason_code: "OK"`, 2 shards / 2 tensors) |

---

## 4. Admission Conformance Summary (20/20 Passed on Both Platforms)

All 20 scenarios executed via `benchmarks/run_conformance.py` produced identical decisions and `0` unauthorized tensor loads on both Windows 11 and Ubuntu 24.04 WSL2:

| ID | Scenario | Expected | Observed (Win11 & WSL2) |
|---|---|---|---|
| `C01` | Valid multi-shard artifact + ModelAudit + OMS ECDSA + load | `ALLOW` / `OK` | `ALLOW` / `OK` |
| `C02` | Modified weights | `DENY` / `ERR_HASH_MISMATCH` | `DENY` / `ERR_HASH_MISMATCH` |
| `C03` | Modified `config.json` | `DENY` / `ERR_HASH_MISMATCH` | `DENY` / `ERR_HASH_MISMATCH` |
| `C04` | Missing shard | `DENY` / `ERR_MISSING_FILE` | `DENY` / `ERR_MISSING_FILE` |
| `C05` | Additional unexpected file | `DENY` / `ERR_UNEXPECTED_FILE` | `DENY` / `ERR_UNEXPECTED_FILE` |
| `C06` | Substituted shard | `DENY` / `ERR_HASH_MISMATCH` | `DENY` / `ERR_HASH_MISMATCH` |
| `C07` | Invalid OMS publisher signature | `DENY` / `ERR_PUBLISHER_UNTRUSTED` | `DENY` / `ERR_PUBLISHER_UNTRUSTED` |
| `C08` | Forged unsigned scanner evidence | `DENY` / `ERR_EVIDENCE_FORGED` | `DENY` / `ERR_EVIDENCE_FORGED` |
| `C09` | Unknown receipt issuer | `DENY` / `ERR_UNTRUSTED_ISSUER` | `DENY` / `ERR_UNTRUSTED_ISSUER` |
| `C10` | Receipt payload tampering | `DENY` / `ERR_RECEIPT_INVALID_SIGNATURE` | `DENY` / `ERR_RECEIPT_INVALID_SIGNATURE` |
| `C11` | Policy change after admission | `DENY` / `ERR_POLICY_MISMATCH` | `DENY` / `ERR_POLICY_MISMATCH` |
| `C12` | Trust-store change after admission | `DENY` / `ERR_TRUST_STATE_MISMATCH` | `DENY` / `ERR_TRUST_STATE_MISMATCH` |
| `C13` | Publisher key revocation | `DENY` / `ERR_KEY_REVOKED` | `DENY` / `ERR_KEY_REVOKED` |
| `C14` | Receipt revocation | `DENY` / `ERR_RECEIPT_REVOKED` | `DENY` / `ERR_RECEIPT_REVOKED` |
| `C15` | Expired receipt | `DENY` / `ERR_RECEIPT_EXPIRED` | `DENY` / `ERR_RECEIPT_EXPIRED` |
| `C16` | Stale scanner evidence | `DENY` / `ERR_EVIDENCE_STALE` | `DENY` / `ERR_EVIDENCE_STALE` |
| `C17` | Trusted-state rollback | `DENY` / `ERR_TRUST_STATE_ROLLBACK` | `DENY` / `ERR_TRUST_STATE_ROLLBACK` |
| `C18` | Verification-to-loading file substitution | `DENY` / `ERR_HASH_MISMATCH` | `DENY` / `ERR_HASH_MISMATCH` |
| `C19` | Scanner failure (`auto_map` in config) | `DENY` / `ERR_SCAN_FAILED` | `DENY` / `ERR_SCAN_FAILED` |
| `C20` | Oversized artifact exceeding budget | `DENY` / `ERR_BUDGET_EXCEEDED` | `DENY` / `ERR_BUDGET_EXCEEDED` |

*(Exact JSON records in [results/conformance_windows.json](results/conformance_windows.json) and [results/conformance_linux.json](results/conformance_linux.json).)*

---

## 5. Lightweight Benchmark Measurements

Raw samples preserved in [results/benchmark_windows.json](results/benchmark_windows.json) and [results/benchmark_linux.json](results/benchmark_linux.json) (7 reps after 1 warmup for in-process operations; 3 reps after 1 warmup for `ModelAuditAdapter` subprocess; 5 reps for `8 MiB`). Memory reflects `tracemalloc` Python heap peak (`ModelAudit` subprocess RSS is external).

### Windows 11 (Python 3.13.7) — Median (IQR) in ms

| Workload | Manifest | Builtin Scan | ModelAudit Subproc | Receipt Issue | Receipt Verify | Verified Load | Ordinary Load | Load Delta | Peak Heap (KiB) |
|---|---|---|---|---|---|---|---|---|---|
| `tiny_16kib_1shard` (16,242 B) | 4.331 (1.212) | 3.714 (0.487) | 2039.164 (201.746) | 11.648 (1.387) | 0.674 (0.054) | 10.067 (2.952) | 0.421 (0.309) | +9.646 | 1051.85 |
| `small_1mib_2shards` (1,048,962 B) | 22.104 (8.904) | 19.127 (3.268) | 2007.600 (94.372) | 11.109 (10.172) | 1.116 (0.340) | 13.387 (2.633) | 0.845 (0.175) | +12.542 | 2061.11 |
| `medium_8mib_4shards` (8,389,278 B) | 33.147 (5.740) | 31.133 (11.662) | 2080.611 (156.602) | 45.020 (19.919) | 1.964 (0.308) | 49.482 (6.269) | 8.737 (2.502) | +40.745 | 16393.13 |

### Ubuntu 24.04 WSL2 (Python 3.12.3) — Median (IQR) in ms

| Workload | Manifest | Builtin Scan | ModelAudit Subproc | Receipt Issue | Receipt Verify | Verified Load | Ordinary Load | Load Delta | Peak Heap (KiB) |
|---|---|---|---|---|---|---|---|---|---|
| `tiny_16kib_1shard` (16,242 B) | 0.688 (0.070) | 0.731 (0.082) | 1344.678 (70.315) | 1.407 (0.221) | 0.359 (0.051) | 1.232 (0.433) | 0.028 (0.004) | +1.204 | 1047.30 |
| `small_1mib_2shards` (1,048,962 B) | 1.552 (0.350) | 1.983 (0.510) | 1314.946 (20.468) | 2.526 (0.648) | 0.326 (0.090) | 3.196 (0.540) | 0.254 (0.161) | +2.942 | 2056.43 |
| `medium_8mib_4shards` (8,389,278 B) | 6.818 (0.608) | 10.422 (0.512) | 1558.411 (279.142) | 10.458 (1.829) | 0.361 (0.031) | 21.901 (1.033) | 1.902 (1.177) | +19.999 | 16392.96 |

**Takeaway:** Runtime receipt verification takes `< 2 ms` (`0.36 ms` on WSL2 Linux), and full verified SafeTensors snapshot loading adds `+1.2 ms` to `+20.0 ms` on Linux (`+9.6 ms` to `+40.7 ms` on Windows) for up to `8 MiB` packages, while `ModelAudit` subprocess startup dominates admission-time scanning (`~1.3–2.1 s` fixed Python subprocess overhead).

---

## 6. Remaining Limitations & Release Blockers

1. **In-memory snapshot memory footprint:** `load_verified_safetensors_numpy` holds verified shard bytes in RAM during loading (`~2x` file size peak heap on `8 MiB` = `16.4 MiB`), limiting M2 to models fitting comfortably in host RAM.
2. **Sigstore online/offline OIDC test not exercised in CI:** `OpenSSFModelSigningAdapter` implements `use_sigstore_verifier`, but live Fulcio/Rekor OIDC signing requires browser/CI OIDC tokens and was not exercised offline; only local ECDSA `model_signing` end-to-end verification is test-covered in M2.
3. **Subprocess memory & Windows ACL granularity:** `tracemalloc` measures parent Python heap only (not `modelaudit` subprocess RSS), and Windows private-key mode enforcement relies on NTFS user ACLs rather than POSIX `0o600` mode bits.
4. **Release blockers before public v0.1.0 tag:**
   - Add an offline Fulcio/Rekor test fixture (or local Sigstore trust-config fixture) to verify the `use_sigstore_verifier` branch in automated tests.
   - Add rootless-Docker CI verification alongside Windows 11 and WSL2.
