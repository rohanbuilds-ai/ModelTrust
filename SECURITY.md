# Security Policy

## Supported Versions

| Version | Status |
|---|---|
| `0.1.x` | Security updates and bug fixes supported |
| `< 0.1.0` | Pre-release milestones; unsupported |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

- Report suspected vulnerabilities privately through GitHub Security Advisories for the repository (or contact the repository maintainers privately before any public disclosure).
- Include the affected `modeltrust` version, Python version, OS/platform, reproduction steps or minimal proof-of-concept, and expected vs. actual `ReasonCode` / behavior.
- We aim to acknowledge reports within 72 hours and coordinate a fix before advisory publication.

## Security Boundaries & Known Isolation Limitations (`v0.1.0`)

1. **Subprocess isolation limitations (`ModelAuditAdapter`):**
   - `ModelAuditAdapter` executes `python -E -s -m modelaudit scan ...` in a child process over a staged read-only copy of the already verified snapshot, using a minimal non-secret environment allowlist (`PYTHONNOUSERSITE=1`, `PROMPTFOO_DISABLE_TELEMETRY=1`, `NO_ANALYTICS=1`, `DO_NOT_TRACK=1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`), configurable timeouts (`30s` default), and incremental stdout/stderr stream caps (`4 MiB` default).
   - **OS confinement is NOT enforced by ModelTrust:** ModelTrust does not configure Linux seccomp-bpf, user/mount/network namespaces, cgroups memory limits, or Windows Job Objects around child scanner processes. Host-level process isolation (e.g., containers, unprivileged service accounts, `ulimit` / cgroups) must be enforced by the deployment environment when scanning untrusted artifacts.
   - Parent-process `tracemalloc` limits apply to ModelTrust snapshots (`ArtifactLimits`, `LoaderRestrictions.max_snapshot_bytes`), not child `modelaudit` RSS.
2. **Disabled Sigstore OIDC verification in `v0.1.0`:**
   - OpenSSF `model_signing` integration is restricted to verified **ECDSA publisher keys** (`key_id` + `publisher_id`). Sigstore OIDC verification (`use_sigstore_verifier` / `--sigstore-trust-config`) fails closed with `ERR_INTEGRATION_UNAVAILABLE` until offline Fulcio/Rekor test fixtures are verified in CI.
3. **Filesystem & Platform Assumptions:**
   - All artifact manifests and configuration/receipt/key reads reject ancestor and leaf symlinks/NTFS junctions/reparse points via `lstat` + `O_NOFOLLOW`.
   - POSIX key handling enforces `0o600` mode bits; Windows relies on user-scoped NTFS ACLs.
4. **Explicit Out-of-Scope Threats:**
   - Applications that load model files outside `modeltrust.loader` / `modeltrust load`.
   - Compromised host OS kernels, root/Administrator accounts, or post-verification memory corruption.
   - Behavioral or training-time weight backdoors inside structurally valid SafeTensors tensors.
