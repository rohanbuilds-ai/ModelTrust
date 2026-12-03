# ModelTrust Roadmap

## `v0.1.0` (Current Release Candidate)
- Multi-file SafeTensors manifest generation and strict snapshot verification (`O_NOFOLLOW`, ancestor symlink/reparse-point rejection, shard index verification, deterministic count/byte budgets).
- Policy-bound Ed25519 admission receipts with trust-store, revocation-epoch, and anti-rollback enforcement.
- Built-in SafeTensors NumPy verified loader and static inspector.
- Real Promptfoo `modelaudit` (bounded offline subprocess) and OpenSSF `model_signing` ECDSA integrations.
- Cross-platform verification on Windows 11 (Python 3.13) and Ubuntu 24.04 Linux (Python 3.12).

## Deferred Post-`v0.1.0` Items (`v0.2.0+`)

The following capabilities are explicitly **deferred** from `v0.1.0` and tracked for future releases:

1. **Offline Sigstore OIDC Verification Fixture (`v0.2.0`):**
   - Build a deterministic local Fulcio/Rekor/OIDC trust-config test fixture so OpenSSF `model_signing`'s `use_sigstore_verifier` path can be exercised offline in CI before re-enabling keyless verification.
2. **Rootless Docker CI Target (`v0.2.0`):**
   - Add automated rootless container CI alongside native Ubuntu Linux and Windows 11 runners to verify behavior under restricted container UID mappings and read-only mounts.
3. **Large-Model Streaming / File-Backed Snapshot Support (`v0.2.0+`):**
   - Replace full in-memory shard staging with sealed temporary file descriptors (`O_TMPFILE` / unlinked or read-only locked FDs passed cleanly without reopening mutable paths) for multi-GB SafeTensors models exceeding host RAM snapshot caps.
4. **Additional Safe Model Formats (`v0.2.0+`):**
   - Evaluate tightly scoped, fail-closed readers for inspected tensor formats (e.g., audited GGUF metadata headers) once format-specific parsers and integration suites meet `v0.1.0` invariance guarantees.
5. **Stronger OS Subprocess Confinement (`v0.2.0+`):**
   - Optional Linux cgroups/rlimits/seccomp and Windows Job Object limits around child scanner invocations where supported by host privileges.
