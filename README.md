# ModelTrust Gate (`v0.1.1`)

**Policy-bound signed admission receipts, real scanner/provenance integrations, and a verified Python loader gate for SafeTensors model artifacts.**

ModelTrust closes the security gap between offline scanning/signing and Python runtime loading:

1. **Deterministic multi-file manifests (`modeltrust.manifest`):** SHA-256 file inventory under strict path-safety, `O_NOFOLLOW`/reparse-point/ancestor-symlink rejection, SafeTensors shard-index verification, and bounded count/byte/per-file budgets.
2. **Versioned policy & operator trust state (`modeltrust.policy`, `modeltrust.trust`):** Canonical SHA-256 digests over policy, trust store, and monotonic revocation state, enforcing disjoint key roles across **receipt issuers** (Ed25519), **publishers** (Ed25519 / ECDSA), and **authenticated scanners** (Ed25519).
3. **Real security integrations (`modeltrust.evidence`):**
   - **Built-in SafeTensors static inspector** (`BuiltinSafeTensorsScanner`) and **Ed25519 publisher verifier** (`Ed25519PublisherVerifier`, enforcing `[not_before, not_after)` on `signed_at` and verifying SafeTensors headers including zero-tensor trailing-byte rejection, nested JSON remote-code keys, shard indexes, and Jinja2 SSTI patterns in `chat_template`).
   - **Promptfoo ModelAudit** (`ModelAuditAdapter`, optional extra `modelaudit`): runs `python -E -s -m modelaudit scan ... --format json --quiet --no-triage --strict --no-cache` offline with a scrubbed non-secret environment, timeout, and incremental output caps over a read-only copy of the exact verified snapshot.
   - **OpenSSF Model Signing** (`OpenSSFModelSigningAdapter`, optional extra `signing`): verifies ECDSA DSSE/in-toto bundles over staged verified snapshot and signature bytes, enforcing `set_ignore_unsigned_files(False)`, rejecting `allow_symlinks=true` and non-empty `serialization.ignore_paths` bundles, and validating full manifest file/shard coverage. *(Sigstore OIDC verification is disabled fail-closed in `v0.1.0` pending offline CI fixtures.)*
   - **Fail-closed guarantees:** Unsigned caller-supplied scanner JSON is rejected (`ERR_EVIDENCE_FORGED`), mock/deferred evidence is unconditionally rejected (`ERR_EVIDENCE_UNTRUSTED_MOCK`), and unavailable integrations fail closed (`ERR_INTEGRATION_UNAVAILABLE`).
4. **Policy-bound Ed25519 receipts & verified SafeTensors NumPy loader (`modeltrust.receipt`, `modeltrust.admission`, `modeltrust.loader`):** Revalidates receipts against live policy and trust state, captures immutable in-memory byte snapshots once without reopening mutable paths, and parses all shards atomically before returning tensors.

> **Scope & isolation notice:** ModelTrust supports **RAM-resident SafeTensors artifacts only**, disables **Sigstore OIDC verification** in `v0.1.0` (ECDSA only), does **not** protect applications that bypass `modeltrust.loader` / `modeltrust load`, cannot defend against compromised host administrators or OS kernels, provides **no OS-level sandbox isolation guarantee** around child scanner processes (relying on host containers/`ulimit`/cgroups), does **not** inspect training-time backdoors inside valid tensors, and carries **no external security certification**. See [SECURITY.md](SECURITY.md) and [THREAT_MODEL.md](THREAT_MODEL.md).

---

## Installation & Quickstart

```bash
# Minimal core (SafeTensors NumPy loader + built-in static verifier + Ed25519)
pip install modeltrust
# Or from source with uv:
uv sync --locked

# With optional Promptfoo ModelAudit + OpenSSF Model Signing integrations
pip install "modeltrust[integrations]"
# Or from source:
uv sync --locked --extra integrations
```

Generate a fresh synthetic SafeTensors demonstration bundle (with a strict 30-day receipt TTL and **zero** private keys persisted) and verify/load it:

```bash
uv run --no-sync python examples/generate_demo.py --out-dir examples/demo

uv run --no-sync modeltrust verify-receipt \
  --receipt examples/demo/control_plane/receipt.json \
  --manifest examples/demo/control_plane/manifest.json \
  --policy examples/demo/control_plane/policy.yaml \
  --trust-state examples/demo/control_plane/trust_state.yaml

uv run --no-sync modeltrust load examples/demo/model_package \
  --manifest examples/demo/control_plane/manifest.json \
  --receipt examples/demo/control_plane/receipt.json \
  --policy examples/demo/control_plane/policy.yaml \
  --trust-state examples/demo/control_plane/trust_state.yaml
```

### Python Verified Loader Example

```python
from pathlib import Path
from modeltrust import (
    load_manifest,
    load_policy,
    load_receipt,
    load_trust_state,
    load_verified_safetensors_numpy,
)

base = Path("examples/demo/control_plane")
loaded = load_verified_safetensors_numpy(
    artifact_dir=Path("examples/demo/model_package"),
    manifest=load_manifest(base / "manifest.json"),
    receipt=load_receipt(base / "receipt.json"),
    policy=load_policy(base / "policy.yaml"),
    trust_state=load_trust_state(base / "trust_state.yaml"),
)
tensors = loaded.merged_tensors()
```

---

## CLI Commands & Exit Codes

| Command | Purpose |
|---|---|
| `modeltrust keygen` | Generate non-overwriting Ed25519 (`issuer`/`publisher`/`scanner`) or ECDSA (`publisher`) keypairs (`0o600` POSIX mode) |
| `modeltrust manifest <dir>` | Build deterministic multi-file SafeTensors manifest JSON |
| `modeltrust scan <dir> --manifest <m>` | Run `--scanner builtin` or `--scanner modelaudit` over verified snapshot |
| `modeltrust admit <dir> ...` | Run trusted scanners / verify `--signed-evidence`, verify `--publisher-sig` or `--oms-sig`, and issue signed receipt |
| `modeltrust verify-receipt ...` | Revalidate receipt against live policy, trust state, and revocations |
| `modeltrust load <dir> ...` | Revalidate, snapshot verified bytes, and load via `safetensors.numpy.load` |

**Documented exit codes** (`modeltrust.errors.ExitCode`): `0` `OK`, `2` `DENIED`, `3` `INTEGRITY_ERROR`, `4` `INPUT_OR_PATH_ERROR`, `5` `INTERNAL_ERROR`.

---

## Documentation

- [SECURITY.md](SECURITY.md) — Vulnerability disclosure & subprocess isolation boundaries
- [THREAT_MODEL.md](THREAT_MODEL.md) — Trust boundaries, verified controls, and non-goals
- [CHANGELOG.md](CHANGELOG.md) — Release notes (`v0.1.1`)
- [CONTRIBUTING.md](CONTRIBUTING.md) — Development setup, non-skipping integration policy, and security checks
- [ROADMAP.md](ROADMAP.md) — Deferred post-`v0.1.0` capabilities
- [LICENSE](LICENSE) — Apache License 2.0
