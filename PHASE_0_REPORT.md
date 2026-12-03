# ModelTrust — Phase 0: Feasibility & Differentiation Report

> **Date:** 2026-12-03 | **Target Environment:** Windows 11, Ubuntu 24.04 WSL2, rootless Docker, Python, 16 GB RAM, MX550 (2 GB VRAM)

---

## 1. Source-Backed Competitor Matrix

| Tool / Spec | Primary Role | Formats / Runtime Scope | Signing & Provenance | Admission / Runtime Binding | Key Verified Limitations & Evidence |
|---|---|---|---|---|---|
| **[Promptfoo ModelAudit](https://github.com/promptfoo/modelaudit)** (MIT, Python + Rust) | Static multi-format scanner | 40+ formats (Pickle, PyTorch, SafeTensors, ONNX, TF, Keras, GGUF, Flax, archives/configs); JSON/SARIF/SBOM | None | None (CI exit codes only) | Sharded detector only globs parent dir ([`#1504`](https://github.com/promptfoo/modelaudit/issues/1504)); SafeTensors shard pin bug on macOS ARM64 ([`#2098`](https://github.com/promptfoo/modelaudit/issues/2098)); Windows `fstat`/`stat` `st_ctime_ns` mismatch false-fails GGUF ([`#1932`](https://github.com/promptfoo/modelaudit/issues/1932)); remote SafeTensors `tensor_name_count` budget fail-closed ([`#1823`](https://github.com/promptfoo/modelaudit/issues/1823)). |
| **[Protect AI ModelScan](https://github.com/protectai/modelscan)** (Apache-2.0, Python) | Static serialization scanner | Pickle, PyTorch, Keras/H5, TF SavedModel | None | None | Wrong-extension pickle renamed to `.keras`/`.h5` scans with `total_issues: 0` ([`#388`](https://github.com/protectai/modelscan/issues/388)); extensionless ZIP entries bypass scan ([`#384`](https://github.com/protectai/modelscan/issues/384)); `STACK_GLOBAL` `range(1, n)` off-by-one skips `ops[0]` and passes live `os.system` ([`#382`](https://github.com/protectai/modelscan/issues/382)); 45 stdlib callables missed ([`#380`](https://github.com/protectai/modelscan/issues/380)). |
| **[Trail of Bits Fickling](https://github.com/trailofbits/fickling)** (LGPL-3.0, Python) | Pickle decompiler, AST analyzer & rewriter | Pickle & PyTorch polyglots only | None | `fickling.load` / context manager (no policy/signing) | `is_likely_safe()` stops at first `STOP` opcode while `fickling.loader` uses `StackedPickle.load()` ([`#346`](https://github.com/trailofbits/fickling/issues/346)); out-of-order context exits re-enable unsafe unpickling ([`#361`](https://github.com/trailofbits/fickling/issues/361)); shallow-copied allowlist ([`#355`](https://github.com/trailofbits/fickling/issues/355)); stdlib check tied to scanner Python version ([`#311`](https://github.com/trailofbits/fickling/issues/311)). |
| **[PickleScan](https://github.com/mmaitre314/picklescan)** (MIT, Python) | Static pickle opcode scanner | Pickle, ZIP, URL, HF Hub | None | None | Default denylist misses 34 stdlib callables unless `--strict` ([`#79`](https://github.com/mmaitre314/picklescan/issues/79)); blocklist remains bypassable via `importlib` / attribute chains ([`#66`](https://github.com/mmaitre314/picklescan/issues/66)); historical bad-CRC ZIP bypass (`CVE-2025-10156`). |
| **[OpenSSF Model Signing / Sigstore](https://github.com/sigstore/model-transparency)** + **[Spec](https://github.com/ossf/model-signing-spec)** | Cryptographic model signing & verification | Directory/file/shard hashing into in-toto DSSE + Sigstore bundle | Fulcio/Rekor OIDC, PKI, bare keys | None (delegated to operators) | `ignore_unsigned_files=True` breaks shard signatures `path:start:end` and `str` paths ([`#692`](https://github.com/sigstore/model-transparency/issues/692)); `hashing.Config.hash()` ignores `allow_symlinks` ([`#688`](https://github.com/sigstore/model-transparency/issues/688)); verifier overrides bundle `allow_symlinks` & lacks cycle/root-escape checks ([`#666`](https://github.com/sigstore/model-transparency/issues/666)); runtime bundle placement unresolved ([`#659`](https://github.com/sigstore/model-transparency/issues/659)). |
| **[Sigstore Model Validation Operator](https://github.com/sigstore/model-validation-operator)** (Go, K8s PoC) | K8s mutating webhook + init/sidecar verifier | Mounted model path in K8s Pod | Calls `model-transparency-go` | Mutating pod webhook + periodic sidecar | Pod annotations (`ignore-unsigned-files`, `allow-symlinks`) override `ModelValidation` CR policy ([`#170`](https://github.com/sigstore/model-validation-operator/issues/170)); no `--trust_config` for custom Sigstore stacks ([`#65`](https://github.com/sigstore/model-validation-operator/issues/65)); single CR per namespace, no path auto-discovery ([README](https://github.com/sigstore/model-validation-operator/blob/main/README.md)). |
| **[Layerfault](https://github.com/izm1chael/layerfault)** (`1.0.0-rc.1`, Rust) | Offline local admission & sandboxed behavioral CLI | GGUF, Safetensors, Ollama, LM Studio, llama.cpp, local HF cache | Ed25519 trust store + external `cosign` CLI | Stages CLI binaries (`llama-cli`/`ollama`); Linux `bwrap` sandbox | Records `policy_sha256`, `trust_store_sha256`, and `created_unix` in [`EvidencePayload`](https://github.com/izm1chael/layerfault/blob/main/src/evidence/mod.rs), **but `verify_for_execution_context()` ([`gate.rs`](https://github.com/izm1chael/layerfault/blob/main/src/admission/gate.rs)) never checks any of those three fields**; no K8s/API control plane; no Python (`torch`/`transformers`/`onnxruntime`) loader binding; active sandbox is Linux-only. |
| **[Purser](https://github.com/purser-io/purser)** (`v0.3.0`, Apache-2.0, Python) | Model supply-chain control plane & K8s webhook | ~35 formats (magic-byte), HF signal plugins, OSV loader-CVEs | Ed25519 manifest + offline Sigstore | K8s `ValidatingAdmissionWebhook` (`purser.io/models` annotation) | Webhook trusts pod annotations with zero check on mounted/loaded bytes ([`admission.py`](https://github.com/purser-io/purser/blob/main/src/purser/admission.py)); [`approvals.py`](https://github.com/purser-io/purser/blob/main/src/purser/core/approvals.py) stores flat per-file SHA-256 lines and discards policy/timestamp metadata on read, so **policy changes, intel updates, or key revocations never invalidate prior approvals**; ConfigMap `PATCH` lacks `resourceVersion` CAS; `update-intel` feed is unsigned ([`ROADMAP.md`](https://github.com/purser-io/purser/blob/main/ROADMAP.md)). |
| **Guardrails & Standards ([OWASP LLM03:2025](https://genai.owasp.org/llmrisk/llm032025-supply-chain/), [OWASP AI Exchange](https://owaspai.org/), [CoSAI WS1](https://github.com/cosai-oasis/ws1-supply-chain/blob/main/whitepapers/aimm-artifact-integrity-maturity-model.md))** | Threat taxonomies & maturity guidance | Conceptual/governance + MBOM/AIBOM; [`Comcast/ProjectGuardRail`](https://github.com/Comcast/ProjectGuardRail) | CoSAI *Signing ML Artifacts* & *AIMM* L1–L3 | Specifies admission gating & claim reconciliation | No canonical tool named "AI Model Supply Chain Guardrails" exists; [CoSAI AIMM §5.3](https://github.com/cosai-oasis/ws1-supply-chain/blob/main/whitepapers/aimm-artifact-integrity-maturity-model.md) explicitly notes automated Level-3 policy enforcement remains aspirational and policies themselves are a weak link. |

---

## 2. Confirmed Engineering Gaps

1. **Artifact Admission & Deployment-Time Integrity**
   - Static scanners (`ModelAudit`, `ModelScan`, `Fickling`, `PickleScan`) emit scan reports with zero admission enforcement.
   - `Purser`'s K8s webhook checks only pod annotations (`purser.io/models`) against an approved SHA-256 text list ([`admission.py`](https://github.com/purser-io/purser/blob/main/src/purser/admission.py)); nothing binds the annotation to the actual model files downloaded or mounted by the workload.
   - `sigstore/model-validation-operator` lets pod-level annotations (`ignore-unsigned-files`, `allow-symlinks`) override cluster CR policy ([`#170`](https://github.com/sigstore/model-validation-operator/issues/170)), enabling workload authors to weaken admission checks.

2. **Evidence Freshness & Invalidation**
   - Neither `Purser` nor `Layerfault` enforces TTL/expiration or feed-freshness invalidation on admission approvals.
   - `Purser` writes timestamps only in `# comment` notes (`approvals.py`), which `load_approved_digests()` discards (`admission.py`), and `purser update-intel` loader-CVE feeds are unsigned and never invalidate prior `PASS` digests ([`ROADMAP.md`](https://github.com/purser-io/purser/blob/main/ROADMAP.md)).
   - `Layerfault` stamps `created_unix` in `EvidencePayload` ([`evidence/mod.rs`](https://github.com/izm1chael/layerfault/blob/main/src/evidence/mod.rs)) but never validates age/TTL in `verify_for_execution_context()` ([`gate.rs`](https://github.com/izm1chael/layerfault/blob/main/src/admission/gate.rs)).

3. **Policy Changes & Approval Revocation**
   - In `Purser`, tightening `policy.yaml` (e.g., banning pickle, blocking a publisher, adding a denylist hash) or revoking an Ed25519 trust-store key **does not invalidate** previously approved digests in the ConfigMap/file store, and `ConfigMapApprovals.apply()` updates without `resourceVersion` CAS ([`approvals.py`](https://github.com/purser-io/purser/blob/main/src/purser/core/approvals.py)).
   - In `Layerfault`, `EvidencePayload` computes `policy_sha256` and `trust_store_sha256` ([`evidence/mod.rs`](https://github.com/izm1chael/layerfault/blob/main/src/evidence/mod.rs)), yet `verify_for_execution_context()` ([`gate.rs`](https://github.com/izm1chael/layerfault/blob/main/src/admission/gate.rs)) checks `ruleset_sha256` (built-in scanner rules) while **omitting `policy_sha256` and `trust_store_sha256` verification**. Changing the operator's `policy.json` or trust store therefore does not invalidate an existing signed `ALLOW` receipt.

4. **Verification-to-Loading Consistency**
   - Parser/loader mismatches repeatedly defeat static scanners: `PickleScan` bad-CRC ZIPs (`CVE-2025-10156`), `ModelScan` extension routing & `STACK_GLOBAL` off-by-one ([`#382`](https://github.com/protectai/modelscan/issues/382), [`#384`](https://github.com/protectai/modelscan/issues/384), [`#388`](https://github.com/protectai/modelscan/issues/388)), `Fickling` `is_likely_safe()` vs `StackedPickle.load()` ([`#346`](https://github.com/trailofbits/fickling/issues/346)) and Python-version mismatch ([`#311`](https://github.com/trailofbits/fickling/issues/311)), and `ModelAudit` Windows `st_ctime_ns` mismatch ([`#1932`](https://github.com/promptfoo/modelaudit/issues/1932)).
   - For **Python ML runtimes** (`torch.load`, `safetensors`, `transformers`, `onnxruntime`), no lightweight open-source gate binds the *verified* package manifest and required loader flags (`weights_only=True`, `trust_remote_code=False`, `local_files_only=True`, path-confined ONNX `external_data`) directly to the Python load call.

5. **Multi-File Model Artifact Integrity**
   - Real models are multi-file packages (`config.json`, `tokenizer.json`, `chat_template`, `model.safetensors.index.json` + shards, `auto_map` `.py` files, ONNX external tensors, LoRA adapters).
   - `Purser` approves per-file SHA-256s in a flat set (`{fr.sha256 for fr in report.files}` in `approvals.py`), not an atomic package-root digest.
   - `ModelAudit` had multi-directory shard coverage false positives ([`#1504`](https://github.com/promptfoo/modelaudit/issues/1504)) and macOS shard-pin failures ([`#2098`](https://github.com/promptfoo/modelaudit/issues/2098)).
   - `sigstore/model-transparency` breaks shard verification when `ignore_unsigned_files=True` ([`#692`](https://github.com/sigstore/model-transparency/issues/692)) and has unresolved symlink policy enforcement issues ([`#666`](https://github.com/sigstore/model-transparency/issues/666), [`#688`](https://github.com/sigstore/model-transparency/issues/688)).

6. **Admission-Policy Correctness & Reproducible Testing**
   - [CoSAI AIMM §5.3](https://github.com/cosai-oasis/ws1-supply-chain/blob/main/whitepapers/aimm-artifact-integrity-maturity-model.md) flags that admission gates fail silently when policies are permissive, mis-scoped, or overridable (as in `model-validation-operator#170`).
   - Existing suites (`Purser` `benchmarks/`, `ModelAudit` comparisons, `Layerfault` `certify`) test scanner detection/FPR, **not** admission-policy invariants (precedence, policy-change invalidation, revocation, TTL expiry, loader-flag enforcement, and multi-file TOCTOU).

---

## 3. Best Project Direction

Three differentiated directions were evaluated against the user's constraints (Python, Windows 11 + WSL2 Ubuntu 24.04, rootless Docker, 16 GB RAM, no large model downloads or GPU dependency, reuse existing scanners/signers):

| Criterion | Direction A: **Policy-Bound Signed Receipts & Verified Python Loader Gate** | Direction B: **Adversarial Admission-Policy & Loader Conformance Suite** | Direction C: **Kubernetes / OCI Model Admission Reconciler** |
|---|---|---|---|
| **Real-world usefulness** | **High** — protects Python AI services (`transformers`, `torch`, `safetensors`, `onnxruntime`) with zero K8s overhead | **Medium** — valuable to security teams/maintainers, not an inline runtime defense | **Medium-High** — enterprise K8s only |
| **Competitor overlap** | **Very Low** — fills exact gaps left by ModelAudit/Purser (flat unversioned approvals) & Layerfault (local GGUF/Ollama Rust CLI) | **Moderate** — overlaps with `Purser` `evasion.py`, `Layerfault` `certify`, `ModelAudit` comparisons | **High** — `Purser` Helm/webhook + `model-validation-operator` + `k8s-aibom` already compete here |
| **Technical depth** | **High** — canonical multi-file manifest, DSSE/in-toto receipt binding (`package` + `policy` + `trust_root` + `scanner/intel` + `TTL` + `loader_constraints`), fail-closed invalidation & Python verified-load shim | **Medium-High** — property-based policy mutation & parser-vs-loader differential harness | **High**, but mostly K8s/controller boilerplate |
| **Feasibility (16 GB, Win11+WSL2, Python)** | **Very High** — pure Python + `model_signing` + `modelaudit`/`picklescan`/`fickling` + synthetic `<10 MB` fixtures | **Very High** — pure Python + rootless Docker | **Low-Medium** — heavy `kind`/cert-manager/OCI stack on 16 GB laptop |
| **Testability** | **Excellent** — deterministic offline tests for tampering, policy edits, revocations, TTL expiry, TOCTOU swaps | **Excellent** — inherently a test harness | **Slower** — requires cluster lifecycle |
| **Portfolio value** | **Very High** — operationalizes CoSAI AIMM Level 3 for Python runtimes and fixes documented Purser/Layerfault/OMS flaws | **Medium-High** — strong security-research artifact, weaker standalone product | **Medium** — looks like another K8s webhook |

**Selected Direction: Direction A — *ModelTrust Gate*: Policy-Bound Signed Admission Receipts & Verified Python Loader Gate** (incorporating a compact **Admission-Policy & Invalidation Conformance Suite** from Direction B as its built-in verification harness).

---

## 4. Threat Model

- **Assets:** Integrity of the Python host/inference worker, model-loading pipeline (`torch`, `safetensors`, `transformers`, `onnxruntime`), admission policy/trust-root state, and signed admission receipts.
- **Trust Boundaries:**
  1. *Untrusted Model Package → Verification Pipeline:* Model weights, configs, tokenizers, archives, and ONNX external-data references are treated as hostile input; scanning uses existing static tools (`modelaudit` / `picklescan` / `fickling`) without executing or unpickling payloads.
  2. *CI / Admission Authority → Runtime Loader:* Receipts are signed DSSE/in-toto statements; the runtime loader verifies signature, trust root, revocation list, policy digest, scanner/intel digest, TTL, and live package digest before loading.
  3. *Verified Staging/FS → Python Loader:* Prevents check-to-load TOCTOU, symlink escapes, and unsafe loader options (`trust_remote_code=True`, `weights_only=False`, remote Hub fallback).
- **Attacker Capabilities:**
  - Tampering with one shard, `config.json`, `tokenizer_config.json`/`chat_template`, or ONNX `external_data` path after CI scan (multi-file / TOCTOU attack).
  - Replaying an older `ALLOW` receipt after `policy.yaml` tightened, a signing key was revoked, or a new loader-CVE advisory invalidated the runtime/format.
  - Crafting symlink escapes, extension-mismatched pickles, or pod/workload metadata overrides attempting to relax verification flags.
- **Explicit Non-Goals:**
  - Detecting learned weight-space backdoors/trojans/poisoning (requires dynamic behavioral/eval tooling).
  - Inventing a new static opcode/format scanner (ModelTrust orchestrates existing scanners) or replacing Kubernetes cluster governance (`Purser`/Kyverno).
  - Running live malware or large GPU-bound models.

---

## 5. Minimal Architecture

```text
  [Model Package Dir] ──(1. Canonicalize)──► Package Manifest (sorted POSIX paths + SHA-256 + sizes; reject symlinks/escapes)
           │                                          │
           ▼                                          ▼
  [Existing Scanners] ──(2. Static Signals)──► [Policy & Claim Reconciler] ◄── policy.yaml + trust_root + revocation_db + intel_digest
   (modelaudit /                                      │
    picklescan /                                      ▼ (if PASS)
    fickling +                               (3. Issue Signed DSSE Receipt)
    model_signing)                            binds: package_root_sha256, policy_sha256, trust_root_sha256,
                                                     scanner_contract_sha256, revocation_epoch, expires_at,
                                                     loader_constraints (weights_only, trust_remote_code=false, ...)
                                                      │
                                                      ▼
  [Python App] ──► modeltrust.load_*() ──(4. Admission Gate + Safe Staging / Pinning)──► safetensors / torch / transformers / ort
                     • Re-verifies receipt sig, trust root, revocation_epoch, policy_sha256, TTL
                     • Re-hashes/pins package under O_NOFOLLOW + enforces loader_constraints (fail-closed)
```

1. **Canonical Multi-File Package Resolver:** Walks model directory deterministically without following symlinks (`O_NOFOLLOW` / `lstat`), validates HuggingFace shard indices (`*.index.json`) and ONNX `external_data` relative paths stay inside package root, and computes an immutable `package_root_sha256` (compatible with OpenSSF `model_signing` ResourceDescriptors).
2. **Adapter-Based Signal & Provenance Collector:** Shells/imports existing tools (`model_signing` for OMS/Sigstore verification, `modelaudit` / `picklescan` / `fickling` for static scan signals) and normalizes outputs into a typed claim set (tracking coverage gaps/errors as fail-closed).
3. **Policy-Bound Receipt Issuer & Invalidation Engine:** Evaluates declarative `policy.yaml` (no workload-annotation overrides allowed) and signs an in-toto/DSSE `ModelTrustAdmissionReceipt` (Ed25519 or Sigstore) binding `package_root_sha256`, canonical `policy_sha256`, `trust_root_sha256`, `scanner_contract_sha256`, `revocation_epoch`, `expires_at`, and `loader_constraints`.
4. **Verified Python Loader Gate (`modeltrust.gate`):** Drop-in Python context manager / loader wrappers (`load_safetensors`, `load_torch`, `load_transformers`, `load_onnx`) that fail closed unless the receipt is valid against **live** policy, trust root, revocation state, clock (`now < expires_at`), and pinned/staged package bytes, and injects safe loader arguments (`weights_only=True`, `trust_remote_code=False`, `local_files_only=True`).

---

## 6. MVP Acceptance Criteria

1. **Multi-File & Symlink Integrity:** Tampering with any shard, `config.json`, `tokenizer_config.json`, adding an unsigned extra file, or introducing an out-of-root symlink / ONNX `external_data` traversal causes `package_root_sha256` verification and `modeltrust.gate` to fail closed with a specific machine-readable reason.
2. **Immediate Policy & Revocation Invalidation:** Editing `policy.yaml` (e.g., disallowing `pickle` or raising min-severity), bumping `revocation_epoch` / revoking a signer key, updating the intel/scanner digest, or advancing past `expires_at` immediately rejects previously issued receipts (`POLICY_DRIFT`, `KEY_REVOKED`, `INTEL_DRIFT`, `RECEIPT_EXPIRED`) without needing to delete files.
3. **Verification-to-Loading Consistency:** `modeltrust.gate` enforces `weights_only=True`, `trust_remote_code=False`, `local_files_only=True` (unless explicitly policy-permitted) and reads only from verified/staged descriptors or `O_NOFOLLOW`-verified immutable paths; a simulated TOCTOU file swap between check and load is detected and blocked.
4. **Scanner & Signer Reuse:** Integrates `model_signing` (OMS) and at least two existing static scanners (`modelaudit` + `fickling`/`picklescan`) via clean adapters—zero custom pickle VM or crypto primitive reimplementation.
5. **Reproducible Policy-Conformance & Evasion Suite:** `pytest` + rootless Docker test suite runs completely offline in `< 60s` on 16 GB RAM / CPU-only using synthetic `< 5 MB` fixtures (SafeTensors shards, inert pickle polyglots, ONNX external-data fixtures, HF config/chat-template fixtures), achieving 100% deterministic pass/fail across positive, negative, and invalidation test cases.

---

## 7. Compact Implementation Roadmap

| Phase | Scope | Key Deliverables |
|---|---|---|
| **Phase 1: Canonical Manifest & Receipt Contract** | Package walker (`O_NOFOLLOW`, shard/ONNX path confinement), canonical `policy.yaml` hashing, DSSE receipt schema & Ed25519/Sigstore signing/verification | `manifest.py`, `policy.py`, `receipt.py` + unit tests for symlink escape & multi-file tampering |
| **Phase 2: Scanner & OMS Adapters** | Thin adapters for `model_signing`, `modelaudit`, `fickling`/`picklescan`; fail-closed coverage/error aggregation & claim reconciliation | `adapters/` + offline tests on synthetic inert fixtures |
| **Phase 3: Invalidation Engine & Python Loader Gate** | Live state checker (`policy_sha256`, `trust_root_sha256`, `revocation_epoch`, `expires_at`), read-only staging / pinned load wrappers (`safetensors`, `torch`, `transformers`, `onnxruntime`) | `gate.py`, `loaders/` + TOCTOU swap & policy-drift tests |
| **Phase 4: CLI & Conformance Test Harness** | `modeltrust admit / verify / revoke / policy-diff / conformance` CLI, SARIF/JSON audit output, rootless Docker reproducible test runner | `cli.py`, `tests/conformance/`, `Dockerfile` |

---

## 8. Verdict: **GO**

Proceed with **Direction A (*ModelTrust Gate*)**. Competitor inspection confirms a clear, uncrowded engineering niche: existing scanners stop at static files, OpenSSF `model_signing` leaves policy/freshness/runtime binding out of scope, `Purser` stops at K8s pod annotations with unversioned flat file digests, and `Layerfault` focuses on local Rust/Ollama/GGUF CLIs while omitting `policy_sha256`, `trust_store_sha256`, and `created_unix` validation in its execution gate. Building a lightweight, Python-native, policy-bound receipt & verified-loader gate directly operationalizes CoSAI AIMM Level 3, avoids reinventing scanners or crypto, and is fully feasible and testable offline within the target hardware envelope.
