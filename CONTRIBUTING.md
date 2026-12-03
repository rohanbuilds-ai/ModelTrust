# Contributing to ModelTrust

Contributions are welcome! All changes must preserve ModelTrust's **fail-closed** admission and verification guarantees.

## Development Setup

Requirements: Python `3.12` or `3.13` and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install core + optional integrations + dev tools from locked versions
uv sync --locked --extra integrations
```

## Verification Gates

Run all local checks before opening a pull request:

```bash
uv lock --check
uv run --no-sync ruff check src tests examples benchmarks
uv run --no-sync mypy src tests examples benchmarks
uv run --no-sync pytest -v
uv run --no-sync python benchmarks/run_conformance.py
```

### Real Integration Testing Policy

- Genuine integration tests in `tests/test_adapters.py` and `src/modeltrust/conformance.py` **must not be silently skipped** in CI or local full-suite runs. Always sync with `--extra integrations` when running full verification.
- Keep `MockScannerAdapter` strictly isolated to negative tests asserting that mock evidence (`source_kind="mock"`) is rejected at admission (`ERR_EVIDENCE_UNTRUSTED_MOCK`).

## Security & Hygiene Rules

1. Never use unsafe deserializers (`pickle`, `yaml.load` without `_StrictYamlLoader`, unbounded `json.loads`) or execute untrusted model code.
2. Never add `*.priv.pem`, `*.key`, credentials, or user-specific local filesystem paths to version-controlled files or `examples/demo/`.
3. Any security fix touching manifests, receipts, trust state, filesystem safety, or external adapters must include a targeted regression test asserting the expected `ReasonCode` and zero unauthorized tensor loads.
