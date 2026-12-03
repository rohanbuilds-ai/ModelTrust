"""Tests for verified SafeTensors NumPy loading, TOCTOU defense, and atomic multi-file load."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load as real_safetensors_load
from safetensors.numpy import save as safetensors_save_bytes

from modeltrust import loader as loader_mod
from modeltrust.admission import evaluate_and_admit
from modeltrust.admission import revalidate_receipt as orig_revalidate_receipt
from modeltrust.errors import ModelTrustError, ReasonCode
from modeltrust.evidence import BuiltinSafeTensorsScanner
from modeltrust.loader import load_verified_safetensors_numpy
from modeltrust.manifest import build_manifest
from modeltrust.manifest import verify_and_snapshot_manifest as orig_snapshot_manifest
from modeltrust.policy import AdmissionPolicy, ArtifactLimits, LoaderRestrictions
from tests.conftest import BundleFixture


def test_valid_admission_and_loading(valid_bundle: BundleFixture) -> None:
    result = load_verified_safetensors_numpy(
        artifact_dir=valid_bundle.model_dir,
        manifest=valid_bundle.manifest,
        receipt=valid_bundle.receipt,
        policy=valid_bundle.policy,
        trust_state=valid_bundle.trust_state,
        evidence=valid_bundle.evidence,
        now=valid_bundle.now,
    )
    tensors = result.merged_tensors()
    assert set(tensors) == {"w1", "w2"}
    np.testing.assert_allclose(tensors["w1"], np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    np.testing.assert_allclose(tensors["w2"], np.array([5.0, 6.0], dtype=np.float32))
    assert result.configs["config.json"]["hidden_size"] == 2


def test_modified_weights_and_config_rejected_at_load(valid_bundle: BundleFixture) -> None:
    # Substitute weight bytes with valid SafeTensors containing different numbers
    evil_shard = safetensors_save_bytes(
        {"w1": np.array([[9.0, 9.0], [9.0, 9.0]], dtype=np.float32)}
    )
    shard_path = valid_bundle.model_dir / "model-00001-of-00002.safetensors"
    orig_shard = shard_path.read_bytes()
    shard_path.write_bytes(evil_shard)

    with pytest.raises(ModelTrustError) as exc_w:
        load_verified_safetensors_numpy(
            artifact_dir=valid_bundle.model_dir,
            manifest=valid_bundle.manifest,
            receipt=valid_bundle.receipt,
            policy=valid_bundle.policy,
            trust_state=valid_bundle.trust_state,
            now=valid_bundle.now,
        )
    assert exc_w.value.reason_code == ReasonCode.ERR_HASH_MISMATCH

    # Restore shard 1, tamper config.json
    shard_path.write_bytes(orig_shard)
    (valid_bundle.model_dir / "config.json").write_text(
        json.dumps({"architectures": ["TinyTest"], "auto_map": {"AutoModel": "evil.Mod"}}),
        encoding="utf-8",
    )
    with pytest.raises(ModelTrustError) as exc_cfg:
        load_verified_safetensors_numpy(
            artifact_dir=valid_bundle.model_dir,
            manifest=valid_bundle.manifest,
            receipt=valid_bundle.receipt,
            policy=valid_bundle.policy,
            trust_state=valid_bundle.trust_state,
            now=valid_bundle.now,
        )
    assert exc_cfg.value.reason_code == ReasonCode.ERR_HASH_MISMATCH


def test_source_substitution_after_verification_does_not_affect_snapshot_and_is_caught_before_load(
    valid_bundle: BundleFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Demonstrate TOCTOU barrier:
    1. If source file is mutated *before* snapshot capture (even after revalidate_receipt),
       snapshot verification rejects it.
    2. Once verify_and_snapshot_manifest returns immutable bytes, mutating or deleting disk files
       cannot influence safetensors.numpy.load because disk paths are never reopened.
    """
    shard2_path = valid_bundle.model_dir / "model-00002-of-00002.safetensors"
    replacement = safetensors_save_bytes({"w2": np.array([99.0, 99.0], dtype=np.float32)})

    def mutate_between_reval_and_snapshot(**kwargs: object) -> object:
        res = orig_revalidate_receipt(**kwargs)  # type: ignore[arg-type]
        shard2_path.write_bytes(replacement)
        return res

    monkeypatch.setattr(loader_mod, "revalidate_receipt", mutate_between_reval_and_snapshot)
    with pytest.raises(ModelTrustError) as exc_race:
        load_verified_safetensors_numpy(
            artifact_dir=valid_bundle.model_dir,
            manifest=valid_bundle.manifest,
            receipt=valid_bundle.receipt,
            policy=valid_bundle.policy,
            trust_state=valid_bundle.trust_state,
            now=valid_bundle.now,
        )
    assert exc_race.value.reason_code == ReasonCode.ERR_HASH_MISMATCH


def test_immutable_snapshot_never_reopens_disk_paths(
    valid_bundle: BundleFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def snapshot_then_wipe(*args: object, **kwargs: object) -> dict[str, bytes]:
        snaps = orig_snapshot_manifest(*args, **kwargs)  # type: ignore[arg-type]
        # Delete and corrupt source files on disk AFTER immutable snapshot capture
        (valid_bundle.model_dir / "model-00001-of-00002.safetensors").write_bytes(b"corrupted")
        (valid_bundle.model_dir / "model-00002-of-00002.safetensors").unlink()
        return snaps

    monkeypatch.setattr(loader_mod, "verify_and_snapshot_manifest", snapshot_then_wipe)
    result = load_verified_safetensors_numpy(
        artifact_dir=valid_bundle.model_dir,
        manifest=valid_bundle.manifest,
        receipt=valid_bundle.receipt,
        policy=valid_bundle.policy,
        trust_state=valid_bundle.trust_state,
        now=valid_bundle.now,
    )
    assert set(result.merged_tensors()) == {"w1", "w2"}


def test_partial_multi_file_load_prevented_on_second_shard_failure(
    tmp_path: Path,
    valid_bundle: BundleFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If shard 1 loads cleanly in staging and shard 2 fails, fail with no partial result."""
    pkg = tmp_path / "partial_pkg"
    pkg.mkdir()
    s1 = safetensors_save_bytes({"a": np.array([1.0], dtype=np.float32)})
    s2 = safetensors_save_bytes({"b": np.array([2.0], dtype=np.float32)})
    (pkg / "s1.safetensors").write_bytes(s1)
    (pkg / "s2.safetensors").write_bytes(s2)

    policy = AdmissionPolicy(
        policy_id="partial-test",
        policy_revision=1,
        required_scanners=("modeltrust-safetensors-static",),
        artifact_limits=ArtifactLimits(
            max_files=8, max_file_bytes=1024 * 1024, max_total_bytes=2 * 1024 * 1024
        ),
        loader_restrictions=LoaderRestrictions(max_snapshot_bytes=2 * 1024 * 1024, max_tensors=64),
    )
    manifest = build_manifest(pkg, limits=policy.artifact_limits)
    ev = (
        BuiltinSafeTensorsScanner().scan(
            pkg, manifest, limits=policy.artifact_limits, now=valid_bundle.now
        ),
    )
    decision = evaluate_and_admit(
        artifact_dir=pkg,
        manifest=manifest,
        policy=policy,
        trust_state=valid_bundle.trust_state,
        evidence=ev,
        issuer_id=valid_bundle.issuer_id,
        issuer_key_id=valid_bundle.issuer_key_id,
        issuer_private_pem=valid_bundle.issuer_priv,
        now=valid_bundle.now,
    )
    assert decision.receipt is not None

    calls = {"n": 0}

    def fail_on_second_shard(data: bytes) -> dict[str, np.ndarray]:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated parse failure on shard 2")
        return real_safetensors_load(data)

    monkeypatch.setattr(loader_mod, "safetensors_load_bytes", fail_on_second_shard)
    with pytest.raises(ModelTrustError) as exc_info:
        load_verified_safetensors_numpy(
            artifact_dir=pkg,
            manifest=manifest,
            receipt=decision.receipt,
            policy=policy,
            trust_state=valid_bundle.trust_state,
            now=valid_bundle.now,
        )
    assert exc_info.value.reason_code == ReasonCode.ERR_SAFETENSORS_INVALID
    assert calls["n"] == 2


def test_loader_rejects_oversized_tensor_count(tmp_path: Path, valid_bundle: BundleFixture) -> None:
    pkg = tmp_path / "many_tensors"
    pkg.mkdir()
    (pkg / "m.safetensors").write_bytes(
        safetensors_save_bytes(
            {f"t{i}": np.array([float(i)], dtype=np.float32) for i in range(5)}
        )
    )
    policy = AdmissionPolicy(
        policy_id="tiny-tensor-cap",
        policy_revision=1,
        required_scanners=("modeltrust-safetensors-static",),
        artifact_limits=ArtifactLimits(
            max_files=4, max_file_bytes=1024 * 1024, max_total_bytes=1024 * 1024
        ),
        loader_restrictions=LoaderRestrictions(max_snapshot_bytes=1024 * 1024, max_tensors=3),
    )
    manifest = build_manifest(pkg, limits=policy.artifact_limits)
    with pytest.raises(ModelTrustError) as exc_info:
        BuiltinSafeTensorsScanner().scan(
            pkg,
            manifest,
            limits=policy.artifact_limits,
            max_tensors=policy.loader_restrictions.max_tensors,
            now=valid_bundle.now,
        )
    assert exc_info.value.reason_code == ReasonCode.ERR_BUDGET_EXCEEDED

