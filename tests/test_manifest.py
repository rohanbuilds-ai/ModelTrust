"""Tests for multi-file deterministic manifests, path safety, and bounded budgets."""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save as safetensors_save_bytes

from modeltrust.errors import ModelTrustError, ReasonCode
from modeltrust.manifest import (
    build_manifest,
    validate_relative_path,
    validate_safetensors_bytes,
    verify_and_snapshot_manifest,
)
from modeltrust.policy import ArtifactLimits


def _write_min_safetensors(path: Path) -> None:
    path.write_bytes(safetensors_save_bytes({"w": np.array([1.0, 2.0], dtype=np.float32)}))


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "../evil.safetensors",
        "sub/../../evil.safetensors",
        "./model.safetensors",
        "/abs/model.safetensors",
        "C:model.safetensors",
        "sub\\model.safetensors",
        "a//b.safetensors",
        "bad\x00.safetensors",
        "CON.safetensors",
        "nul.json",
        "sub/LPT1.safetensors",
        "trailing_dot.",
        "trailing_space ",
        "e\u0301.safetensors",  # NFD non-NFC Unicode
    ],
)
def test_validate_relative_path_rejects_unsafe_paths(bad_path: str) -> None:
    with pytest.raises(ModelTrustError) as exc_info:
        validate_relative_path(bad_path)
    assert exc_info.value.reason_code in (
        ReasonCode.ERR_PATH_TRAVERSAL,
        ReasonCode.ERR_DUPLICATE_OR_AMBIGUOUS_PATH,
    )


@pytest.mark.parametrize(
    "unsafe_name",
    ["weights.pkl", "model.pt", "payload.py", "archive.zip", "model.onnx", "model.gguf", "bin.exe"],
)
def test_build_manifest_rejects_unsafe_file_types(tmp_path: Path, unsafe_name: str) -> None:
    _write_min_safetensors(tmp_path / "model.safetensors")
    (tmp_path / unsafe_name).write_bytes(b"inert")
    with pytest.raises(ModelTrustError) as exc_info:
        build_manifest(tmp_path)
    assert exc_info.value.reason_code == ReasonCode.ERR_FORMAT_DISALLOWED


def test_build_manifest_rejects_unknown_extension(tmp_path: Path) -> None:
    _write_min_safetensors(tmp_path / "model.safetensors")
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
    with pytest.raises(ModelTrustError) as exc_info:
        build_manifest(tmp_path)
    assert exc_info.value.reason_code == ReasonCode.ERR_UNSAFE_FILE_TYPE


def test_build_manifest_rejects_symlink_or_reparse_junction(tmp_path: Path) -> None:
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    _write_min_safetensors(outside_dir / "outside.safetensors")

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    _write_min_safetensors(pkg / "main.safetensors")

    # On Windows, test a real NTFS directory junction (no elevation needed).
    # On POSIX, test a real symlink.
    link_path = pkg / "linked"
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(outside_dir), str(link_path))
    else:
        os.symlink(outside_dir, link_path)

    with pytest.raises(ModelTrustError) as exc_info:
        build_manifest(pkg)
    assert exc_info.value.reason_code == ReasonCode.ERR_SYMLINK_REJECTED


def test_build_manifest_enforces_file_and_byte_budgets(tmp_path: Path) -> None:
    _write_min_safetensors(tmp_path / "a.safetensors")
    _write_min_safetensors(tmp_path / "b.safetensors")

    with pytest.raises(ModelTrustError) as exc_count:
        build_manifest(tmp_path, limits=ArtifactLimits(max_files=1))
    assert exc_count.value.reason_code == ReasonCode.ERR_BUDGET_EXCEEDED

    with pytest.raises(ModelTrustError) as exc_file:
        build_manifest(
            tmp_path,
            limits=ArtifactLimits(max_files=8, max_file_bytes=10, max_total_bytes=1000),
        )
    assert exc_file.value.reason_code == ReasonCode.ERR_BUDGET_EXCEEDED

    size_one = (tmp_path / "a.safetensors").stat().st_size
    with pytest.raises(ModelTrustError) as exc_total:
        build_manifest(
            tmp_path,
            limits=ArtifactLimits(
                max_files=8, max_file_bytes=size_one, max_total_bytes=size_one + 1
            ),
        )
    assert exc_total.value.reason_code == ReasonCode.ERR_BUDGET_EXCEEDED


def test_manifest_detects_added_removed_and_modified_files(tmp_path: Path) -> None:
    _write_min_safetensors(tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text('{"hidden_size": 2}', encoding="utf-8")
    limits = ArtifactLimits()
    manifest = build_manifest(tmp_path, limits=limits)

    # Extra unexpected file
    (tmp_path / "extra.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ModelTrustError) as exc_extra:
        verify_and_snapshot_manifest(tmp_path, manifest, limits=limits, snapshot_bytes=False)
    assert exc_extra.value.reason_code == ReasonCode.ERR_UNEXPECTED_FILE
    (tmp_path / "extra.json").unlink()

    # Modified config
    (tmp_path / "config.json").write_text('{"hidden_size": 9}', encoding="utf-8")
    with pytest.raises(ModelTrustError) as exc_mod:
        verify_and_snapshot_manifest(tmp_path, manifest, limits=limits, snapshot_bytes=False)
    assert exc_mod.value.reason_code == ReasonCode.ERR_HASH_MISMATCH

    # Missing file
    (tmp_path / "config.json").unlink()
    with pytest.raises(ModelTrustError) as exc_miss:
        verify_and_snapshot_manifest(tmp_path, manifest, limits=limits, snapshot_bytes=False)
    assert exc_miss.value.reason_code == ReasonCode.ERR_MISSING_FILE


def test_index_referencing_missing_or_traversal_weight_rejected(tmp_path: Path) -> None:
    _write_min_safetensors(tmp_path / "shard1.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "../escape.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ModelTrustError) as exc_trav:
        build_manifest(tmp_path)
    assert exc_trav.value.reason_code == ReasonCode.ERR_PATH_TRAVERSAL

    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "missing.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ModelTrustError) as exc_miss:
        build_manifest(tmp_path)
    assert exc_miss.value.reason_code == ReasonCode.ERR_MISSING_FILE


def test_safetensors_structural_validation_rejects_malformed_frames() -> None:
    with pytest.raises(ModelTrustError) as exc_short:
        validate_safetensors_bytes(b"123")
    assert exc_short.value.reason_code == ReasonCode.ERR_SAFETENSORS_INVALID

    valid = safetensors_save_bytes({"a": np.array([1.0], dtype=np.float32)})
    # Trailing extra byte not referenced in data_offsets
    with pytest.raises(ModelTrustError) as exc_trail:
        validate_safetensors_bytes(valid + b"\x00")
    assert exc_trail.value.reason_code == ReasonCode.ERR_SAFETENSORS_INVALID

    # 0-tensor SafeTensors file with empty payload is valid; trailing bytes must be rejected
    empty_hdr = b"{}"
    valid_empty = struct.pack("<Q", len(empty_hdr)) + empty_hdr
    info_empty = validate_safetensors_bytes(valid_empty, filename="empty.safetensors")
    assert info_empty.tensor_count == 0
    with pytest.raises(ModelTrustError) as exc_zero_trail:
        validate_safetensors_bytes(
            valid_empty + b"TRAILING_PAYLOAD",
            filename="empty_bad.safetensors",
        )
    assert exc_zero_trail.value.reason_code == ReasonCode.ERR_SAFETENSORS_INVALID
