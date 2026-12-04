"""Deterministic multi-file artifact manifests, path safety, and bounded snapshots."""

from __future__ import annotations

import hashlib
import os
import stat
import struct
import tempfile
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from modeltrust.crypto import canonical_sha256, sha256_bytes
from modeltrust.errors import ModelTrustError, ReasonCode
from modeltrust.fs_safe import (
    check_ancestors_no_symlink_or_reparse,
    check_not_symlink_or_reparse,
    load_structured_file,
    open_regular_file_nofollow,
)
from modeltrust.parsing import strict_parse_json
from modeltrust.policy import ArtifactLimits

MAX_SAFETENSORS_HEADER_BYTES = 16 * 1024 * 1024
MAX_INDEX_JSON_BYTES = 4 * 1024 * 1024
CHUNK_SIZE = 1024 * 1024

_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

_UNSAFE_MODEL_EXTENSIONS = frozenset(
    {
        ".pkl",
        ".pickle",
        ".pt",
        ".pth",
        ".bin",
        ".ckpt",
        ".joblib",
        ".dill",
        ".npy",
        ".npz",
        ".py",
        ".pyc",
        ".pyw",
        ".so",
        ".dll",
        ".pyd",
        ".exe",
        ".bat",
        ".cmd",
        ".ps1",
        ".sh",
        ".zip",
        ".tar",
        ".gz",
        ".7z",
        ".h5",
        ".hdf5",
        ".keras",
        ".onnx",
        ".gguf",
    }
)

_ALLOWED_COMPANION_NAMES = frozenset({"config.json", "model.safetensors.index.json"})
_ALLOWED_COMPANION_EXTENSIONS = frozenset({".safetensors", ".json"})

FileRole = Literal["weights", "index", "config", "metadata"]


class ManifestEntry(BaseModel):
    """Single deterministic file entry inside an artifact manifest."""

    model_config = {"frozen": True, "extra": "forbid"}

    path: str = Field(min_length=1)
    size: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    role: FileRole


class ArtifactManifest(BaseModel):
    """Deterministic inventory and canonical digest of a multi-file model artifact."""

    model_config = {"frozen": True, "extra": "forbid"}

    manifest_version: Literal["1"] = "1"
    artifact_format: Literal["safetensors"] = "safetensors"
    file_count: int = Field(ge=1)
    total_bytes: int = Field(ge=1)
    entries: tuple[ManifestEntry, ...]
    manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    def compute_digest(self) -> str:
        payload = {
            "manifest_version": self.manifest_version,
            "artifact_format": self.artifact_format,
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "entries": [e.model_dump(mode="json") for e in self.entries],
        }
        return canonical_sha256(payload)


@dataclass(frozen=True)
class SafeTensorsHeaderInfo:
    """Validated SafeTensors binary header summary."""

    header_size: int
    data_start: int
    tensor_count: int
    tensor_names: tuple[str, ...]
    metadata: dict[str, object]


def validate_safetensors_bytes(
    data: bytes,
    *,
    filename: str = "<memory>",
    max_tensors: int = 4096,
) -> SafeTensorsHeaderInfo:
    """Validate SafeTensors framing, JSON header, and exact tensor byte offsets."""
    if len(data) < 8:
        raise ModelTrustError(
            ReasonCode.ERR_SAFETENSORS_INVALID,
            f"SafeTensors file {filename!r} is shorter than 8-byte header length",
        )
    header_size = struct.unpack("<Q", data[:8])[0]
    if header_size == 0 or header_size > MAX_SAFETENSORS_HEADER_BYTES:
        raise ModelTrustError(
            ReasonCode.ERR_SAFETENSORS_INVALID,
            f"SafeTensors header length out of bounds in {filename!r}: {header_size}",
        )
    data_start = 8 + header_size
    if data_start > len(data):
        raise ModelTrustError(
            ReasonCode.ERR_SAFETENSORS_INVALID,
            f"SafeTensors header exceeds file length in {filename!r}",
        )
    try:
        header_raw = data[8:data_start].decode("utf-8")
        header = strict_parse_json(
            header_raw,
            error_code=ReasonCode.ERR_SAFETENSORS_INVALID,
            label=f"SafeTensors header {filename!r}",
        )
    except ModelTrustError:
        raise
    except Exception as exc:
        raise ModelTrustError(
            ReasonCode.ERR_SAFETENSORS_INVALID,
            f"Invalid SafeTensors header encoding in {filename!r}: {exc}",
        ) from exc

    metadata_obj = header.get("__metadata__", {})
    if metadata_obj is None:
        metadata_obj = {}
    if not isinstance(metadata_obj, dict):
        raise ModelTrustError(
            ReasonCode.ERR_SAFETENSORS_INVALID,
            f"SafeTensors __metadata__ in {filename!r} must be an object",
        )

    tensor_entries = [(k, v) for k, v in header.items() if k != "__metadata__"]
    if len(tensor_entries) > max_tensors:
        raise ModelTrustError(
            ReasonCode.ERR_BUDGET_EXCEEDED,
            f"SafeTensors tensor count {len(tensor_entries)} exceeds max_tensors {max_tensors}",
        )

    payload_len = len(data) - data_start
    spans: list[tuple[int, int]] = []
    names: list[str] = []
    for name, meta in tensor_entries:
        if not isinstance(name, str) or not isinstance(meta, dict):
            raise ModelTrustError(
                ReasonCode.ERR_SAFETENSORS_INVALID,
                f"Malformed tensor entry in {filename!r}",
            )
        offsets = meta.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not isinstance(offsets[0], int)
            or not isinstance(offsets[1], int)
        ):
            raise ModelTrustError(
                ReasonCode.ERR_SAFETENSORS_INVALID,
                f"Malformed data_offsets for tensor {name!r} in {filename!r}",
            )
        start, end = offsets
        if start < 0 or end < start or end > payload_len:
            raise ModelTrustError(
                ReasonCode.ERR_SAFETENSORS_INVALID,
                f"Out-of-bounds tensor span [{start}, {end}] for {name!r} in {filename!r}",
            )
        spans.append((start, end))
        names.append(name)

    spans.sort()
    prev_end = 0
    for start, end in spans:
        if start < prev_end:
            raise ModelTrustError(
                ReasonCode.ERR_SAFETENSORS_INVALID,
                f"Overlapping tensor data offsets in {filename!r}",
            )
        prev_end = end

    if prev_end != payload_len:
        raise ModelTrustError(
            ReasonCode.ERR_SAFETENSORS_INVALID,
            f"Trailing unreferenced bytes in SafeTensors payload {filename!r}",
        )

    return SafeTensorsHeaderInfo(
        header_size=header_size,
        data_start=data_start,
        tensor_count=len(names),
        tensor_names=tuple(sorted(names)),
        metadata=metadata_obj,
    )


def validate_relative_path(rel_posix: str) -> str:
    """Validate a canonical POSIX relative path against traversal and OS ambiguities."""
    if not rel_posix or "\x00" in rel_posix or "\\" in rel_posix:
        raise ModelTrustError(
            ReasonCode.ERR_PATH_TRAVERSAL,
            f"Illegal path characters in {rel_posix!r}",
        )
    if rel_posix.startswith("/") or (len(rel_posix) >= 2 and rel_posix[1] == ":"):
        raise ModelTrustError(
            ReasonCode.ERR_PATH_TRAVERSAL,
            f"Absolute or drive-qualified path rejected: {rel_posix!r}",
        )
    if any(ord(ch) < 32 for ch in rel_posix):
        raise ModelTrustError(
            ReasonCode.ERR_PATH_TRAVERSAL,
            f"Control characters rejected in path: {rel_posix!r}",
        )
    if unicodedata.normalize("NFC", rel_posix) != rel_posix:
        raise ModelTrustError(
            ReasonCode.ERR_DUPLICATE_OR_AMBIGUOUS_PATH,
            f"Non-NFC Unicode path rejected: {rel_posix!r}",
        )

    parts = rel_posix.split("/")
    for seg in parts:
        if seg in ("", ".", ".."):
            raise ModelTrustError(
                ReasonCode.ERR_PATH_TRAVERSAL,
                f"Traversal or empty path segment rejected: {rel_posix!r}",
            )
        if seg.endswith((" ", ".")):
            raise ModelTrustError(
                ReasonCode.ERR_DUPLICATE_OR_AMBIGUOUS_PATH,
                f"Trailing space/dot in path segment rejected: {rel_posix!r}",
            )
        stem = seg.split(".", 1)[0].upper()
        if stem in _WINDOWS_RESERVED_NAMES:
            raise ModelTrustError(
                ReasonCode.ERR_DUPLICATE_OR_AMBIGUOUS_PATH,
                f"Windows reserved filename rejected: {rel_posix!r}",
            )
    return rel_posix


def _classify_role(rel_posix: str) -> FileRole:
    lower = rel_posix.lower()
    suffix = Path(lower).suffix
    if suffix in _UNSAFE_MODEL_EXTENSIONS:
        raise ModelTrustError(
            ReasonCode.ERR_FORMAT_DISALLOWED,
            f"Disallowed or unsafe model file extension {suffix!r}: {rel_posix}",
            details={"path": rel_posix, "extension": suffix},
        )
    if suffix not in _ALLOWED_COMPANION_EXTENSIONS:
        raise ModelTrustError(
            ReasonCode.ERR_UNSAFE_FILE_TYPE,
            f"Unsupported file extension {suffix!r}: {rel_posix}",
            details={"path": rel_posix, "extension": suffix},
        )
    if suffix == ".safetensors":
        return "weights"
    if lower == "model.safetensors.index.json" or lower.endswith(".safetensors.index.json"):
        return "index"
    if lower == "config.json" or Path(lower).name in _ALLOWED_COMPANION_NAMES:
        return "config"
    return "metadata"


def _open_regular_file_bytes(
    path: Path,
    *,
    max_file_bytes: int,
    read_bytes: bool,
) -> tuple[int, str, bytes | None]:
    """Open regular file safely (O_NOFOLLOW), verify fstat, hash and optionally snapshot."""
    fd = open_regular_file_nofollow(
        path,
        os.O_RDONLY | getattr(os, "O_BINARY", 0),
        error_code=ReasonCode.ERR_IO_OR_RACE,
        label="artifact",
        check_leaf=True,
    )

    try:
        with os.fdopen(fd, "rb", closefd=True) as fh:
            fst = os.fstat(fh.fileno())
            if not stat.S_ISREG(fst.st_mode):
                raise ModelTrustError(
                    ReasonCode.ERR_UNSAFE_FILE_TYPE,
                    f"Non-regular file rejected: {path}",
                )
            if fst.st_size > max_file_bytes:
                raise ModelTrustError(
                    ReasonCode.ERR_BUDGET_EXCEEDED,
                    f"File {path} exceeds max_file_bytes ({fst.st_size} > {max_file_bytes})",
                )

            hasher = hashlib.sha256()
            chunks: list[bytes] = []
            total = 0
            while chunk := fh.read(CHUNK_SIZE):
                total += len(chunk)
                if total > max_file_bytes:
                    raise ModelTrustError(
                        ReasonCode.ERR_BUDGET_EXCEEDED,
                        f"File {path} grew past max_file_bytes during read",
                    )
                hasher.update(chunk)
                if read_bytes:
                    chunks.append(chunk)
            if total != fst.st_size:
                raise ModelTrustError(
                    ReasonCode.ERR_IO_OR_RACE,
                    f"File size changed while reading {path} ({fst.st_size} -> {total})",
                )
            snapshot = b"".join(chunks) if read_bytes else None
            return total, hasher.hexdigest(), snapshot
    except ModelTrustError:
        raise
    except OSError as exc:
        raise ModelTrustError(
            ReasonCode.ERR_IO_OR_RACE,
            f"I/O failure reading {path}: {exc}",
        ) from exc


def _walk_artifact_directory(root: Path, limits: ArtifactLimits) -> list[tuple[str, Path]]:
    """Deterministically walk artifact directory, rejecting symlinks, non-regulars, and dupes."""
    if not root.exists():
        raise ModelTrustError(
            ReasonCode.ERR_MISSING_FILE,
            f"Artifact directory does not exist: {root}",
        )
    check_ancestors_no_symlink_or_reparse(root, check_leaf=True)
    root_st = check_not_symlink_or_reparse(root)
    if not stat.S_ISDIR(root_st.st_mode):
        raise ModelTrustError(
            ReasonCode.ERR_MANIFEST_INVALID,
            f"Artifact root must be a directory: {root}",
        )

    collected: list[tuple[str, Path]] = []
    seen_casefold: dict[str, str] = {}
    stack: list[tuple[Path, str]] = [(root, "")]

    while stack:
        current_dir, rel_prefix = stack.pop()
        cur_st = check_not_symlink_or_reparse(current_dir)
        if not stat.S_ISDIR(cur_st.st_mode):
            raise ModelTrustError(
                ReasonCode.ERR_SYMLINK_REJECTED,
                f"Expected directory but found non-directory: {current_dir}",
            )
        try:
            with os.scandir(current_dir) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError as exc:
            raise ModelTrustError(
                ReasonCode.ERR_IO_OR_RACE,
                f"Failed to scan directory {current_dir}: {exc}",
            ) from exc

        for entry in entries:
            entry_path = Path(entry.path)
            st = check_not_symlink_or_reparse(entry_path)
            rel = f"{rel_prefix}/{entry.name}" if rel_prefix else entry.name
            validate_relative_path(rel)

            norm_key = unicodedata.normalize("NFKC", rel).casefold()
            if norm_key in seen_casefold:
                raise ModelTrustError(
                    ReasonCode.ERR_DUPLICATE_OR_AMBIGUOUS_PATH,
                    f"Case/Unicode collision between {seen_casefold[norm_key]!r} and {rel!r}",
                )
            seen_casefold[norm_key] = rel

            if stat.S_ISDIR(st.st_mode):
                stack.append((entry_path, rel))
            elif stat.S_ISREG(st.st_mode):
                if len(collected) >= limits.max_files:
                    raise ModelTrustError(
                        ReasonCode.ERR_BUDGET_EXCEEDED,
                        f"Artifact file count exceeds max_files ({limits.max_files})",
                    )
                collected.append((rel, entry_path))
            else:
                raise ModelTrustError(
                    ReasonCode.ERR_UNSAFE_FILE_TYPE,
                    f"Non-regular filesystem object rejected: {rel}",
                )

    collected.sort(key=lambda item: item[0])
    return collected


def _validate_index_references(entries: list[ManifestEntry], root: Path) -> None:
    """Validate that any SafeTensors shard index maps only to existing manifest weight files."""
    manifest_weights = {e.path for e in entries if e.role == "weights"}
    for entry in entries:
        if entry.role != "index":
            continue
        index_path = root / entry.path
        _, _, raw = _open_regular_file_bytes(
            index_path,
            max_file_bytes=MAX_INDEX_JSON_BYTES,
            read_bytes=True,
        )
        assert raw is not None
        _validate_index_snapshot(entry.path, raw, manifest_weights)


def build_manifest(
    root: Path,
    *,
    limits: ArtifactLimits | None = None,
) -> ArtifactManifest:
    """Walk an artifact directory and construct a verified deterministic manifest."""
    effective_limits = limits or ArtifactLimits()
    files = _walk_artifact_directory(root, effective_limits)
    if not files:
        raise ModelTrustError(
            ReasonCode.ERR_MANIFEST_INVALID,
            f"Artifact directory contains no files: {root}",
        )

    entries: list[ManifestEntry] = []
    total_bytes = 0
    has_weights = False
    for rel, path in files:
        role = _classify_role(rel)
        if role == "weights":
            has_weights = True
        remaining_budget = effective_limits.max_total_bytes - total_bytes
        size, digest, _ = _open_regular_file_bytes(
            path,
            max_file_bytes=min(effective_limits.max_file_bytes, remaining_budget),
            read_bytes=False,
        )
        total_bytes += size
        if total_bytes > effective_limits.max_total_bytes:
            raise ModelTrustError(
                ReasonCode.ERR_BUDGET_EXCEEDED,
                f"Artifact total bytes exceed max_total_bytes ({effective_limits.max_total_bytes})",
            )
        entries.append(ManifestEntry(path=rel, size=size, sha256=digest, role=role))

    if not has_weights:
        raise ModelTrustError(
            ReasonCode.ERR_MANIFEST_INVALID,
            "Artifact must contain at least one .safetensors weight file",
        )

    _validate_index_references(entries, root)

    payload = {
        "manifest_version": "1",
        "artifact_format": "safetensors",
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "entries": [e.model_dump(mode="json") for e in entries],
    }
    manifest_sha = canonical_sha256(payload)
    return ArtifactManifest(
        manifest_version="1",
        artifact_format="safetensors",
        file_count=len(entries),
        total_bytes=total_bytes,
        entries=tuple(entries),
        manifest_sha256=manifest_sha,
    )


def _validate_manifest_preconditions(
    manifest: ArtifactManifest,
    limits: ArtifactLimits,
) -> dict[str, ManifestEntry]:
    """Validate manifest self-integrity, budget bounds, and unique paths."""
    if manifest.compute_digest() != manifest.manifest_sha256:
        raise ModelTrustError(
            ReasonCode.ERR_MANIFEST_INVALID,
            "Manifest self-digest mismatch",
        )
    if manifest.file_count != len(manifest.entries):
        raise ModelTrustError(
            ReasonCode.ERR_MANIFEST_INVALID,
            "Manifest file_count does not match entries length",
        )
    if manifest.file_count > limits.max_files or manifest.total_bytes > limits.max_total_bytes:
        raise ModelTrustError(
            ReasonCode.ERR_BUDGET_EXCEEDED,
            "Manifest exceeds policy artifact_limits",
        )
    expected_map = {e.path: e for e in manifest.entries}
    if len(expected_map) != len(manifest.entries):
        raise ModelTrustError(
            ReasonCode.ERR_MANIFEST_INVALID,
            "Manifest contains duplicate entry paths",
        )
    return expected_map


def _validate_index_entries_in_snapshots(
    manifest: ArtifactManifest,
    snapshots: dict[str, bytes],
) -> None:
    manifest_weights = {e.path for e in manifest.entries if e.role == "weights"}
    for entry in manifest.entries:
        if entry.role == "index":
            _validate_index_snapshot(entry.path, snapshots[entry.path], manifest_weights)


def verify_snapshot_map(
    manifest: ArtifactManifest,
    snapshots: dict[str, bytes],
    *,
    limits: ArtifactLimits,
) -> dict[str, bytes]:
    """Verify an in-memory snapshot dict matches manifest paths, sizes, SHA-256, and index."""
    expected_map = _validate_manifest_preconditions(manifest, limits)
    missing = sorted(set(expected_map) - set(snapshots))
    if missing:
        raise ModelTrustError(
            ReasonCode.ERR_MISSING_FILE,
            f"Missing expected snapshot entries: {missing}",
            details={"missing": missing},
        )
    unexpected = sorted(set(snapshots) - set(expected_map))
    if unexpected:
        raise ModelTrustError(
            ReasonCode.ERR_UNEXPECTED_FILE,
            f"Unexpected extra snapshot entries: {unexpected}",
            details={"unexpected": unexpected},
        )

    verified: dict[str, bytes] = {}
    running_total = 0
    for entry in manifest.entries:
        validate_relative_path(entry.path)
        _classify_role(entry.path)
        raw = snapshots[entry.path]
        size = len(raw)
        if size > limits.max_file_bytes:
            raise ModelTrustError(
                ReasonCode.ERR_BUDGET_EXCEEDED,
                f"Snapshot {entry.path} exceeds max_file_bytes ({size} > {limits.max_file_bytes})",
            )
        running_total += size
        if running_total > limits.max_total_bytes:
            raise ModelTrustError(
                ReasonCode.ERR_BUDGET_EXCEEDED,
                "Snapshot bytes exceeded max_total_bytes",
            )
        digest = sha256_bytes(raw)
        if size != entry.size or digest != entry.sha256:
            raise ModelTrustError(
                ReasonCode.ERR_HASH_MISMATCH,
                f"Snapshot entry modified relative to manifest: {entry.path}",
                details={
                    "path": entry.path,
                    "expected_sha256": entry.sha256,
                    "actual_sha256": digest,
                    "expected_size": entry.size,
                    "actual_size": size,
                },
            )
        verified[entry.path] = raw

    if running_total != manifest.total_bytes:
        raise ModelTrustError(
            ReasonCode.ERR_HASH_MISMATCH,
            "Total snapshot size mismatch",
        )
    _validate_index_entries_in_snapshots(manifest, verified)
    return verified


def verify_and_snapshot_manifest(
    root: Path,
    manifest: ArtifactManifest,
    *,
    limits: ArtifactLimits,
    snapshot_bytes: bool,
) -> dict[str, bytes]:
    """Verify live directory against manifest and optionally return immutable byte snapshots."""
    expected_map = _validate_manifest_preconditions(manifest, limits)

    files = _walk_artifact_directory(root, limits)
    actual_map = dict(files)

    missing = sorted(set(expected_map) - set(actual_map))
    if missing:
        raise ModelTrustError(
            ReasonCode.ERR_MISSING_FILE,
            f"Missing expected artifact files: {missing}",
            details={"missing": missing},
        )
    unexpected = sorted(set(actual_map) - set(expected_map))
    if unexpected:
        raise ModelTrustError(
            ReasonCode.ERR_UNEXPECTED_FILE,
            f"Unexpected extra files present in artifact directory: {unexpected}",
            details={"unexpected": unexpected},
        )

    snapshots: dict[str, bytes] = {}
    running_total = 0
    for entry in manifest.entries:
        validate_relative_path(entry.path)
        _classify_role(entry.path)
        path = actual_map[entry.path]
        remaining_budget = limits.max_total_bytes - running_total
        size, digest, raw = _open_regular_file_bytes(
            path,
            max_file_bytes=min(limits.max_file_bytes, remaining_budget),
            read_bytes=snapshot_bytes,
        )
        running_total += size
        if running_total > limits.max_total_bytes:
            raise ModelTrustError(
                ReasonCode.ERR_BUDGET_EXCEEDED,
                "Snapshot bytes exceeded max_total_bytes",
            )
        if size != entry.size or digest != entry.sha256:
            raise ModelTrustError(
                ReasonCode.ERR_HASH_MISMATCH,
                f"Artifact file modified relative to manifest: {entry.path}",
                details={
                    "path": entry.path,
                    "expected_sha256": entry.sha256,
                    "actual_sha256": digest,
                    "expected_size": entry.size,
                    "actual_size": size,
                },
            )
        if snapshot_bytes:
            assert raw is not None
            snapshots[entry.path] = raw

    if running_total != manifest.total_bytes:
        raise ModelTrustError(
            ReasonCode.ERR_HASH_MISMATCH,
            "Total artifact size mismatch",
        )

    if snapshot_bytes:
        # Validate index references strictly against verified snapshots in memory
        _validate_index_entries_in_snapshots(manifest, snapshots)

    return snapshots


def _validate_index_snapshot(
    index_rel: str,
    raw_bytes: bytes,
    manifest_weights: set[str],
) -> None:
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ModelTrustError(
            ReasonCode.ERR_MANIFEST_INVALID,
            f"Invalid UTF-8 in shard index {index_rel}: {exc}",
        ) from exc
    parsed = strict_parse_json(
        raw_text,
        error_code=ReasonCode.ERR_MANIFEST_INVALID,
        label=f"shard index {index_rel}",
    )
    if not isinstance(parsed.get("weight_map"), dict):
        raise ModelTrustError(
            ReasonCode.ERR_MANIFEST_INVALID,
            f"Shard index {index_rel} missing weight_map",
        )
    parent = Path(index_rel).parent
    for tensor_name, target in parsed["weight_map"].items():
        if not isinstance(tensor_name, str) or not isinstance(target, str):
            raise ModelTrustError(
                ReasonCode.ERR_MANIFEST_INVALID,
                f"Non-string weight_map entry in {index_rel}",
            )
        validate_relative_path(target)
        resolved = target if str(parent) == "." else f"{parent.as_posix()}/{target}"
        validate_relative_path(resolved)
        if resolved not in manifest_weights:
            raise ModelTrustError(
                ReasonCode.ERR_MISSING_FILE,
                f"Shard index {index_rel} references unmanifested weight {resolved!r}",
            )


def load_manifest(path: Path) -> ArtifactManifest:
    """Load and verify self-integrity of a serialized ArtifactManifest JSON file."""
    data = load_structured_file(
        path,
        error_code=ReasonCode.ERR_MANIFEST_INVALID,
        label="manifest",
    )
    try:
        manifest = ArtifactManifest.model_validate(data)
    except ValidationError as exc:
        raise ModelTrustError(
            ReasonCode.ERR_MANIFEST_INVALID,
            f"Invalid manifest schema in {path}: {exc}",
        ) from exc
    if manifest.compute_digest() != manifest.manifest_sha256:
        raise ModelTrustError(
            ReasonCode.ERR_MANIFEST_INVALID,
            f"Manifest self-digest invalid in {path}",
        )
    if manifest.file_count != len(manifest.entries):
        raise ModelTrustError(
            ReasonCode.ERR_MANIFEST_INVALID,
            f"Manifest file_count mismatch in {path}",
        )
    if manifest.total_bytes != sum(e.size for e in manifest.entries):
        raise ModelTrustError(
            ReasonCode.ERR_MANIFEST_INVALID,
            f"Manifest total_bytes mismatch in {path}",
        )
    seen_norm: set[str] = set()
    has_weights = False
    for entry in manifest.entries:
        validate_relative_path(entry.path)
        norm_key = unicodedata.normalize("NFKC", entry.path).casefold()
        if norm_key in seen_norm:
            raise ModelTrustError(
                ReasonCode.ERR_DUPLICATE_OR_AMBIGUOUS_PATH,
                f"Duplicate or ambiguous path in manifest {path}: {entry.path!r}",
            )
        seen_norm.add(norm_key)
        expected_role = _classify_role(entry.path)
        if entry.role != expected_role:
            raise ModelTrustError(
                ReasonCode.ERR_MANIFEST_INVALID,
                f"Manifest role mismatch for {entry.path!r}: {entry.role} != {expected_role}",
            )
        if entry.role == "weights":
            has_weights = True
    if not has_weights:
        raise ModelTrustError(
            ReasonCode.ERR_MANIFEST_INVALID,
            f"Manifest {path} contains no SafeTensors weights entries",
        )
    return manifest


def hash_manifest_bytes(data: bytes) -> str:
    return sha256_bytes(data)


@contextmanager
def staged_readonly_snapshot(
    snapshots: dict[str, bytes],
) -> Iterator[Path]:
    """Materialize verified immutable byte snapshots into a private temporary directory."""
    with tempfile.TemporaryDirectory(prefix="modeltrust-snap-") as tmp_dir:
        base = Path(tmp_dir)
        created_dirs: list[Path] = []
        created_files: list[Path] = []
        for rel_posix, data in sorted(snapshots.items()):
            validate_relative_path(rel_posix)
            dest = base / rel_posix
            if dest.parent not in created_dirs and dest.parent != base:
                dest.parent.mkdir(parents=True, exist_ok=True)
                created_dirs.append(dest.parent)
            dest.write_bytes(data)
            created_files.append(dest)
        if os.name == "posix":
            for fpath in created_files:
                os.chmod(fpath, 0o444)
        try:
            yield base
        finally:
            if os.name == "posix":
                for fpath in created_files:
                    if fpath.exists():
                        os.chmod(fpath, 0o600)
                for dpath in reversed(created_dirs):
                    if dpath.exists():
                        os.chmod(dpath, 0o700)
