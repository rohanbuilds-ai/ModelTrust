"""Filesystem safety helpers: ancestor symlink/junction rejection, safe I/O, key perms."""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path
from typing import Any

from modeltrust.errors import ModelTrustError, ReasonCode
from modeltrust.parsing import strict_parse_json, strict_parse_yaml

MAX_CONFIG_BYTES = 2 * 1024 * 1024
MAX_KEY_BYTES = 64 * 1024


def is_reparse_point(st: os.stat_result) -> bool:
    """Return True if stat result indicates a Windows reparse point (junction/symlink)."""
    attrs = getattr(st, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    return bool(attrs & reparse_flag)


def check_not_symlink_or_reparse(path: Path) -> os.stat_result:
    """Reject symlinks, NTFS junctions, and Windows reparse points via lstat."""
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise ModelTrustError(
            ReasonCode.ERR_IO_OR_RACE,
            f"Cannot lstat path {path}: {exc}",
        ) from exc
    if stat.S_ISLNK(st.st_mode) or is_reparse_point(st) or os.path.isjunction(path):
        raise ModelTrustError(
            ReasonCode.ERR_SYMLINK_REJECTED,
            f"Symlink or reparse point rejected: {path}",
            details={"path": str(path)},
        )
    return st


def check_ancestors_no_symlink_or_reparse(path: Path, *, check_leaf: bool = True) -> None:
    """Verify neither the path nor any ancestor directory is a symlink or reparse point."""
    abs_path = Path(os.path.abspath(path))
    chain = [abs_path, *abs_path.parents] if check_leaf else list(abs_path.parents)
    for anc in chain:
        if anc.exists() or os.path.lexists(anc):
            check_not_symlink_or_reparse(anc)


def _open_path_nofollow_posix(
    abs_path: Path,
    flags: int,
    mode: int,
    *,
    error_code: ReasonCode,
    label: str,
) -> int:
    """Walk ancestor directories via dir_fd + O_DIRECTORY | O_NOFOLLOW on POSIX."""
    parts = abs_path.parts
    if len(parts) < 2:
        raise ModelTrustError(
            ReasonCode.ERR_UNSAFE_FILE_TYPE,
            f"{label} path is not a regular file: {abs_path}",
        )
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    cur_fd: int | None = None
    try:
        cur_fd = os.open(parts[0], dir_flags)
        for part in parts[1:-1]:
            next_fd = os.open(part, dir_flags, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = next_fd
        return os.open(parts[-1], flags | nofollow, mode, dir_fd=cur_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ModelTrustError(
                ReasonCode.ERR_SYMLINK_REJECTED,
                f"Symlink rejected while opening {label} path {abs_path}: {exc}",
                details={"path": str(abs_path)},
            ) from exc
        raise ModelTrustError(
            error_code,
            f"Cannot open {label} file {abs_path}: {exc}",
        ) from exc
    finally:
        if cur_fd is not None:
            os.close(cur_fd)


def open_regular_file_nofollow(
    path: Path,
    flags: int,
    mode: int = 0o600,
    *,
    error_code: ReasonCode,
    label: str,
    check_leaf: bool = True,
) -> int:
    """Safely open a regular file rejecting symlinks/reparse points and ancestor races."""
    check_ancestors_no_symlink_or_reparse(path, check_leaf=check_leaf)
    if (
        os.name == "posix"
        and os.open in os.supports_dir_fd
        and hasattr(os, "O_NOFOLLOW")
        and hasattr(os, "O_DIRECTORY")
    ):
        return _open_path_nofollow_posix(
            Path(os.path.abspath(path)),
            flags,
            mode,
            error_code=error_code,
            label=label,
        )

    pre_lst = check_not_symlink_or_reparse(path) if os.path.lexists(path) else None
    win_flags = flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(path, win_flags, mode)
    except OSError as exc:
        raise ModelTrustError(
            error_code,
            f"Cannot open {label} file {path}: {exc}",
        ) from exc

    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise ModelTrustError(
                ReasonCode.ERR_UNSAFE_FILE_TYPE,
                f"{label} path is not a regular file: {path}",
            )
        if is_reparse_point(fst):
            raise ModelTrustError(
                ReasonCode.ERR_SYMLINK_REJECTED,
                f"Reparse point rejected while opening {label} path: {path}",
                details={"path": str(path)},
            )
        check_ancestors_no_symlink_or_reparse(path, check_leaf=True)
        post_lst = check_not_symlink_or_reparse(path)
        if fst.st_ino != 0 and (fst.st_dev, fst.st_ino) != (post_lst.st_dev, post_lst.st_ino):
            raise ModelTrustError(
                ReasonCode.ERR_IO_OR_RACE,
                f"Path identity changed during open of {label} file {path}",
            )
        if pre_lst is not None and fst.st_ino != 0 and (
            fst.st_dev,
            fst.st_ino,
        ) != (pre_lst.st_dev, pre_lst.st_ino):
            raise ModelTrustError(
                ReasonCode.ERR_IO_OR_RACE,
                f"Path identity changed before/after open of {label} file {path}",
            )
        return fd
    except Exception:
        os.close(fd)
        raise


def read_bounded_regular_text(
    path: Path,
    *,
    max_bytes: int,
    error_code: ReasonCode,
    label: str,
    require_private_mode: bool = False,
) -> str:
    """Open a regular file with O_NOFOLLOW + ancestor checks and read bounded UTF-8 text."""
    fd = open_regular_file_nofollow(
        path,
        os.O_RDONLY | getattr(os, "O_BINARY", 0),
        error_code=error_code,
        label=label,
        check_leaf=True,
    )

    try:
        with os.fdopen(fd, "rb", closefd=True) as fh:
            fst = os.fstat(fh.fileno())
            if not stat.S_ISREG(fst.st_mode):
                raise ModelTrustError(
                    ReasonCode.ERR_UNSAFE_FILE_TYPE,
                    f"{label} path is not a regular file: {path}",
                )
            if require_private_mode and os.name == "posix" and (fst.st_mode & 0o077) != 0:
                raise ModelTrustError(
                    ReasonCode.ERR_TRUST_STATE_INVALID,
                    f"Private key {path} has overly permissive mode "
                    f"{oct(stat.S_IMODE(fst.st_mode))}; expected 0o600",
                )
            if fst.st_size > max_bytes:
                raise ModelTrustError(
                    ReasonCode.ERR_BUDGET_EXCEEDED,
                    f"{label} file exceeds max size ({fst.st_size} > {max_bytes})",
                )
            raw = fh.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ModelTrustError(
                ReasonCode.ERR_BUDGET_EXCEEDED,
                f"{label} file grew past max size during read",
            )
        return raw.decode("utf-8")
    except ModelTrustError:
        raise
    except Exception as exc:
        raise ModelTrustError(error_code, f"Failed reading {label} file {path}: {exc}") from exc


def write_private_key_secure(path: Path, pem_text: str, *, exclusive: bool = False) -> None:
    """Write an Ed25519/ECDSA private key with restricted permissions (0600 on POSIX)."""
    check_ancestors_no_symlink_or_reparse(path, check_leaf=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    check_ancestors_no_symlink_or_reparse(path, check_leaf=False)
    if os.path.lexists(path):
        check_not_symlink_or_reparse(path)
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | (os.O_EXCL if exclusive else os.O_TRUNC)
        | getattr(os, "O_BINARY", 0)
    )
    fd = open_regular_file_nofollow(
        path,
        flags,
        0o600,
        error_code=ReasonCode.ERR_IO_OR_RACE,
        label="private key",
        check_leaf=False,
    )
    try:
        with os.fdopen(fd, "wb", closefd=True) as fh:
            fst = os.fstat(fh.fileno())
            if not stat.S_ISREG(fst.st_mode):
                raise ModelTrustError(
                    ReasonCode.ERR_UNSAFE_FILE_TYPE,
                    f"Private key path is not a regular file: {path}",
                )
            if os.name == "posix":
                fchmod = getattr(os, "fchmod", None)
                if fchmod is not None:
                    fchmod(fh.fileno(), 0o600)
            fh.write(pem_text.encode("utf-8"))
            fh.flush()
    except ModelTrustError:
        raise
    except OSError as exc:
        raise ModelTrustError(
            ReasonCode.ERR_IO_OR_RACE,
            f"Failed to write private key {path}: {exc}",
        ) from exc


def write_regular_text_safe(path: Path, text: str) -> None:
    """Write UTF-8 text safely with ancestor symlink checks and O_NOFOLLOW."""
    check_ancestors_no_symlink_or_reparse(path, check_leaf=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    check_ancestors_no_symlink_or_reparse(path, check_leaf=False)
    if os.path.lexists(path):
        check_not_symlink_or_reparse(path)
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_TRUNC
        | getattr(os, "O_BINARY", 0)
    )
    fd = open_regular_file_nofollow(
        path,
        flags,
        0o644,
        error_code=ReasonCode.ERR_IO_OR_RACE,
        label="output",
        check_leaf=False,
    )
    try:
        with os.fdopen(fd, "wb", closefd=True) as fh:
            fst = os.fstat(fh.fileno())
            if not stat.S_ISREG(fst.st_mode):
                raise ModelTrustError(
                    ReasonCode.ERR_UNSAFE_FILE_TYPE,
                    f"Output path is not a regular file: {path}",
                )
            fh.write(text.encode("utf-8"))
            fh.flush()
    except ModelTrustError:
        raise
    except OSError as exc:
        raise ModelTrustError(
            ReasonCode.ERR_IO_OR_RACE,
            f"Failed to write output file {path}: {exc}",
        ) from exc


def read_private_key_secure(path: Path) -> str:
    """Read a private key PEM enforcing ancestor safety and 0600 mode on POSIX."""
    return read_bounded_regular_text(
        path,
        max_bytes=MAX_KEY_BYTES,
        error_code=ReasonCode.ERR_TRUST_STATE_INVALID,
        label="private key",
        require_private_mode=True,
    )


def load_structured_file(path: Path, *, error_code: ReasonCode, label: str) -> dict[str, Any]:
    """Load JSON or YAML dict safely with ancestor symlink checks, O_NOFOLLOW, and strict parser."""
    raw_text = read_bounded_regular_text(
        path,
        max_bytes=MAX_CONFIG_BYTES,
        error_code=error_code,
        label=label,
    )
    if path.suffix.lower() == ".json":
        return strict_parse_json(raw_text, error_code=error_code, label=label)
    return strict_parse_yaml(raw_text, error_code=error_code, label=label)
