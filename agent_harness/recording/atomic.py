"""Atomic, hash-verifiable writes for experiment artefacts (M4-2.2A Phase 5).

All recorders in this package write through these helpers so a killed process
can never leave a half-written JSON or NPZ that looks valid.  Every artefact
gets a SHA256 in its owning index, which the integrity validator re-checks.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np

TMP_SUFFIX = ".tmp-partial"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_inside(path: str | Path, root: str | Path) -> Path:
    """Resolve ``path`` and refuse to leave ``root`` (session isolation)."""

    resolved = Path(path).resolve()
    root_resolved = Path(root).resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise ValueError(f"path {resolved} escapes root {root_resolved}")
    return resolved


def relative_posix(path: str | Path, root: str | Path) -> str:
    resolved = ensure_inside(path, root)
    return resolved.relative_to(Path(root).resolve()).as_posix()


def _replace(tmp: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, target)


def append_jsonl(path: str | Path, payload: Any) -> str:
    """Append exactly one JSON line with ``O_APPEND`` and ``fsync``.

    The caller owns the parent directory (it is not created here, so a typo in
    the path fails loudly with ``FileNotFoundError``).  The payload is serialised
    with sorted keys and no NaN/Infinity, written with a single ``os.write`` and
    returned as the SHA256 of the written line *including* its trailing newline.
    """

    target = Path(path)
    data = (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            default=_json_default,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )
    flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY
    flags |= getattr(os, "O_BINARY", 0)
    fd = os.open(target, flags, 0o644)
    try:
        written = os.write(fd, data)
        if written != len(data):
            raise OSError(f"short append to {target}: {written} of {len(data)} bytes")
        os.fsync(fd)
    finally:
        os.close(fd)
    return sha256_bytes(data)


def write_json_atomic(path: str | Path, payload: Any) -> str:
    """Write JSON atomically; returns the SHA256 of the final bytes."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, (bytes, bytearray)):
        data = bytes(payload)
    else:
        data = json.dumps(
            payload, ensure_ascii=False, indent=2, sort_keys=True, default=_json_default
        ).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=target.name, suffix=TMP_SUFFIX, dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        _replace(Path(tmp_name), target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return sha256_bytes(data)


def write_npz_atomic(path: str | Path, arrays: Mapping[str, np.ndarray]) -> str:
    """Write an NPZ atomically (uncompressed by default; caller decides)."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=target.name, suffix=TMP_SUFFIX, dir=target.parent)
    os.close(fd)
    try:
        with open(tmp_name, "wb") as handle:
            np.savez_compressed(handle, **{str(k): v for k, v in arrays.items()})
            handle.flush()
            os.fsync(handle.fileno())
        _replace(Path(tmp_name), target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return sha256_file(target)


def read_npz_checked(path: str | Path, *, expect_sha256: str | None = None) -> dict[str, np.ndarray]:
    """Load an NPZ, optionally verifying its hash; raises ``ValueError`` on damage."""

    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(str(resolved))
    if expect_sha256:
        actual = sha256_file(resolved)
        if actual != expect_sha256:
            raise ValueError(
                f"sha256 mismatch for {resolved.name}: {actual} != {expect_sha256}"
            )
    try:
        with np.load(resolved, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}
    except Exception as exc:  # zipfile/bad magic/truncated member
        raise ValueError(f"unreadable npz {resolved.name}: {exc}") from exc


def find_partial_writes(root: str | Path) -> list[str]:
    """List leftover temp files (evidence of an interrupted write)."""

    base = Path(root)
    if not base.exists():
        return []
    return sorted(
        str(path.relative_to(base)).replace(os.sep, "/")
        for path in base.rglob(f"*{TMP_SUFFIX}")
        if path.is_file()
    )


def quarantine_corrupt(path: str | Path, *, reason: str = "") -> str | None:
    """Rename an unreadable artefact instead of deleting it; returns new name."""

    source = Path(path)
    if not source.exists():
        return None
    target = source.with_name(source.name + f".corrupt-{_stamp()}")
    os.replace(source, target)
    return target.name


def _stamp() -> str:
    import datetime as _dt

    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return value.as_posix()
    if hasattr(value, "as_dict"):
        return value.as_dict()
    return str(value)
