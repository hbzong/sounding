# SPDX-License-Identifier: Apache-2.0
"""File fingerprinting.

- **Tier 0:** ``stat`` only (size, mtime, inode).
- **Tier 1** (default): ``blake2b_256`` over the file size and sampled bytes (scheme
  ``sampled-v1``, see :func:`_sampled_digest`), plus a NetCDF header digest when the
  optional ``netCDF4`` package is installed. Reads about 9 MiB per file whatever its size.
  Always blake2b, so tier-1 fingerprints compare across machines with or without extras.
- **Tier 2** (``--full-hash``): hash of the whole file, ``xxh3_128`` if the optional
  ``xxhash`` package is installed, else ``blake2b_256``. Equals ``xxh128sum`` /
  ``b2sum -l 256`` of the file, so it can be checked with standard tools.

A file that can be stat'ed but not read gets a tier-0 fingerprint and a warning.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, BinaryIO, Protocol

from sounding.core.models import Fingerprint, FingerprintTier, NetCDFInfo, Sampling

log = logging.getLogger("sounding.fingerprint")

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MiB = 1024 * 1024
_READ_CHUNK = 4 * _MiB

#: Tier-1 sampling parameters. Changing them means a new ``scheme`` name.
SAMPLING = Sampling(
    scheme="sampled-v1",
    head_bytes=4 * _MiB,
    tail_bytes=4 * _MiB,
    n_samples=16,
    sample_bytes=64 * 1024,
)
TIER1_ALGORITHM = "blake2b_256"

#: File sets with more members than this get a tier-0 fingerprint at tier 1 (hashing
#: thousands of per-rank files before launch would delay the model).
FILESET_HASH_MAX_MEMBERS = 128

#: Global NetCDF attributes copied into the fingerprint, and their maximum length.
NETCDF_GLOBAL_ATTRIBUTES = ("title", "source", "institution", "history")
_ATTR_MAX_CHARS = 2000

_NETCDF_MAGIC = (b"CDF\x01", b"CDF\x02", b"CDF\x05", b"\x89HDF\r\n\x1a\n")


class _Hasher(Protocol):
    def update(self, data: bytes, /) -> None: ...
    def hexdigest(self) -> str: ...


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _mtime(st: os.stat_result) -> datetime:
    return _EPOCH + timedelta(microseconds=st.st_mtime_ns // 1000)


def _blake2b() -> _Hasher:
    return hashlib.blake2b(digest_size=32)


def full_hash_algorithm() -> tuple[str, Callable[[], _Hasher]]:
    """The tier-2 hash: xxh3_128 when ``xxhash`` is installed, else blake2b_256."""
    try:
        import xxhash  # type: ignore[import-not-found,unused-ignore]
    except ImportError:
        return TIER1_ALGORITHM, _blake2b
    factory: Callable[[], _Hasher] = xxhash.xxh3_128
    return "xxh3_128", factory


# ------------------------------------------------------------------------- digests


def _read_at(fh: BinaryIO, offset: int, length: int) -> bytes:
    fh.seek(offset)
    data = fh.read(length)
    if len(data) != length:
        raise OSError(f"file changed while reading (short read at offset {offset})")
    return data


def _sampled_digest(fh: BinaryIO, size: int, s: Sampling = SAMPLING) -> str:
    """``sampled-v1``: blake2b-256 over the 8-byte little-endian size, then either the
    whole file (if it is at most ``head + tail + n_samples * sample_bytes`` long) or the
    head, ``n_samples`` chunks at offsets ``head + i * (size - head - tail - sample) //
    (n_samples - 1)``, and the tail, in that order."""
    h = _blake2b()
    h.update(size.to_bytes(8, "little"))
    if size <= s.head_bytes + s.tail_bytes + s.n_samples * s.sample_bytes:
        h.update(_read_at(fh, 0, size))
        return h.hexdigest()
    h.update(_read_at(fh, 0, s.head_bytes))
    span = size - s.head_bytes - s.tail_bytes - s.sample_bytes
    for i in range(s.n_samples):
        step = span * i // (s.n_samples - 1) if s.n_samples > 1 else 0
        h.update(_read_at(fh, s.head_bytes + step, s.sample_bytes))
    h.update(_read_at(fh, size - s.tail_bytes, s.tail_bytes))
    return h.hexdigest()


def _full_digest(fh: BinaryIO, factory: Callable[[], _Hasher]) -> str:
    h = factory()
    while chunk := fh.read(_READ_CHUNK):
        h.update(chunk)
    return h.hexdigest()


# -------------------------------------------------------------------------- NetCDF


def _jsonable(value: Any) -> Any:
    if hasattr(value, "tolist"):  # numpy arrays and scalars
        return value.tolist()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _netcdf_info(path: Path) -> NetCDFInfo | None:
    """Header digest and selected global attributes, or None without ``netCDF4``."""
    try:
        import netCDF4  # type: ignore[import-not-found,unused-ignore]
    except ImportError:
        return None
    with netCDF4.Dataset(str(path), "r") as ds:
        ds.set_auto_mask(False)
        header = {
            "dimensions": {
                name: [len(dim), dim.isunlimited()] for name, dim in ds.dimensions.items()
            },
            "variables": {
                name: {
                    "dtype": str(var.dtype),
                    "dimensions": list(var.dimensions),
                    "attributes": {k: _jsonable(var.getncattr(k)) for k in var.ncattrs()},
                }
                for name, var in ds.variables.items()
            },
            "attributes": {k: _jsonable(ds.getncattr(k)) for k in ds.ncattrs()},
            "groups": sorted(ds.groups),
        }
        attrs = {}
        for key in NETCDF_GLOBAL_ATTRIBUTES:
            if key in ds.ncattrs():
                text = str(_jsonable(ds.getncattr(key)))
                attrs[key] = text if len(text) <= _ATTR_MAX_CHARS else text[:_ATTR_MAX_CHARS] + "…"
        data_model = str(ds.data_model)
    canonical = json.dumps(header, sort_keys=True, separators=(",", ":"), default=str)
    h = _blake2b()
    h.update(canonical.encode("utf-8"))
    return NetCDFInfo(
        format=data_model, header_digest=h.hexdigest(), global_attributes=attrs or None
    )


def _is_netcdf(fh: BinaryIO) -> bool:
    fh.seek(0)
    head = fh.read(8)
    return head.startswith(_NETCDF_MAGIC)


# ----------------------------------------------------------------------------- API


def fingerprint_file(path: Path, tier: FingerprintTier = 1) -> Fingerprint | None:
    """Fingerprint of a regular file at ``tier``, or None if it does not exist.

    Raises ``OSError`` if the file cannot be stat'ed (e.g. permission denied on the
    directory). If it can be stat'ed but not read, returns tier 0 and warns.
    """
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    if not path.is_file():
        return None
    fp = Fingerprint(
        tier=0, size=st.st_size, mtime=_mtime(st), inode=st.st_ino, captured_at=utc_now()
    )
    if tier == 0:
        return fp
    try:
        with path.open("rb") as fh:
            if tier == 1:
                digest, algorithm = _sampled_digest(fh, st.st_size), TIER1_ALGORITHM
                fp.sampling = SAMPLING
                if _is_netcdf(fh):
                    fp.netcdf = _netcdf_header_safely(path)
            else:
                algorithm, factory = full_hash_algorithm()
                digest = _full_digest(fh, factory)
    except OSError as exc:
        log.warning("cannot read %s (%s); recording size and mtime only", path, exc)
        fp.sampling = fp.netcdf = None
        return fp
    fp.tier, fp.algorithm, fp.digest = tier, algorithm, digest
    return fp


def _netcdf_header_safely(path: Path) -> NetCDFInfo | None:
    try:
        return _netcdf_info(path)
    except Exception as exc:  # corrupt/partial file, HDF5 lock problems, ...
        log.info("cannot read NetCDF header of %s: %s", path, exc)
        return None


def fingerprint_fileset(
    directory: Path, pattern: str, tier: FingerprintTier = 1
) -> tuple[Fingerprint | None, int]:
    """Fingerprint of all regular files matching ``pattern`` under ``directory``.

    Returns ``(fingerprint, count)``, or ``(None, 0)`` when nothing matches. The
    fingerprint has the total size and latest mtime; at tiers 1 and 2 its digest hashes, in
    name order, each member's relative path, size and digest. Tier 1 falls back to tier
    0 above ``FILESET_HASH_MAX_MEMBERS`` members, or if any member cannot be read.
    """
    members = sorted(p for p in directory.glob(pattern) if p.is_file())
    if not members:
        return None, 0
    stats = [p.stat() for p in members]
    fp = Fingerprint(
        tier=0,
        size=sum(st.st_size for st in stats),
        mtime=max(_mtime(st) for st in stats),
        captured_at=utc_now(),
    )
    if tier == 0 or (tier == 1 and len(members) > FILESET_HASH_MAX_MEMBERS):
        if tier == 1:
            log.info(
                "%s/%s has %d files; recording sizes and mtimes only",
                directory,
                pattern,
                len(members),
            )
        return fp, len(members)
    if tier == 1:
        algorithm, factory = TIER1_ALGORITHM, _blake2b
    else:
        algorithm, factory = full_hash_algorithm()
    h = factory()  # same function as the member digests
    for member in members:
        member_fp = fingerprint_file(member, tier)
        if member_fp is None or member_fp.digest is None:
            return fp, len(members)  # vanished or unreadable member: stay at tier 0
        name = member.relative_to(directory).as_posix().encode("utf-8")
        h.update(name + b"\0" + member_fp.size.to_bytes(8, "little"))
        h.update(bytes.fromhex(member_fp.digest))
    fp.tier, fp.algorithm, fp.digest = tier, algorithm, h.hexdigest()
    if tier == 1:
        fp.sampling = SAMPLING
    return fp, len(members)
