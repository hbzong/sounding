# SPDX-License-Identifier: Apache-2.0
"""Tier 1 and 2 fingerprints: the sampled-v1 scheme, full hashes, NetCDF headers, sets."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from sounding.core import fingerprint as fpm
from sounding.core.fingerprint import fingerprint_file, fingerprint_fileset
from sounding.core.models import Fingerprint, to_json_dict

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = json.loads((ROOT / "spec" / "run-record.schema.json").read_text(encoding="utf-8"))
FP_VALIDATOR = Draft202012Validator(
    {"$schema": SCHEMA["$schema"], "$defs": SCHEMA["$defs"], "$ref": "#/$defs/fingerprint"}
)
MiB = 1024 * 1024


def _valid(fp: Fingerprint | None) -> Fingerprint:
    assert fp is not None
    errors = [e.message for e in FP_VALIDATOR.iter_errors(to_json_dict(fp))]
    assert errors == []
    return fp


def _reference_sampled_v1(data: bytes) -> str:
    """Independent implementation of the scheme as documented in the spec."""
    head, tail, n, chunk = 4 * MiB, 4 * MiB, 16, 64 * 1024
    h = hashlib.blake2b(digest_size=32)
    h.update(len(data).to_bytes(8, "little"))
    if len(data) <= head + tail + n * chunk:
        h.update(data)
    else:
        h.update(data[:head])
        span = len(data) - head - tail - chunk
        for i in range(n):
            off = head + span * i // (n - 1)
            h.update(data[off : off + chunk])
        h.update(data[-tail:])
    return h.hexdigest()


@pytest.fixture(scope="module")
def big() -> bytes:
    return os.urandom(20 * MiB + 12345)


# -------------------------------------------------------------------------- tier 1


def test_tier1_small_file_hashes_everything(tmp_path: Path) -> None:
    path = tmp_path / "ocean.in"
    path.write_bytes(b"Ngrids == 1\n")
    fp = _valid(fingerprint_file(path))
    assert (fp.tier, fp.algorithm, fp.sampling) == (1, "blake2b_256", fpm.SAMPLING)
    assert fp.digest == _reference_sampled_v1(b"Ngrids == 1\n")
    assert fp.netcdf is None


def test_tier1_large_file_matches_the_spec(tmp_path: Path, big: bytes) -> None:
    path = tmp_path / "frc.bin"
    path.write_bytes(big)
    fp = _valid(fingerprint_file(path))
    assert fp.digest == _reference_sampled_v1(big)

    # A byte between samples is not seen (by design); a sampled byte is.
    unsampled = bytearray(big)
    unsampled[4 * MiB + 64 * 1024 + 10] ^= 0xFF
    path.write_bytes(unsampled)
    assert fingerprint_file(path).digest == fp.digest  # type: ignore[union-attr]
    sampled = bytearray(big)
    sampled[-1] ^= 0xFF
    path.write_bytes(sampled)
    assert fingerprint_file(path).digest != fp.digest  # type: ignore[union-attr]


def test_tier1_detects_truncation_through_the_size(tmp_path: Path) -> None:
    path = tmp_path / "x"
    path.write_bytes(b"\0" * 100)
    a = fingerprint_file(path)
    path.write_bytes(b"\0" * 101)
    assert a is not None and a.digest != fingerprint_file(path).digest  # type: ignore[union-attr]


def test_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty"
    path.touch()
    assert _valid(fingerprint_file(path)).size == 0
    assert _valid(fingerprint_file(path, tier=2)).size == 0


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs file modes")
def test_unreadable_file_falls_back_to_tier0(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "secret.nc"
    path.write_bytes(b"CDF\x01" + b"\0" * 50)
    path.chmod(0)
    try:
        with caplog.at_level(logging.WARNING):
            fp = _valid(fingerprint_file(path))
    finally:
        path.chmod(0o600)
    assert (fp.tier, fp.digest, fp.sampling, fp.size) == (0, None, None, 54)
    assert "cannot read" in caplog.text


# -------------------------------------------------------------------------- tier 2


def test_tier2_is_a_standard_full_hash(tmp_path: Path, big: bytes) -> None:
    path = tmp_path / "his.nc"
    path.write_bytes(big)
    fp = _valid(fingerprint_file(path, tier=2))
    assert fp.tier == 2 and fp.sampling is None
    if fp.algorithm == "xxh3_128":
        import xxhash

        assert fp.digest == xxhash.xxh3_128(big).hexdigest()
    else:
        assert fp.digest == hashlib.blake2b(big, digest_size=32).hexdigest()


def test_tier2_without_xxhash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "xxhash", None)  # makes the import fail
    path = tmp_path / "x"
    path.write_bytes(b"abc")
    fp = _valid(fingerprint_file(path, tier=2))
    assert (fp.algorithm, fp.digest) == (
        "blake2b_256",
        hashlib.blake2b(b"abc", digest_size=32).hexdigest(),
    )


# -------------------------------------------------------------------------- NetCDF


def _write_nc(path: Path, values: list[float], history: str = "created") -> None:
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(str(path), "w", format="NETCDF4") as ds:
        ds.title = "WC13 grid"
        ds.history = history
        ds.institution = "somewhere"
        ds.createDimension("xi_rho", len(values))
        ds.createDimension("ocean_time", None)
        var = ds.createVariable("h", "f8", ("xi_rho",))
        var.units = "meter"
        var[:] = values


def test_netcdf_header_digest(tmp_path: Path) -> None:
    a, b, c = tmp_path / "a.nc", tmp_path / "b.nc", tmp_path / "c.nc"
    _write_nc(a, [1.0, 2.0, 3.0])
    _write_nc(b, [9.0, 9.0, 9.0])  # same header, other data
    _write_nc(c, [1.0, 2.0, 3.0, 4.0])  # other dimension size
    fa, fb, fc = (_valid(fingerprint_file(p)) for p in (a, b, c))
    assert fa.netcdf is not None and fb.netcdf is not None and fc.netcdf is not None
    assert fa.netcdf.format == "NETCDF4"
    assert fa.netcdf.global_attributes == {
        "title": "WC13 grid",
        "institution": "somewhere",
        "history": "created",
    }
    assert fa.netcdf.header_digest == fb.netcdf.header_digest != fc.netcdf.header_digest
    assert fa.digest != fb.digest


def test_netcdf_long_history_is_truncated(tmp_path: Path) -> None:
    path = tmp_path / "a.nc"
    _write_nc(path, [1.0], history="x" * 5000)
    info = _valid(fingerprint_file(path)).netcdf
    assert info is not None and info.global_attributes is not None
    assert len(info.global_attributes["history"]) == 2001


def test_netcdf_without_the_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "a.nc"
    _write_nc(path, [1.0])
    monkeypatch.setitem(sys.modules, "netCDF4", None)
    fp = _valid(fingerprint_file(path))
    assert fp.tier == 1 and fp.netcdf is None


def test_corrupt_netcdf_keeps_the_sampled_digest(tmp_path: Path) -> None:
    pytest.importorskip("netCDF4")
    path = tmp_path / "broken.nc"
    path.write_bytes(b"\x89HDF\r\n\x1a\n" + b"garbage" * 10)
    fp = _valid(fingerprint_file(path))
    assert fp.tier == 1 and fp.digest is not None and fp.netcdf is None


# ------------------------------------------------------------------------ file sets


def _members(directory: Path, contents: dict[str, bytes]) -> None:
    for name, data in contents.items():
        (directory / name).write_bytes(data)


def test_fileset_digest_covers_names_and_contents(tmp_path: Path) -> None:
    _members(tmp_path, {"hotstart_0_72.nc": b"a", "hotstart_1_72.nc": b"bb"})
    fp, count = fingerprint_fileset(tmp_path, "hotstart_*_72.nc")
    fp = _valid(fp)
    assert (count, fp.tier, fp.size, fp.algorithm) == (2, 1, 3, "blake2b_256")

    expected = hashlib.blake2b(digest_size=32)
    for name, data in (("hotstart_0_72.nc", b"a"), ("hotstart_1_72.nc", b"bb")):
        expected.update(name.encode() + b"\0" + len(data).to_bytes(8, "little"))
        expected.update(bytes.fromhex(_reference_sampled_v1(data)))
    assert fp.digest == expected.hexdigest()

    (tmp_path / "hotstart_1_72.nc").write_bytes(b"bc")
    assert fingerprint_fileset(tmp_path, "hotstart_*_72.nc")[0].digest != fp.digest  # type: ignore[union-attr]
    (tmp_path / "hotstart_1_72.nc").rename(tmp_path / "hotstart_2_72.nc")
    (tmp_path / "hotstart_2_72.nc").write_bytes(b"bb")
    assert fingerprint_fileset(tmp_path, "hotstart_*_72.nc")[0].digest != fp.digest  # type: ignore[union-attr]


def test_fileset_tier2(tmp_path: Path) -> None:
    _members(tmp_path, {"a.th": b"1", "b.th": b"2"})
    fp, _ = fingerprint_fileset(tmp_path, "*.th", tier=2)
    fp = _valid(fp)
    assert fp.tier == 2 and fp.sampling is None


def test_large_fileset_stays_tier0(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fpm, "FILESET_HASH_MAX_MEMBERS", 3)
    _members(tmp_path, {f"r{i}.nc": b"x" for i in range(4)})
    fp, count = fingerprint_fileset(tmp_path, "r*.nc")
    assert count == 4 and _valid(fp).tier == 0
    fp2, _ = fingerprint_fileset(tmp_path, "r*.nc", tier=2)  # explicit full hash: no cap
    assert _valid(fp2).tier == 2


def test_fileset_tier0(tmp_path: Path) -> None:
    _members(tmp_path, {"a": b"1"})
    fp: Any = fingerprint_fileset(tmp_path, "*", tier=0)[0]
    assert _valid(fp).digest is None


# ------------------------------------------------------------------------------ run


@pytest.mark.parametrize(("flags", "tier"), [([], 1), (["--full-hash"], 2)])
def test_run_fingerprints_executable(tmp_path: Path, flags: list[str], tier: int) -> None:
    import subprocess

    from sounding.store.filestore import FileStore

    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "PBS_", "LSB_"))}
    script = tmp_path / "model.sh"
    script.write_text("#!/bin/sh\nexit 0\n")
    script.chmod(0o755)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "sounding",
            "--store",
            str(tmp_path / "s"),
            "run",
            *flags,
            "--",
            str(script),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
    )
    assert proc.returncode == 0, proc.stderr
    (record,) = FileStore(tmp_path / "s").iter_runs()
    assert record.build is not None and record.build.executable is not None
    fp = _valid(record.build.executable.fingerprint)
    assert fp.tier == tier and fp.size == script.stat().st_size
