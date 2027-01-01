# SPDX-License-Identifier: Apache-2.0
"""Unit tests: ids, fingerprints, command helpers, environment capture, status rules."""

from __future__ import annotations

import os
import signal
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from sounding.core import ids, lifecycle
from sounding.core.command import find_executable, launcher_args, launcher_ntasks
from sounding.core.fingerprint import fingerprint_file, fingerprint_fileset
from sounding.core.models import Event, Status

# ----------------------------------------------------------------------------- ids


def test_new_ulid_format_and_time() -> None:
    when = datetime(2026, 12, 13, 21, 23, 46, 439000, tzinfo=timezone.utc)
    ulid = ids.new_ulid(when)
    assert ids.is_ulid(ulid)
    assert ids.ulid_time(ulid) == when


def test_ulids_sort_by_time_and_are_unique() -> None:
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    early, late = ids.new_ulid(t0), ids.new_ulid(t0 + timedelta(milliseconds=1))
    assert early < late
    assert len({ids.new_ulid(t0) for _ in range(1000)}) == 1000


@pytest.mark.parametrize(
    "text",
    ["", "01M9RMMN7GZJRV7Z0ZKK54GND", "81M9RMMN7GZJRV7Z0ZKK54GNDK", "01m9rmmn7gzjrv7z0zkk54gndk"],
)
def test_is_ulid_rejects(text: str) -> None:
    assert not ids.is_ulid(text)


# --------------------------------------------------------------------- fingerprints


def test_fingerprint_file(tmp_path: Path) -> None:
    path = tmp_path / "grid.nc"
    path.write_bytes(b"x" * 100)
    mtime_ns = 1_700_000_000_123_456_789
    os.utime(path, ns=(mtime_ns, mtime_ns))
    fp = fingerprint_file(path, tier=0)
    assert fp is not None
    assert (fp.tier, fp.size, fp.inode) == (0, 100, path.stat().st_ino)
    assert fp.mtime == datetime(2023, 11, 14, 22, 13, 20, 123456, tzinfo=timezone.utc)
    assert fp.captured_at.tzinfo is timezone.utc


def test_fingerprint_missing_and_directory(tmp_path: Path) -> None:
    assert fingerprint_file(tmp_path / "nope.nc") is None
    assert fingerprint_file(tmp_path) is None


def test_fingerprint_fileset(tmp_path: Path) -> None:
    for i, size in enumerate([10, 20, 30]):
        (tmp_path / f"hotstart_{i:06d}_720.nc").write_bytes(b"x" * size)
    (tmp_path / "other.nc").write_bytes(b"y")
    fp, count = fingerprint_fileset(tmp_path, "hotstart_*_720.nc")
    assert count == 3 and fp is not None and fp.size == 60 and fp.inode is None
    assert fingerprint_fileset(tmp_path, "none_*.nc") == (None, 0)


# -------------------------------------------------------------------------- command


def _exe(path: Path) -> Path:
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return path


def test_find_executable_direct_and_behind_launcher(tmp_path: Path) -> None:
    exe = _exe(tmp_path / "romsM")
    assert find_executable(["./romsM", "ocean.in"], tmp_path) == exe.resolve()
    assert find_executable(["srun", "-n", "8", "./romsM", "ocean.in"], tmp_path) == exe.resolve()
    assert find_executable(["mpirun", "-np", "4", str(exe)], tmp_path) == exe.resolve()
    assert find_executable(["./missing"], tmp_path) is None
    assert find_executable([], tmp_path) is None


def test_find_executable_behind_wrappers(tmp_path: Path) -> None:
    exe = _exe(tmp_path / "romsM")
    wrapped = ["timeout", "600", "mpirun", "-np", "4", "./romsM", "ocean.in"]
    assert find_executable(wrapped, tmp_path) == exe.resolve()
    assert find_executable(["env", "OMP_NUM_THREADS=1", "./romsM"], tmp_path) == exe.resolve()
    assert find_executable(["nice", "-n", "5", "./romsM"], tmp_path) == exe.resolve()


def test_launcher_args() -> None:
    assert launcher_args(["timeout", "600", "srun", "-n", "8", "m"]) == ["srun", "-n", "8", "m"]
    assert launcher_args(["mpirun", "-np", "4", "m"]) == ["mpirun", "-np", "4", "m"]
    assert launcher_args(["env", "A=1", "mpirun", "m"]) == ["mpirun", "m"]
    assert launcher_args(["./romsS"]) == ()
    assert launcher_args(["./model", "mpirun"]) == ()  # an argument, not the launcher


def test_launcher_ntasks(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.write_text("#!/bin/sh\n")
    model.chmod(0o755)
    n = lambda *cmd: launcher_ntasks(list(cmd), tmp_path)  # noqa: E731
    assert n("timeout", "600", "mpirun", "--bind-to", "none", "-np", "8", "./model") == 8
    assert n("mpirun", "-n", "4", "./model") == 4
    assert n("mpirun", "-c", "6", "./model") == 6
    assert n("srun", "--ntasks=16", "./model") == 16
    assert n("srun", "-c", "4", "./model") is None  # CPUs per task, not tasks
    assert n("mpirun", "./model", "-n", "3") is None  # the model's own option
    assert n("./model", "-np", "2") is None  # no launcher
    assert n("mpirun", "-np", "x", "./model") is None


def test_find_executable_uses_path() -> None:
    sh = find_executable(["sh", "-c", "true"], Path.cwd())
    assert sh is not None and sh.name.endswith("sh")


# ------------------------------------------------------------------ environment


def test_capture_env_is_a_whitelist() -> None:
    env = {
        "SLURM_JOB_ID": "42",
        "OMP_NUM_THREADS": "4",
        "LOADEDMODULES": "intel/2021:impi/2021",
        "I_MPI_PIN": "1",
        "HOME": "/home/u",
        "AWS_SECRET_ACCESS_KEY": "s3cr3t",
        "SLURM_JOB_TOKEN": "should-not-leak",
        "PATH": "/usr/bin",
    }
    assert lifecycle.capture_env(env) == {
        "I_MPI_PIN": "1",
        "LOADEDMODULES": "intel/2021:impi/2021",
        "OMP_NUM_THREADS": "4",
        "SLURM_JOB_ID": "42",
    }


def test_scheduler_info() -> None:
    info = lifecycle.scheduler_info(
        {"SLURM_JOB_ID": "918273", "SLURM_JOB_NUM_NODES": "4", "SLURM_NTASKS": "x"}
    )
    assert info is not None and info.type == "slurm" and info.job_id == "918273"
    assert info.nodes == 4 and info.ntasks is None  # unparsable values are dropped
    assert lifecycle.scheduler_info({"PBS_JOBID": "1.pbs"}) is not None
    assert lifecycle.scheduler_info({"HOME": "/home/u"}) is None


# ------------------------------------------------------------------------- status


def _status(**kw: object) -> Status:
    args: dict[str, object] = {
        "exit_code": 0,
        "child_signal": None,
        "received_signals": [],
        "under_scheduler": False,
        "events": [],
    }
    args.update(kw)
    return lifecycle.decide_status(**args)[0]  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        ({}, Status.FINISHED),
        ({"exit_code": 1}, Status.FAILED),
        ({"events": [Event(type="fatal", message="Errfile")]}, Status.FAILED),  # SWAN: exit 0
        ({"exit_code": 1, "events": [Event(type="blowup", step=48)]}, Status.BLOWUP),
        ({"exit_code": None, "child_signal": signal.SIGKILL}, Status.KILLED),
        (
            {
                "exit_code": None,
                "child_signal": signal.SIGTERM,
                "received_signals": [signal.SIGTERM],
            },
            Status.KILLED,
        ),
        (
            {
                "exit_code": None,
                "child_signal": signal.SIGTERM,
                "received_signals": [signal.SIGTERM],
                "under_scheduler": True,
            },
            Status.TIMEOUT,
        ),
        ({"exit_code": 0, "received_signals": [signal.SIGUSR1]}, Status.FINISHED),
    ],
)
def test_decide_status(kw: dict[str, object], expected: Status) -> None:
    assert _status(**kw) is expected


def test_blowup_detail() -> None:
    status, detail = lifecycle.decide_status(
        exit_code=0,
        child_signal=None,
        received_signals=[],
        under_scheduler=False,
        events=[Event(type="blowup", step=48, model_time_s=86400.0, message="Blowing-up")],
    )
    assert status is Status.BLOWUP
    assert detail is not None and (detail.step, detail.model_time_s) == (48, 86400.0)
