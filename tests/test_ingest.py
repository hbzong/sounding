# SPDX-License-Identifier: Apache-2.0
"""``sounding ingest``: recording a run that happened without sounding, from its
directory and saved logs (real ROMS 4.3 logs, see tests/fixtures/roms/README.md)."""

from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from sounding.adapters.generic import GenericAdapter
from sounding.adapters.roms import RomsAdapter
from sounding.core import lifecycle
from sounding.core.models import RunRecord, Status
from sounding.store.filestore import FileStore

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "tests" / "fixtures" / "roms" / "logs"
UPSTREAM = ROOT / "tests" / "fixtures" / "roms" / "upstream"
SCHEMA = json.loads((ROOT / "spec" / "run-record.schema.json").read_text(encoding="utf-8"))
PY = sys.executable
OUTPUTS = ("roms_his.nc", "roms_avg.nc", "roms_dia.nc", "roms_rst.nc")


def _run_dir(tmp_path: Path, log: str, *, outputs: bool = True) -> Path:
    """A ROMS run directory as left behind by ``romsS < ocean.in > log``."""
    d = tmp_path / "run"
    (d / "ROMS" / "External").mkdir(parents=True)
    shutil.copyfile(UPSTREAM / "roms_upwelling.in", d / "ocean.in")
    shutil.copyfile(UPSTREAM / "varinfo.yaml", d / "ROMS" / "External" / "varinfo.yaml")
    if outputs:
        for name in OUTPUTS:
            (d / name).write_bytes(b"CDF\x01" + name.encode())
    shutil.copyfile(LOGS / f"upwelling_{log}.stdout", d / "roms.log")
    os.utime(d / "roms.log", (1767034161, 1767034161))  # 2025-12-29T18:49:21Z
    return d


def _ingest(tmp_path: Path, log: str, **kwargs: object) -> tuple[RunRecord, Path]:
    d = _run_dir(tmp_path, log)
    store = FileStore(tmp_path / "s")
    options: dict[str, object] = {
        "cmd": ["romsS"],
        "stdin": d / "ocean.in",
        "logs": {"stdout": d / "roms.log"},
    }
    options.update(kwargs)
    record = lifecycle.ingest(
        d,
        store=store,
        project="upwelling",
        adapters=[RomsAdapter()],
        **options,  # type: ignore[arg-type]
    )
    assert list(Draft202012Validator(SCHEMA).iter_errors(record.to_dict())) == []
    (stored,) = store.iter_runs()
    assert stored.to_dict() == record.to_dict()
    return record, store.run_dir("upwelling", record.run_id)


def test_finished_run(tmp_path: Path) -> None:
    record, run_dir = _ingest(tmp_path, "serial")
    assert record.status is Status.FINISHED  # from "ROMS: DONE", no exit code given
    assert record.producer.mode == "ingest" and record.model.adapter == "roms"
    assert record.times.ended == datetime(2025, 12, 29, 18, 49, 21, tzinfo=timezone.utc)
    assert record.times.started is None and record.times.wall_s is None
    ex = record.execution
    assert ex is not None and ex.host is None and ex.env is None  # not the run's
    assert ex.command == ["romsS"] and ex.stdin is not None and ex.stdin.name == "ocean.in"
    assert record.config is not None and record.config.files[0].role == "main"
    assert record.build is not None and record.build.build_options is not None
    assert record.build.source is not None and record.build.source.version == "4.3"
    assert record.inputs is None  # ANA_GRID, ANA_INITIAL
    assert record.outputs is not None
    assert sorted(o.role for o in record.outputs) == ["avg", "dia", "his", "rst"]
    metrics = (run_dir / "metrics.jsonl").read_text().splitlines()
    assert len(metrics) == 289 * 8 and "time" not in json.loads(metrics[0])
    assert [log.role for log in record.logs or []] == ["stdout"]
    with gzip.open(run_dir / "stdout.log.gz") as fh:
        assert fh.read() == (LOGS / "upwelling_serial.stdout").read_bytes()


def test_blowup(tmp_path: Path) -> None:
    record, _ = _ingest(tmp_path, "blowup")
    assert record.status is Status.BLOWUP
    assert record.status_detail is not None and record.status_detail.step == 1


def test_input_error(tmp_path: Path) -> None:
    record, _ = _ingest(tmp_path, "missing_varinfo", exit_code=1)
    assert record.status is Status.FAILED
    assert record.status_detail is not None
    assert "no_such_varinfo.yaml" in (record.status_detail.message or "")
    assert record.execution is not None and record.execution.exit_code == 1


def test_log_without_a_normal_end(tmp_path: Path) -> None:
    d = _run_dir(tmp_path, "serial")
    lines = (d / "roms.log").read_text().splitlines(keepends=True)
    (d / "cut.log").write_text("".join(lines[:600]))  # killed mid-run
    store = FileStore(tmp_path / "s")
    adapters = [RomsAdapter()]
    record = lifecycle.ingest(
        d,
        store=store,
        project="p",
        adapters=adapters,
        cmd=["romsS"],
        stdin=d / "ocean.in",
        logs={"stdout": d / "cut.log"},
    )
    assert record.status is Status.FAILED
    assert record.status_detail is not None
    assert record.status_detail.message == "exit code unknown and the logs show no normal end"
    record = lifecycle.ingest(
        d,
        store=store,
        project="p",
        adapters=adapters,
        cmd=["romsS"],
        stdin=d / "ocean.in",
        logs={"stdout": d / "cut.log"},
        exit_code=0,
    )
    assert record.status is Status.FINISHED  # the user knows better


def test_compressed_log(tmp_path: Path) -> None:
    d = _run_dir(tmp_path, "serial")
    with gzip.open(d / "roms.log.gz", "wb") as fh:
        fh.write((d / "roms.log").read_bytes())
    record, _ = _ingest(tmp_path / "second", "serial", logs={"stdout": d / "roms.log.gz"})
    assert record.status is Status.FINISHED


def test_generic_model(tmp_path: Path) -> None:
    (tmp_path / "out.txt").write_text("done\n")
    record = lifecycle.ingest(
        tmp_path,
        store=FileStore(tmp_path / "s"),
        project="p",
        adapters=[],
        logs={"stdout": tmp_path / "out.txt"},
        exit_code=0,
    )
    assert record.status is Status.FINISHED and record.model.adapter == GenericAdapter.name
    assert record.execution is not None and record.execution.command is None


def test_unwritable_store_raises(tmp_path: Path) -> None:
    blocker = tmp_path / "s"
    blocker.write_text("a file where the store should be")
    with pytest.raises(lifecycle.IngestError):
        lifecycle.ingest(tmp_path, store=FileStore(blocker), project="p", adapters=[])


def test_cli(tmp_path: Path) -> None:
    d = _run_dir(tmp_path, "blowup")
    env = {**os.environ, "SOUNDING_STORE": str(tmp_path / "s")}
    proc = subprocess.run(
        [
            PY,
            "-m",
            "sounding",
            "ingest",
            str(d),
            "-p",
            "upwelling",
            "-n",
            "dt6000",
            "--stdout",
            str(d / "roms.log"),
            "--stdin",
            str(d / "ocean.in"),
            "--",
            "romsS",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    run_id, status, adapter = proc.stdout.split()[:3]
    assert (status, adapter) == ("BLOWUP", "roms")
    shown = subprocess.run(
        [PY, "-m", "sounding", "show", run_id], env=env, capture_output=True, text=True
    )
    assert "status    BLOWUP" in shown.stdout and "(dt6000)" in shown.stdout
    again = subprocess.run(
        [
            PY,
            "-m",
            "sounding",
            "--store",
            str(tmp_path / "s2"),
            "ingest",
            "--stdout",
            str(d / "roms.log"),
            str(d),
            "--",
            "romsS",
            "ocean.in",
        ],
        capture_output=True,
        text=True,
    )
    assert again.returncode == 0 and "BLOWUP" in again.stdout, again.stderr
    bad = subprocess.run(
        [PY, "-m", "sounding", "ingest", str(tmp_path / "nope")], env=env, capture_output=True
    )
    assert bad.returncode == 2 and b"not a directory" in bad.stderr
    bad = subprocess.run(
        [PY, "-m", "sounding", "ingest", str(d), "--stdout", str(d / "nope.log")],
        env=env,
        capture_output=True,
    )
    assert bad.returncode == 2 and b"not found" in bad.stderr
