# SPDX-License-Identifier: Apache-2.0
"""Lineage: adapter hints resolved to earlier runs by fingerprint."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath

from jsonschema import Draft202012Validator

from sounding.adapters.base import (
    FileRef,
    LineageHint,
    ParsedConfig,
    PostRunReport,
    RunContext,
    RunOutcome,
)
from sounding.adapters.generic import GenericAdapter
from sounding.adapters.roms import RomsAdapter
from sounding.core import lifecycle
from sounding.core.fingerprint import fingerprint_file
from sounding.core.lineage import PendingLink, resolve, same_content
from sounding.core.models import Fingerprint, ModelInfo, Producer, RunRecord, Status, Times
from sounding.store.filestore import FileStore

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = json.loads((ROOT / "spec" / "run-record.schema.json").read_text(encoding="utf-8"))
PY = sys.executable
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


# ------------------------------------------------------------------ matching


def _fp(tier: int = 1, digest: str = "ab", size: int = 10, mtime: datetime = T0) -> Fingerprint:
    fp = fingerprint_file(Path(__file__), 1)
    assert fp is not None and fp.sampling is not None
    return Fingerprint(
        tier=tier,  # type: ignore[arg-type]
        size=size,
        mtime=mtime,
        captured_at=T0,
        algorithm="blake2b_256" if tier else None,
        digest=digest if tier else None,
        sampling=fp.sampling if tier == 1 else None,
    )


def test_same_content() -> None:
    a, b = PurePosixPath("/r/a.nc"), PurePosixPath("/r/b.nc")
    assert same_content(_fp(), _fp(), a, b)  # content, wherever it lives
    assert not same_content(_fp(), _fp(digest="cd"), a, a)
    assert not same_content(_fp(), _fp(size=11), a, a)
    sampled_differently = replace(_fp(), sampling=replace(_fp().sampling, n_samples=8))  # type: ignore[type-var]
    assert not same_content(_fp(), sampled_differently, a, a)
    assert same_content(_fp(2), _fp(2), a, b)
    assert not same_content(_fp(1), _fp(2), a, b)  # not comparable: different paths
    assert same_content(_fp(1), _fp(2), a, a)  # ... same path, size and mtime
    assert same_content(_fp(0), _fp(0), a, a)
    assert not same_content(_fp(0), _fp(0, mtime=T0 + timedelta(seconds=1)), a, a)
    assert not same_content(_fp(0), _fp(0), a, b)


def _run(run_id: str, minutes: int, outputs: list[FileRef], name: str | None = None) -> RunRecord:
    created = T0 + timedelta(minutes=minutes)
    return RunRecord(
        run_id=run_id,
        project="p",
        name=name,
        status=Status.FINISHED,
        model=ModelInfo(adapter="toy", adapter_version="0"),
        producer=Producer(name="sounding", version="0", mode="run"),
        times=Times(created=created, ended=created + timedelta(minutes=1)),
        outputs=outputs,
    )


def _out(path: str, fp: Fingerprint, kind: str = "file") -> FileRef:
    ref = FileRef(role="rst", path=PurePosixPath(path), direction="out", exists=True)
    ref.fingerprint = fp
    if kind == "fileset":
        ref.kind, ref.pattern, ref.count = "fileset", "*.nc", 1
    return ref


def test_resolve_picks_the_newest_earlier_run() -> None:
    pending = [PendingLink(type="restart_from", path=PurePosixPath("/r/rst.nc"), fingerprint=_fp())]
    runs = [
        _run("01JDQ5Z8XK3M4N5P6Q7R8S9T0A", 0, [_out("/old/rst.nc", _fp())]),
        _run("01JDQ5Z8XK3M4N5P6Q7R8S9T0B", 10, [_out("/r/rst.nc", _fp())]),
        _run("01JDQ5Z8XK3M4N5P6Q7R8S9T0C", 30, [_out("/r/rst.nc", _fp())]),  # after us
        _run("01JDQ5Z8XK3M4N5P6Q7R8S9T0D", 5, [_out("/r", _fp(), "fileset")]),
        _run("01JDQ5Z8XK3M4N5P6Q7R8S9T0E", 6, [_out("/r/rst.nc", _fp(digest="ff"))]),
    ]
    (link,) = resolve(pending, runs, this_run_id="X", created=T0 + timedelta(minutes=20))
    assert (link.run_id, link.resolved_by) == ("01JDQ5Z8XK3M4N5P6Q7R8S9T0B", "fingerprint")
    assert link.path == PurePosixPath("/r/rst.nc")
    (unresolved,) = resolve(pending, runs[3:], this_run_id="X", created=T0 + timedelta(hours=1))
    assert unresolved.run_id is None and unresolved.path == PurePosixPath("/r/rst.nc")


def test_resolve_file_sets_by_pattern() -> None:
    def fileset(path: str, pattern: str, fp: Fingerprint) -> FileRef:
        ref = _out(path, fp, "fileset")
        ref.pattern = pattern
        return ref

    pending = [
        PendingLink(
            type="restart_from",
            path=PurePosixPath("/r/outputs"),
            fingerprint=_fp(),
            pattern="hotstart_[0-9]*_576.nc",
        )
    ]
    runs = [
        _run(
            "01JDQ5Z8XK3M4N5P6Q7R8S9T0A",
            0,
            [fileset("/r/outputs", "hotstart_[0-9]*_576.nc", _fp())],
        ),
        _run(
            "01JDQ5Z8XK3M4N5P6Q7R8S9T0B",
            5,
            [fileset("/r/outputs", "hotstart_[0-9]*_1152.nc", _fp())],
        ),
        _run("01JDQ5Z8XK3M4N5P6Q7R8S9T0C", 6, [_out("/r/outputs", _fp())]),  # a file, not a set
    ]
    (link,) = resolve(pending, runs, this_run_id="X", created=T0 + timedelta(minutes=20))
    assert link.run_id == "01JDQ5Z8XK3M4N5P6Q7R8S9T0A"
    assert link.path == PurePosixPath("/r/outputs/hotstart_[0-9]*_576.nc")
    # a plain file hint never matches a set with the same fingerprint
    plain = [PendingLink(type="restart_from", path=PurePosixPath("/r/outputs"), fingerprint=_fp())]
    (link,) = resolve(plain, runs[:2], this_run_id="X", created=T0 + timedelta(minutes=20))
    assert link.run_id is None


# --------------------------------------------------------------- end to end


class _Restarting(GenericAdapter):
    """Reads ``rst.nc`` if it exists (a restart) and writes it."""

    name = "toy"

    def detect(self, ctx: RunContext) -> float:
        return 0.9

    def lineage_hints(self, cfg: ParsedConfig) -> list[LineageHint]:
        return [LineageHint(type="restart_from", path=cfg.context.cwd / "rst.nc", role="rst")]

    def post_run(self, cfg: ParsedConfig, outcome: RunOutcome) -> PostRunReport:
        path = PurePosixPath(cfg.context.cwd / "rst.nc")
        return PostRunReport(outputs=[FileRef(role="rst", path=path, direction="out", exists=True)])


def _chain_run(tmp_path: Path, store: FileStore, n: int) -> RunRecord:
    script = f"open('rst.nc', 'w').write('state after run {n}\\n' * 1000)"
    result = lifecycle.run(
        [PY, "-c", script],
        store=store,
        project="p",
        name=f"run{n}",
        adapters=[_Restarting()],
        cwd=tmp_path,
        environ={},
    )
    assert result.record is not None
    assert list(Draft202012Validator(SCHEMA).iter_errors(result.record.to_dict())) == []
    return result.record


def test_restart_chain(tmp_path: Path) -> None:
    store = FileStore(tmp_path / "s")
    first = _chain_run(tmp_path, store, 1)
    assert first.lineage is None  # rst.nc did not exist yet
    second = _chain_run(tmp_path, store, 2)  # reads run 1's rst.nc, overwrites it
    third = _chain_run(tmp_path, store, 3)
    assert second.lineage is not None and third.lineage is not None
    assert (second.lineage[0].type, second.lineage[0].run_id) == ("restart_from", first.run_id)
    assert third.lineage[0].run_id == second.run_id  # the content changed in between
    env = {**os.environ, "SOUNDING_STORE": str(store.root)}
    shown = subprocess.run(
        [PY, "-m", "sounding", "show", third.run_id], env=env, capture_output=True, text=True
    ).stdout
    assert f"lineage   restart_from: {second.run_id} (run2)  via {tmp_path / 'rst.nc'}" in shown


def test_restart_file_from_outside_the_store(tmp_path: Path) -> None:
    (tmp_path / "rst.nc").write_text("made by hand\n")
    record = _chain_run(tmp_path, FileStore(tmp_path / "s"), 1)
    assert record.lineage is not None
    (link,) = record.lineage
    assert link.run_id is None and link.path == PurePosixPath(tmp_path / "rst.nc")


def test_copied_restart_file_still_links(tmp_path: Path) -> None:
    store = FileStore(tmp_path / "s")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first = _chain_run(tmp_path / "a", store, 1)
    shutil.copy2(tmp_path / "a" / "rst.nc", tmp_path / "b" / "rst.nc")
    second = _chain_run(tmp_path / "b", store, 2)
    assert second.lineage is not None and second.lineage[0].run_id == first.run_id


ROMS_UPSTREAM = ROOT / "tests" / "fixtures" / "roms" / "upstream"
ROMS_LOGS = ROOT / "tests" / "fixtures" / "roms" / "logs"


def test_roms_hint_dropped_when_initial_conditions_are_analytical(tmp_path: Path) -> None:
    """UPWELLING sets ININAME but builds with ANA_INITIAL: the file is not read."""
    d = tmp_path / "run"
    (d / "ROMS" / "External").mkdir(parents=True)
    shutil.copyfile(ROMS_UPSTREAM / "roms_upwelling.in", d / "ocean.in")
    shutil.copyfile(ROMS_UPSTREAM / "varinfo.yaml", d / "ROMS" / "External" / "varinfo.yaml")
    (d / "roms_ini.nc").write_bytes(b"CDF\x01 left over")
    shutil.copyfile(ROMS_LOGS / "upwelling_serial.stdout", d / "roms.log")
    record = lifecycle.ingest(
        d,
        store=FileStore(tmp_path / "s"),
        project="p",
        adapters=[RomsAdapter()],
        cmd=["romsS"],
        stdin=d / "ocean.in",
        logs={"stdout": d / "roms.log"},
    )
    assert record.lineage is None and record.inputs is None


def test_roms_restart_reads_the_file_even_with_analytical_initial(tmp_path: Path) -> None:
    """NRREC != 0: ROMS restarts from ININAME although ANA_INITIAL is defined."""
    store = FileStore(tmp_path / "s")
    d = tmp_path / "run"
    (d / "ROMS" / "External").mkdir(parents=True)
    shutil.copyfile(ROMS_UPSTREAM / "varinfo.yaml", d / "ROMS" / "External" / "varinfo.yaml")
    shutil.copyfile(ROMS_LOGS / "upwelling_serial.stdout", d / "roms.log")
    script = (ROMS_UPSTREAM / "roms_upwelling.in").read_text()
    (d / "ocean.in").write_text(script)
    (d / "roms_rst.nc").write_bytes(b"CDF\x01 first run" * 100)
    common = {"cmd": ["romsS"], "stdin": d / "ocean.in", "logs": {"stdout": d / "roms.log"}}
    first = lifecycle.ingest(d, store=store, project="p", adapters=[RomsAdapter()], **common)  # type: ignore[arg-type]
    assert first.outputs is not None and "rst" in {o.role for o in first.outputs}
    restart = script.replace("ININAME == roms_ini.nc", "ININAME == roms_rst.nc")
    restart = restart.replace("NRREC == 0", "NRREC == -1")
    assert restart.count("roms_rst.nc") >= 2 and "NRREC == -1" in restart
    (d / "ocean.in").write_text(restart)
    second = lifecycle.ingest(d, store=store, project="p", adapters=[RomsAdapter()], **common)  # type: ignore[arg-type]
    assert second.inputs is not None and [i.role for i in second.inputs] == ["ini"]
    assert second.lineage is not None
    assert (second.lineage[0].type, second.lineage[0].run_id) == ("restart_from", first.run_id)
