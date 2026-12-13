# SPDX-License-Identifier: Apache-2.0
"""Tests for FileStore, the adapter registry and the generic adapter."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sounding.adapters.base import RunContext
from sounding.adapters.generic import GenericAdapter
from sounding.adapters.testing import assert_adapter_contract
from sounding.core import registry
from sounding.core.ids import new_ulid
from sounding.core.models import ModelInfo, Producer, RunRecord, Status, Times
from sounding.store.base import RunNotFound
from sounding.store.filestore import FileStore, atomic_write

T0 = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)


def _record(project: str = "demo", minutes: int = 0) -> RunRecord:
    when = T0 + timedelta(minutes=minutes)
    return RunRecord(
        run_id=new_ulid(when),
        project=project,
        model=ModelInfo(adapter="generic", adapter_version="0.1"),
        producer=Producer(name="sounding", version="0.1", mode="run"),
        times=Times(created=when),
    )


# ------------------------------------------------------------------------ store


def test_write_and_read_run(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    record = _record()
    store.write_run(record)
    run_dir = store.run_dir("demo", record.run_id)
    assert (run_dir / "run.json").is_file()
    assert [p.name for p in run_dir.iterdir()] == ["run.json"]  # no temp files left
    assert store.read_run("demo", record.run_id) == record
    record.status = Status.RUNNING
    store.write_run(record)
    assert store.read_run("demo", record.run_id).status is Status.RUNNING


def test_atomic_write_replaces(tmp_path: Path) -> None:
    path = tmp_path / "a" / "f.json"
    atomic_write(path, b"one")
    atomic_write(path, b"two")
    assert path.read_bytes() == b"two"
    assert sorted(p.name for p in path.parent.iterdir()) == ["f.json"]


def test_blobs_are_content_addressed(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    ref = store.put_blob(b"TITLE = upwelling\n")
    digest = hashlib.sha256(b"TITLE = upwelling\n").hexdigest()
    assert ref == f"sha256:{digest}"
    assert store.blob_path(ref) == tmp_path / "blobs/sha256" / digest[:2] / digest[2:4] / digest
    assert store.put_blob(b"TITLE = upwelling\n") == ref  # deduplicated
    assert store.read_blob(ref) == b"TITLE = upwelling\n"


@pytest.mark.parametrize("project", ["../escape", "a/b", "", ".hidden"])
def test_run_dir_rejects_unsafe_project(tmp_path: Path, project: str) -> None:
    with pytest.raises(ValueError):
        FileStore(tmp_path).run_dir(project, new_ulid())


def test_iter_runs_newest_first_and_filter(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    a, b, c = _record("p1", 0), _record("p2", 1), _record("p1", 2)
    for r in (a, b, c):
        store.write_run(r)
    assert [r.run_id for r in store.iter_runs()] == [c.run_id, b.run_id, a.run_id]
    assert [r.run_id for r in store.iter_runs("p1")] == [c.run_id, a.run_id]
    assert list(FileStore(tmp_path / "empty").iter_runs()) == []


def test_iter_runs_skips_corrupt_records(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    store = FileStore(tmp_path)
    good, bad = _record(minutes=0), _record(minutes=1)
    store.write_run(good)
    bad_dir = store.run_dir("demo", bad.run_id)
    bad_dir.mkdir(parents=True)
    (bad_dir / "run.json").write_text("{truncated")
    with caplog.at_level(logging.WARNING):
        assert [r.run_id for r in store.iter_runs()] == [good.run_id]
    assert "skipping unreadable run record" in caplog.text


def test_find_run_by_prefix_or_suffix(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    a, b = _record(minutes=0), _record(minutes=0)  # same millisecond: shared prefix
    store.write_run(a)
    store.write_run(b)
    assert store.find_run(a.run_id).run_id == a.run_id
    assert store.find_run(a.run_id[-8:].lower()).run_id == a.run_id
    with pytest.raises(RunNotFound, match="ambiguous"):
        store.find_run(a.run_id[:10])
    with pytest.raises(RunNotFound, match="no run matches"):
        store.find_run("ZZZZZZZZ")


def test_default_store_location(tmp_path: Path) -> None:
    assert FileStore.default(tmp_path, {}).root == tmp_path / ".sounding"
    custom = tmp_path / "shared"
    assert FileStore.default(tmp_path, {"SOUNDING_STORE": str(custom)}).root == custom


# --------------------------------------------------------------------- registry


class _Fixed:
    def __init__(self, name: str, score: Any) -> None:
        self.name, self.version, self._score = name, "1", score

    def detect(self, ctx: RunContext) -> Any:
        if isinstance(self._score, Exception):
            raise self._score
        return self._score

    def __getattr__(self, attr: str) -> Any:  # remaining protocol methods
        return lambda *a: []


CTX = RunContext(cmd=("./romsM", "ocean.in"), cwd=Path("/work"))


def test_select_highest_score() -> None:
    adapters = [GenericAdapter(), _Fixed("schism", 0.2), _Fixed("roms", 0.9)]
    assert registry.select_adapter(CTX, adapters).name == "roms"  # type: ignore[arg-type]


def test_select_ignores_broken_detect(caplog: pytest.LogCaptureFixture) -> None:
    adapters = [GenericAdapter(), _Fixed("bad", RuntimeError("boom")), _Fixed("huge", 7.0)]
    with caplog.at_level(logging.WARNING):
        assert registry.select_adapter(CTX, adapters).name == "generic"  # type: ignore[arg-type]
    assert "failed in detect()" in caplog.text and "score 7.0" in caplog.text


def test_select_override(caplog: pytest.LogCaptureFixture) -> None:
    adapters = [GenericAdapter(), _Fixed("roms", 0.0)]
    assert registry.select_adapter(CTX, adapters, "roms").name == "roms"  # type: ignore[arg-type]
    with caplog.at_level(logging.WARNING):
        chosen = registry.select_adapter(CTX, adapters, "mom6")  # type: ignore[arg-type]
    assert chosen.name == "generic" and "'mom6' is not installed" in caplog.text


def test_load_adapters_includes_generic_entry_point() -> None:
    names = [a.name for a in registry.load_adapters()]
    assert "generic" in names


def test_load_adapters_skips_broken_plugins(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken() -> Any:
        raise ImportError("missing dependency")

    fake = [
        SimpleNamespace(name="broken", value="pkg:Broken", load=lambda: broken),
        SimpleNamespace(name="notadapter", value="pkg:X", load=lambda: object),
    ]
    monkeypatch.setattr(registry, "entry_points", lambda group: fake)
    with caplog.at_level(logging.WARNING):
        adapters = registry.load_adapters()
    assert [a.name for a in adapters] == ["generic"]  # always available
    assert "cannot load adapter 'broken'" in caplog.text
    assert "'notadapter': it does not implement" in caplog.text


# ---------------------------------------------------------------- generic adapter


def test_generic_adapter_contract(tmp_path: Path) -> None:
    ctx = RunContext(cmd=("sh", "-c", "echo hi"), cwd=tmp_path)
    assert_adapter_contract(GenericAdapter(), ctx, sample_logs={"stdout": ["hi"]})
