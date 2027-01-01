# SPDX-License-Identifier: Apache-2.0
"""v0.2 live capture: logs parsed while the model runs, followed log files, heartbeat,
and telling live runs from lost ones."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pytest

from sounding.adapters.base import Event, LogSource, Metric, ParsedConfig, RunContext
from sounding.adapters.generic import GenericAdapter
from sounding.core import heartbeat, lifecycle, logfollow
from sounding.core.models import ModelInfo, Producer, RunRecord, Status, Times
from sounding.store.filestore import FileStore

PY = sys.executable
GO = "go"  # the toy model waits for this file before finishing


class _StepParser:
    def feed(self, line: str) -> list[Metric | Event]:
        parts = line.split()
        if parts[:1] == ["step"]:
            return [Metric(name="energy", value=float(parts[3]), step=int(parts[1]))]
        return []

    def close(self) -> list[Metric | Event]:
        return [Event(type="parser_closed")]


class _Toy(GenericAdapter):
    name = "toy"

    def detect(self, ctx: RunContext) -> float:
        return 0.9

    def log_sources(self, cfg: ParsedConfig) -> list[LogSource]:
        return [
            LogSource(role="stdout", kind="stdout"),
            LogSource(role="mirror", kind="file", path=Path("outputs/mirror.out")),
        ]

    def log_parser(self, cfg: ParsedConfig, source: LogSource) -> _StepParser:
        return _StepParser()


def _wait_for(cond: Callable[[], bool], what: str, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return
        time.sleep(0.05)
    pytest.fail(f"timed out waiting for {what}")


def _start(tmp_path: Path, script: str) -> tuple[FileStore, threading.Thread]:
    store = FileStore(tmp_path / "s")
    thread = threading.Thread(
        target=lifecycle.run,
        args=([PY, "-c", script],),
        kwargs={
            "store": store,
            "project": "p",
            "adapters": [_Toy()],
            "cwd": tmp_path,
            "environ": {},
        },
    )
    thread.start()
    return store, thread


def _only(store: FileStore) -> tuple[RunRecord, Path]:
    (record,) = store.iter_runs()
    return record, store.run_dir("p", record.run_id)


def _jsonl(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


WAITING_MODEL = f"""
import os, sys, time
print("step 1 energy 0.5", flush=True)
os.makedirs("outputs", exist_ok=True)
with open("outputs/mirror.out", "w") as f:
    f.write("step 10 energy 7\\n"); f.flush()
    while not os.path.exists({GO!r}):
        time.sleep(0.02)
    f.write("step 11 energy 8\\n")
print("step 2 energy 0.25")
"""


def test_logs_are_parsed_while_the_model_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(heartbeat, "INTERVAL_S", 0.05)
    monkeypatch.setattr(logfollow, "FOLLOW_INTERVAL_S", 0.05)
    store, thread = _start(tmp_path, WAITING_MODEL)
    try:
        _wait_for(lambda: len(list(store.iter_runs())) == 1, "the run record")
        record, run_dir = _only(store)

        def steps() -> set[object]:
            return {m["step"] for m in _jsonl(run_dir / "metrics.jsonl")}

        _wait_for(lambda: {1, 10} <= steps(), "metrics from stdout and mirror.out")
        record, _ = _only(store)
        assert record.status is Status.RUNNING
        assert all("time" in m for m in _jsonl(run_dir / "metrics.jsonl"))
        _wait_for(
            lambda: (heartbeat.read_heartbeat(run_dir) or {}).get("step") in (1, 10),
            "a heartbeat with the last step",
        )
        beat = heartbeat.read_heartbeat(run_dir) or {}
        assert beat["pid"] == os.getpid() and "time" in beat
        live = heartbeat.liveness(record, run_dir)
        assert live is not None and not live.stale
    finally:
        (tmp_path / GO).touch()
        thread.join(30)
    record, run_dir = _only(store)
    assert record.status is Status.FINISHED
    assert steps() == {1, 2, 10, 11}
    assert not (run_dir / heartbeat.FILENAME).exists()
    assert heartbeat.liveness(record, run_dir) is None
    closed = [e for e in _jsonl(run_dir / "events.jsonl") if e["type"] == "parser_closed"]
    assert len(closed) == 2  # one parser per source, each closed once
    assert sorted(log.role for log in record.logs or []) == ["mirror", "stdout"]


def test_leftover_log_file_is_not_parsed(tmp_path: Path) -> None:
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs" / "mirror.out").write_text("step 99 energy 9\n")
    store, thread = _start(tmp_path, "print('step 1 energy 1')")
    thread.join(30)
    record, run_dir = _only(store)
    assert {m["step"] for m in _jsonl(run_dir / "metrics.jsonl")} == {1}
    assert [log.role for log in record.logs or []] == ["stdout"]


def test_follower_reads_appended_and_replaced_files(tmp_path: Path) -> None:
    path = tmp_path / "PRINT"
    path.write_bytes(b"old 1\n")
    lines: list[str] = []

    class Collect:
        def feed(self, line: str) -> list[Metric | Event]:
            lines.append(line)
            return []

        def close(self) -> list[Metric | Event]:
            return []

    feeder = logfollow.LineFeeder(Collect(), "print", lambda r: None, stamp=True)
    follower = logfollow.FileFollower(path, feeder, interval=0.02)
    follower.start()
    with path.open("ab") as fh:  # appended: only the new part
        fh.write(b"new 1\nnew 2")
    _wait_for(lambda: lines == ["new 1"], "appended line")
    replacement = tmp_path / "PRINT.tmp"
    replacement.write_bytes(b"fresh 1\n")
    replacement.replace(path)  # replaced: from the start
    _wait_for(lambda: "fresh 1" in lines, "line of the replaced file")
    follower.stop(5)
    assert lines == ["new 1", "new 2", "fresh 1"]
    assert follower.seen and feeder.closed


class _Collect:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def feed(self, line: str) -> list[Metric | Event]:
        self.lines.append(line)
        return []

    def close(self) -> list[Metric | Event]:
        return []


def test_follower_continues_after_rename(tmp_path: Path) -> None:
    path, final = tmp_path / "PRINT", tmp_path / "run.prt"
    final.write_bytes(b"leftover from an earlier run\n")
    parser = _Collect()
    feeder = logfollow.LineFeeder(parser, "print", lambda r: None, stamp=True)
    follower = logfollow.FileFollower(path, feeder, interval=0.02, final=final)
    follower.start()
    with path.open("wb") as fh:
        fh.write(b"line 1\n")
        fh.flush()
        _wait_for(lambda: parser.lines == ["line 1"], "first line")
        fh.write(b"line 2\n")  # written after the last poll, just before the rename
    path.replace(final)
    follower.stop(5)
    assert parser.lines == ["line 1", "line 2"]  # no re-read, nothing lost
    assert follower.source == final


def test_follower_reads_a_file_renamed_before_the_first_poll(tmp_path: Path) -> None:
    path, final = tmp_path / "PRINT", tmp_path / "run.prt"
    parser = _Collect()
    feeder = logfollow.LineFeeder(parser, "print", lambda r: None, stamp=True)
    follower = logfollow.FileFollower(path, feeder, interval=60, final=final)
    follower.start()
    path.write_bytes(b"short run\n")
    path.replace(final)
    follower.stop(5)
    assert parser.lines == ["short run"]


class _Renamed(_Toy):
    def log_sources(self, cfg: ParsedConfig) -> list[LogSource]:
        return [LogSource(role="print", kind="file", path=Path("PRINT"), final_path=Path("x.prt"))]


RENAMING_MODEL = """
import os
with open("PRINT", "w") as f:
    f.write("step 1 energy 1\\nstep 2 energy 2\\n")
os.replace("PRINT", "x.prt")
"""


def test_renamed_log_is_parsed_and_saved(tmp_path: Path) -> None:
    store = FileStore(tmp_path / "s")
    lifecycle.run(
        [PY, "-c", RENAMING_MODEL],
        store=store,
        project="p",
        adapters=[_Renamed()],
        cwd=tmp_path,
        environ={},
    )
    record, run_dir = _only(store)
    assert [m["step"] for m in _jsonl(run_dir / "metrics.jsonl")] == [1, 2]
    (saved,) = record.logs or []
    assert saved.role == "print" and str(saved.source_path) == str(tmp_path / "x.prt")
    ingested = lifecycle.ingest(tmp_path, store=store, project="p", adapters=[_Renamed()])
    assert [log.role for log in ingested.logs or []] == ["print"]
    rd = store.run_dir("p", ingested.run_id)
    assert [m["step"] for m in _jsonl(rd / "metrics.jsonl")] == [1, 2]


def test_final_path_only_for_files() -> None:
    with pytest.raises(ValueError, match="final_path"):
        LogSource(role="stdout", kind="stdout", final_path=Path("x"))


def test_feeder_survives_parser_and_sink_errors(caplog: pytest.LogCaptureFixture) -> None:
    class Bad:
        def feed(self, line: str) -> list[Metric | Event]:
            raise ValueError(line)

        def close(self) -> list[Metric | Event]:
            return []

    def broken_sink(records: list[Metric | Event]) -> None:
        raise OSError("disk full")

    feeder = logfollow.LineFeeder(Bad(), "x", broken_sink, stamp=True)
    feeder.feed_bytes(b"a\n" * 50)
    feeder.close()
    assert feeder.errors == logfollow.MAX_PARSER_ERRORS
    ok = logfollow.LineFeeder(_StepParser(), "y", broken_sink, stamp=True)
    ok.feed_bytes(b"step 1 energy 2\n")
    ok.close()
    assert "cannot record parsed y" in caplog.text


def test_feeder_cuts_endless_lines() -> None:
    got: list[str] = []

    class Collect:
        def feed(self, line: str) -> list[Metric | Event]:
            got.append(line)
            return []

        def close(self) -> list[Metric | Event]:
            return []

    feeder = logfollow.LineFeeder(Collect(), "x", lambda r: None, stamp=False)
    for _ in range(40):
        feeder.feed_bytes(b"x" * 65536)  # 2.5 MiB without a newline
    feeder.close()
    assert len(got) >= 2 and all(len(g) <= 2 * logfollow.MAX_LINE_BYTES for g in got)


# ------------------------------------------------------------------- liveness


def _record(status: Status) -> RunRecord:
    return RunRecord(
        run_id="01JDQ5Z8XK3M4N5P6Q7R8S9T0V",
        project="p",
        status=status,
        producer=Producer(name="sounding", version="0", mode="run"),
        model=ModelInfo(adapter="toy", adapter_version="0"),
        times=Times(created=datetime.now(timezone.utc)),
    )


def _beat(run_dir: Path, age_s: float, **data: object) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / heartbeat.FILENAME
    path.write_text(json.dumps(data))
    when = time.time() - age_s
    os.utime(path, (when, when))


def test_liveness(tmp_path: Path) -> None:
    host = heartbeat._hostname()
    assert heartbeat.liveness(_record(Status.FINISHED), tmp_path) is None
    _beat(tmp_path, 5, pid=os.getpid(), host=host, step=7)
    live = heartbeat.liveness(_record(Status.RUNNING), tmp_path)
    assert live is not None and not live.stale and live.step == 7
    _beat(tmp_path, 3 * 3600, pid=os.getpid(), host="another-node")
    live = heartbeat.liveness(_record(Status.RUNNING), tmp_path)
    assert live is not None and live.stale and live.reason == "no heartbeat for 3 h 0 min"
    dead = subprocess.Popen([PY, "-c", "pass"])
    dead.wait()
    _beat(tmp_path, 1, pid=dead.pid, host=host)
    live = heartbeat.liveness(_record(Status.RUNNING), tmp_path)
    assert live is not None and live.stale and live.reason == "its sounding process is gone"
    _beat(tmp_path, 1, pid=dead.pid, host="another-node")  # cannot check: trust the clock
    live = heartbeat.liveness(_record(Status.RUNNING), tmp_path)
    assert live is not None and not live.stale


def test_liveness_without_heartbeat_uses_the_record(tmp_path: Path) -> None:
    (tmp_path / "run.json").write_text("{}")
    old = time.time() - 86400 * 3
    os.utime(tmp_path / "run.json", (old, old))
    live = heartbeat.liveness(_record(Status.CREATED), tmp_path)
    assert live is not None and live.stale and live.reason == "no sign of life for 3 days"


def test_heartbeat_write_failure_is_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    beat = heartbeat.Heartbeat(tmp_path / "missing" / "dir")
    beat.beat()
    beat.beat()
    assert caplog.text.count("cannot write heartbeat") == 1
    beat.stop()


def test_ls_and_show_flag_stale_runs(tmp_path: Path) -> None:
    store = FileStore(tmp_path / "s")
    record = _record(Status.RUNNING)
    store.write_run(record)
    run_dir = store.run_dir("p", record.run_id)
    _beat(run_dir, 7200, pid=1, host="gone-node", step=1668, model_time_s=586800.0)
    env = {**os.environ, "SOUNDING_STORE": str(store.root)}
    ls = subprocess.run([PY, "-m", "sounding", "ls"], env=env, capture_output=True, text=True)
    assert "RUNNING?" in ls.stdout and "no sign of life" in ls.stderr
    show = subprocess.run(
        [PY, "-m", "sounding", "show", record.run_id], env=env, capture_output=True, text=True
    )
    assert "stale: no heartbeat for 2 h 0 min" in show.stdout
    assert "progress  step 1668, model day 6.79, last sign of life 2 h 0 min ago" in show.stdout
    (run_dir / "metrics.jsonl").write_text(
        '{"name":"ke","value":1.0,"step":1700,"model_time_s":604800.0}\n{"name":"ke","va'
    )  # newer than the heartbeat; the last line is still being written
    show = subprocess.run(
        [PY, "-m", "sounding", "show", record.run_id], env=env, capture_output=True, text=True
    )
    assert "progress  step 1700, model day 7.00" in show.stdout
