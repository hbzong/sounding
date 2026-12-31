# SPDX-License-Identifier: Apache-2.0
"""Tests for log capture (tee), replay and the resulting metrics/events/log files."""

from __future__ import annotations

import gzip
import json
import logging
import os
import pty
import select
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from sounding.adapters.base import (
    Event,
    LogSource,
    Metric,
    ParsedConfig,
    RunContext,
)
from sounding.adapters.generic import GenericAdapter
from sounding.core import lifecycle, logfollow
from sounding.core.models import RunRecord, Status
from sounding.store.filestore import FileStore

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = json.loads((ROOT / "spec" / "run-record.schema.json").read_text(encoding="utf-8"))
RECORD_VALIDATOR = Draft202012Validator(SCHEMA)
PY = sys.executable


def _def_validator(name: str) -> Draft202012Validator:
    return Draft202012Validator(
        {"$schema": SCHEMA["$schema"], "$defs": SCHEMA["$defs"], "$ref": f"#/$defs/{name}"}
    )


def _only_record(store: Path) -> RunRecord:
    records = list(FileStore(store).iter_runs())
    assert len(records) == 1
    return records[0]


def _run_dir(store: Path, record: RunRecord) -> Path:
    return FileStore(store).run_dir(record.project, record.run_id)


def _clean_env(store: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "PBS_", "LSB_"))}
    env["SOUNDING_STORE"] = str(store)
    return env


# --------------------------------------------------------------------- iter_lines


def test_iter_lines_handles_chunking_crlf_and_bad_utf8() -> None:
    text = "step 1 é\r\nstep 2\nlast".encode()
    chunks = [text[i : i + 3] for i in range(0, len(text), 3)]  # splits the é
    assert list(logfollow.iter_lines(iter(chunks))) == ["step 1 é", "step 2", "last"]
    assert list(logfollow.iter_lines(iter([b"a\xffb\n"]))) == ["a�b"]
    assert list(logfollow.iter_lines(iter([b"", b"\n\n"]))) == ["", ""]


# ------------------------------------------------------------------------ replay


class _FlakyParser:
    def __init__(self, fail_on: set[str]) -> None:
        self.fail_on = fail_on

    def feed(self, line: str) -> list[Any]:
        if line in self.fail_on:
            raise ValueError(f"cannot parse {line!r}")
        return [Metric(name="n", value=float(line)), "junk"]

    def close(self) -> list[Any]:
        return [Event(type="finished")]


def test_replay_skips_parser_errors(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = tmp_path / "stdout.log"
    path.write_text("1\nbad\n2\n")
    with caplog.at_level(logging.WARNING):
        out = list(logfollow.replay_log(path, _FlakyParser({"bad"}), "stdout"))
    assert [getattr(r, "value", None) for r in out] == [1.0, 2.0, None]  # junk filtered out
    assert isinstance(out[-1], Event)
    assert "log parser for stdout failed: ValueError" in caplog.text


def test_replay_gives_up_after_many_errors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "stdout.log"
    path.write_text("x\n" * 100 + "1\n")
    with caplog.at_level(logging.WARNING):
        out = list(logfollow.replay_log(path, _FlakyParser({"x"}), "stdout"))
    assert out == []
    assert "giving up parsing stdout" in caplog.text


def test_replay_reads_gzip(tmp_path: Path) -> None:
    raw = tmp_path / "stdout.log"
    raw.write_text("1\n2\n")
    stored = logfollow.compress_log(raw, tmp_path / "saved" / "stdout.log")
    assert stored.suffix in (".gz", ".zst")
    if stored.suffix == ".gz":
        assert gzip.decompress(stored.read_bytes()) == b"1\n2\n"
        assert len(list(logfollow.replay_log(stored, _FlakyParser(set()), "x"))) == 3


# ------------------------------------------------------------------ never block


class _SlowFile:
    def __init__(self) -> None:
        self.written = 0

    def write(self, data: bytes) -> None:
        time.sleep(0.05)
        self.written += len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


def test_log_writer_never_blocks_on_a_slow_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logfollow, "_QUEUE_CHUNKS", 4)
    writer = logfollow._LogWriter(tmp_path / "stdout.log")
    writer._fh.close()
    writer._fh = _SlowFile()  # type: ignore[assignment]
    start = time.monotonic()
    for _ in range(200):
        writer.put(b"x" * 1000)
    assert time.monotonic() - start < 0.5  # 200 x 50 ms would be 10 s if it blocked
    writer.close(timeout=2)
    assert writer.dropped_bytes > 0


def test_closed_reader_does_not_hang(tmp_path: Path) -> None:
    """`sounding run -- model | head -1`: the model must see a broken pipe, as without us."""
    script = "import sys\nwhile True:\n    print('line', flush=True)"
    proc = subprocess.Popen(
        [PY, "-m", "sounding", "run", "--", PY, "-c", script],
        cwd=tmp_path,
        env=_clean_env(tmp_path / "s"),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    assert proc.stdout.readline() == b"line\n"
    proc.stdout.close()
    proc.wait(timeout=30)  # would hang forever if the tee kept draining silently
    assert _only_record(tmp_path / "s").status in (Status.FAILED, Status.KILLED)


def test_background_process_holding_stdout_does_not_hang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(lifecycle, "STREAM_CLOSE_TIMEOUT_S", 0.5)
    script = "import subprocess; subprocess.Popen(['sleep', '3']); print('started')"
    start = time.monotonic()
    with caplog.at_level(logging.WARNING):
        result = lifecycle.run(
            [PY, "-c", script],
            store=FileStore(tmp_path / "s"),
            project="p",
            adapters=[GenericAdapter()],
            cwd=tmp_path,
            environ={},
        )
    assert result.exit_code == 0
    assert time.monotonic() - start < 2.5
    assert "still held open by a background process" in caplog.text


# ---------------------------------------------------------------- end to end


def test_generic_run_saves_exact_logs(tmp_path: Path) -> None:
    script = (
        "import sys; sys.stdout.buffer.write(b'out \\x00\\r\\nend'); sys.stderr.write('err\\n')"
    )
    proc = subprocess.run(
        [PY, "-m", "sounding", "run", "--", PY, "-c", script],
        cwd=tmp_path,
        env=_clean_env(tmp_path / "s"),
        capture_output=True,
    )
    assert proc.stdout == b"out \x00\r\nend" and proc.stderr == b"err\n"
    record = _only_record(tmp_path / "s")
    run_dir = _run_dir(tmp_path / "s", record)
    assert record.logs is not None
    by_role = {entry.role: entry for entry in record.logs}
    assert set(by_role) == {"stdout", "stderr"}
    for role, expected in (("stdout", proc.stdout), ("stderr", proc.stderr)):
        saved = run_dir / by_role[role].ref
        if saved.suffix == ".gz":
            assert gzip.decompress(saved.read_bytes()) == expected
    assert not (run_dir / "stdout.log").exists()  # raw copies removed after compression
    assert record.metrics_ref is None and record.events_ref is None  # generic: no parser
    assert list(RECORD_VALIDATOR.iter_errors(record.to_dict())) == []


def test_empty_stream_is_not_saved(tmp_path: Path) -> None:
    proc = subprocess.run(
        [PY, "-m", "sounding", "run", "--", PY, "-c", "print('only stdout')"],
        cwd=tmp_path,
        env=_clean_env(tmp_path / "s"),
        capture_output=True,
    )
    assert proc.returncode == 0
    record = _only_record(tmp_path / "s")
    assert [entry.role for entry in record.logs or []] == ["stdout"]
    assert not (_run_dir(tmp_path / "s", record) / "stderr.log").exists()


class _EnergyParser:
    """Understands 'step N energy X', 'Blowing-up' and 'FATAL msg'."""

    def __init__(self) -> None:
        self.step = 0

    def feed(self, line: str) -> list[Metric | Event]:
        parts = line.split()
        if parts[:1] == ["step"]:
            self.step = int(parts[1])
            return [Metric(name="energy", value=float(parts[3]), step=self.step)]
        if line.startswith("Blowing-up"):
            return [Event(type="blowup", step=self.step, message=line)]
        if line.startswith("FATAL"):
            return [
                Event(
                    type="fatal", message=line[6:], data={"bad": {1, 2}} if "set" in line else None
                )
            ]
        return []

    def close(self) -> list[Metric | Event]:
        return []


class _ToyModel(GenericAdapter):
    name = "toy"

    def detect(self, ctx: RunContext) -> float:
        return 0.9

    def log_sources(self, cfg: ParsedConfig) -> list[LogSource]:
        return [
            LogSource(role="stdout", kind="stdout"),
            LogSource(role="mirror", kind="file", path=Path("outputs/mirror.out")),
        ]

    def log_parser(self, cfg: ParsedConfig, source: LogSource) -> _EnergyParser:
        return _EnergyParser()


def _toy_run(tmp_path: Path, script: str) -> tuple[RunRecord, Path]:
    store = FileStore(tmp_path / "s")
    lifecycle.run(
        [PY, "-c", script],
        store=store,
        project="p",
        adapters=[_ToyModel()],
        cwd=tmp_path,
        environ={},
    )
    record = _only_record(tmp_path / "s")
    return record, store.run_dir("p", record.run_id)


def test_parsed_stdout_gives_metrics_events_and_status(tmp_path: Path) -> None:
    script = "print('step 1 energy 0.5'); print('step 2 energy nan'); print('Blowing-up: NaN')"
    record, run_dir = _toy_run(tmp_path, script)
    assert record.status is Status.BLOWUP  # from the parsed log, despite exit code 0
    assert record.status_detail is not None and record.status_detail.step == 2
    assert record.metrics_ref == PurePosixPath("metrics.jsonl")
    lines = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert [m["value"] for m in lines] == [0.5, None]
    assert lines[1]["nonfinite"] == "nan"
    assert record.times.started is not None and record.times.ended is not None
    stamped = [datetime.fromisoformat(m["time"].replace("Z", "+00:00")) for m in lines]
    assert all(record.times.started <= t <= record.times.ended for t in stamped)  # read live
    metric_validator, event_validator = _def_validator("metric"), _def_validator("event")
    assert all(metric_validator.is_valid(m) for m in lines)
    events = [json.loads(x) for x in (run_dir / "events.jsonl").read_text().splitlines()]
    assert [e["type"] for e in events] == ["blowup"] and all(
        event_validator.is_valid(e) for e in events
    )
    assert list(RECORD_VALIDATOR.iter_errors(record.to_dict())) == []


def test_model_written_log_file_is_parsed_and_kept(tmp_path: Path) -> None:
    script = (
        "import pathlib; d = pathlib.Path('outputs'); d.mkdir();"
        "(d / 'mirror.out').write_text('step 1 energy 1.0\\nFATAL bad bathymetry\\n')"
    )
    record, run_dir = _toy_run(tmp_path, script)
    assert record.status is Status.FAILED
    assert record.status_detail is not None and record.status_detail.message == "bad bathymetry"
    mirror = next(e for e in record.logs or [] if e.role == "mirror")
    assert mirror.source_path == PurePosixPath(tmp_path / "outputs" / "mirror.out")
    assert str(mirror.ref).startswith("logs/mirror.log")
    assert (run_dir / mirror.ref).is_file()
    assert (tmp_path / "outputs" / "mirror.out").is_file()  # the model's file is untouched
    assert list(RECORD_VALIDATOR.iter_errors(record.to_dict())) == []


def test_unencodable_event_is_dropped_not_fatal(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        record, _ = _toy_run(tmp_path, "print('FATAL with a set')")
    assert record.status is Status.FAILED
    assert "dropping unencodable Event" in caplog.text


# ------------------------------------------------------------------------ pty


def _run_in_pty(argv: list[str], env: dict[str, str], cwd: Path) -> bytes:
    """Run argv with stdout/stderr on a fresh pseudo-terminal; return what it printed."""
    master, slave = pty.openpty()
    proc = subprocess.Popen(
        argv, stdout=slave, stderr=slave, stdin=subprocess.DEVNULL, env=env, cwd=cwd
    )
    os.close(slave)
    out = b""
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        ready, _, _ = select.select([master], [], [], 0.1)
        if ready:
            try:
                chunk = os.read(master, 65536)
            except OSError:
                break
            if not chunk:
                break
            out += chunk
        elif proc.poll() is not None:
            break
    proc.wait(timeout=30)
    os.close(master)
    return out


@pytest.mark.skipif(not sys.platform.startswith(("linux", "darwin")), reason="needs pty")
def test_terminal_stays_a_terminal_and_bytes_are_unchanged(tmp_path: Path) -> None:
    script = (
        "import sys; print(sys.stdout.isatty(), sys.stderr.isatty());"
        "print('a\\tb'); sys.stderr.write('err\\n')"
    )
    env = _clean_env(tmp_path / "s")
    direct = _run_in_pty([PY, "-c", script], env, tmp_path)
    wrapped = _run_in_pty([PY, "-m", "sounding", "run", "--", PY, "-c", script], env, tmp_path)
    assert direct.startswith(b"True True")
    assert sorted(wrapped.splitlines()) == sorted(direct.splitlines())
    record = _only_record(tmp_path / "s")
    run_dir = _run_dir(tmp_path / "s", record)
    stdout_log = next(e for e in record.logs or [] if e.role == "stdout")
    if stdout_log.ref.suffix == ".gz":  # saved without the terminal's \r\n translation
        assert gzip.decompress((run_dir / stdout_log.ref).read_bytes()) == b"True True\na\tb\n"


def test_threads_do_not_leak(tmp_path: Path) -> None:
    before = {t.name for t in threading.enumerate()}
    lifecycle.run(
        [PY, "-c", "print('x')"],
        store=FileStore(tmp_path / "s"),
        project="p",
        adapters=[GenericAdapter()],
        cwd=tmp_path,
        environ={},
    )
    leaked = {t.name for t in threading.enumerate()} - before
    assert not {n for n in leaked if n.startswith("sounding-")}
