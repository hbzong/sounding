# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for ``sounding run``, including the never-break-the-run guarantee."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from sounding.adapters.base import (
    ConfigFile,
    Event,
    FileRef,
    ParsedConfig,
    PostRunReport,
    RunContext,
    RunOutcome,
)
from sounding.adapters.generic import GenericAdapter
from sounding.core import lifecycle
from sounding.core.models import RunRecord, Status
from sounding.store.filestore import FileStore

ROOT = Path(__file__).resolve().parent.parent
VALIDATOR = Draft202012Validator(
    json.loads((ROOT / "spec" / "run-record.schema.json").read_text(encoding="utf-8"))
)
PY = sys.executable


def _cli(
    args: list[str],
    store: Path,
    cwd: Path,
    *,
    env: dict[str, str] | None = None,
    stdin: Any = subprocess.DEVNULL,
) -> subprocess.CompletedProcess[bytes]:
    full_env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "PBS_", "LSB_"))}
    full_env["SOUNDING_STORE"] = str(store)
    full_env.update(env or {})
    return subprocess.run(
        [PY, "-m", "sounding", *args],
        cwd=cwd,
        env=full_env,
        capture_output=True,
        stdin=stdin,
        timeout=60,
    )


def _only_record(store: Path) -> RunRecord:
    records = list(FileStore(store).iter_runs())
    assert len(records) == 1, records
    return records[0]


def _assert_valid(record: RunRecord) -> None:
    errors = [e.message for e in VALIDATOR.iter_errors(record.to_dict())]
    assert errors == []


# ------------------------------------------------------------ pass-through basics


@pytest.mark.parametrize("code", [0, 1, 3, 255])
def test_exit_code_is_passed_through(tmp_path: Path, code: int) -> None:
    proc = _cli(["run", "--", PY, "-c", f"raise SystemExit({code})"], tmp_path / "s", tmp_path)
    assert proc.returncode == code
    record = _only_record(tmp_path / "s")
    assert record.status is (Status.FINISHED if code == 0 else Status.FAILED)
    assert record.execution is not None and record.execution.exit_code == code
    _assert_valid(record)


def test_output_is_byte_identical(tmp_path: Path) -> None:
    script = (
        "import sys; sys.stdout.buffer.write(b'\\x00step 1\\r\\nno newline');"
        "sys.stderr.buffer.write(b'warn\\n\\xff')"
    )
    direct = subprocess.run([PY, "-c", script], capture_output=True)
    wrapped = _cli(["run", "--", PY, "-c", script], tmp_path / "s", tmp_path)
    assert (wrapped.stdout, wrapped.stderr) == (direct.stdout, direct.stderr)


def test_stdin_reaches_the_model_and_is_recorded(tmp_path: Path) -> None:
    config = tmp_path / "ocean.in"
    config.write_text("TITLE = test\nNtimes == 10\n")
    with config.open("rb") as fh:
        proc = _cli(["run", "--", "cat"], tmp_path / "s", tmp_path, stdin=fh)
    assert proc.stdout == config.read_bytes()
    record = _only_record(tmp_path / "s")
    if sys.platform in ("linux", "darwin"):
        assert record.execution is not None
        assert record.execution.stdin == PurePosixPath(config.resolve())


def test_record_contents(tmp_path: Path) -> None:
    proc = _cli(
        ["run", "-p", "wc13", "-n", "cycle 2", "-t", "exp=base", "-t", "reviewed", "--", "true"],
        tmp_path / "s",
        tmp_path,
        env={"SLURM_JOB_ID": "4417203", "OMP_NUM_THREADS": "1", "MY_SECRET": "x"},
    )
    assert proc.returncode == 0, proc.stderr
    r = _only_record(tmp_path / "s")
    assert (r.project, r.name, r.tags) == ("wc13", "cycle 2", {"exp": "base", "reviewed": ""})
    assert r.model.adapter == "generic" and r.status is Status.FINISHED
    assert r.times.started is not None and r.times.ended is not None and r.times.wall_s is not None
    ex = r.execution
    assert ex is not None and ex.command == ["true"] and ex.cwd == PurePosixPath(tmp_path)
    assert ex.scheduler is not None and ex.scheduler.job_id == "4417203"
    assert ex.env is not None and ex.env["OMP_NUM_THREADS"] == "1" and "MY_SECRET" not in ex.env
    assert r.build is not None and r.build.executable is not None
    assert r.build.executable.fingerprint is not None
    _assert_valid(r)


def test_command_not_found(tmp_path: Path) -> None:
    proc = _cli(["run", "--", "no-such-model-xyz"], tmp_path / "s", tmp_path)
    assert proc.returncode == 127
    assert b"no-such-model-xyz: command not found" in proc.stderr
    record = _only_record(tmp_path / "s")
    assert record.status is Status.FAILED
    _assert_valid(record)


def test_run_requires_a_command(tmp_path: Path) -> None:
    proc = _cli(["run", "--"], tmp_path / "s", tmp_path)
    assert proc.returncode == 2 and b"no command given" in proc.stderr


# ---------------------------------------------------------------------- signals


def test_child_killed_by_signal(tmp_path: Path) -> None:
    script = "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"
    proc = _cli(["run", "--", PY, "-c", script], tmp_path / "s", tmp_path)
    assert proc.returncode == -signal.SIGKILL  # we die the same way as the child
    record = _only_record(tmp_path / "s")
    assert record.status is Status.KILLED
    assert record.execution is not None and record.execution.signal == "SIGKILL"
    _assert_valid(record)


def _start_and_sigterm(tmp_path: Path, env: dict[str, str]) -> tuple[int, RunRecord]:
    store = tmp_path / "s"
    full_env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "PBS_", "LSB_"))}
    full_env.update(env, SOUNDING_STORE=str(store))
    proc = subprocess.Popen(
        [PY, "-m", "sounding", "run", "--", PY, "-c", "import time; time.sleep(60)"],
        cwd=tmp_path,
        env=full_env,
    )
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:  # wait until the child is running
        records = list(FileStore(store).iter_runs())
        if records and records[0].status is Status.RUNNING:
            break
        time.sleep(0.05)
    else:
        proc.kill()
        pytest.fail("run never reached RUNNING")
    proc.send_signal(signal.SIGTERM)
    return proc.wait(timeout=30), _only_record(store)


def test_sigterm_is_forwarded(tmp_path: Path) -> None:
    returncode, record = _start_and_sigterm(tmp_path, {})
    assert returncode == -signal.SIGTERM
    assert record.status is Status.KILLED
    assert record.execution is not None and record.execution.signal == "SIGTERM"
    _assert_valid(record)


def test_sigterm_under_slurm_is_timeout(tmp_path: Path) -> None:
    returncode, record = _start_and_sigterm(tmp_path, {"SLURM_JOB_ID": "77"})
    assert returncode == -signal.SIGTERM
    assert record.status is Status.TIMEOUT
    _assert_valid(record)


def test_scheduler_sigterm_records_timeout_before_exit(tmp_path: Path) -> None:
    """At a time limit Slurm may SIGKILL sounding soon after SIGTERM (when the batch
    shell exits): the record must already say TIMEOUT by then."""
    store = tmp_path / "s"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "PBS_", "LSB_"))}
    env.update(SLURM_JOB_ID="78", SOUNDING_STORE=str(store))
    pid_file = tmp_path / "model.pid"
    model = (
        "import os, signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(60)"
    )
    proc = subprocess.Popen(
        [PY, "-m", "sounding", "run", "--", PY, "-c", model, str(pid_file)],
        cwd=tmp_path,
        env=env,
    )
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            records = list(FileStore(store).iter_runs())
            if records and records[0].status is Status.RUNNING:
                break
            time.sleep(0.05)
        proc.send_signal(signal.SIGTERM)  # the model ignores it and keeps running
        while time.monotonic() < deadline:
            if _only_record(store).status is Status.TIMEOUT:
                break
            time.sleep(0.05)
        record = _only_record(store)
        assert record.status is Status.TIMEOUT and record.times.ended is not None
        _assert_valid(record)
    finally:  # SIGKILL both, as Slurm does after KillWait
        with contextlib.suppress(OSError, ValueError):
            os.kill(int(pid_file.read_text()), signal.SIGKILL)
        proc.kill()
        proc.wait(timeout=30)


# ---------------------------------------------------- never break the model run


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores modes")
def test_read_only_store_does_not_affect_the_run(tmp_path: Path) -> None:
    store = tmp_path / "s"
    store.mkdir()
    store.chmod(0o500)
    try:
        proc = _cli(
            ["run", "--", PY, "-c", "print('model output'); raise SystemExit(4)"], store, tmp_path
        )
    finally:
        store.chmod(0o700)
    assert proc.returncode == 4
    assert proc.stdout == b"model output\n"
    assert b"cannot write the run record" in proc.stderr
    assert proc.stderr.count(b"cannot write the run record") == 1  # warned once


class _ExplodingAdapter(GenericAdapter):
    """Every hook fails."""

    name = "exploding"

    def discover_config(self, ctx: RunContext) -> list[ConfigFile]:
        raise RuntimeError("discover_config boom")

    def parse_config(self, ctx: RunContext, files: list[ConfigFile]) -> ParsedConfig:
        raise RuntimeError("parse_config boom")

    def post_run(self, cfg: ParsedConfig, outcome: RunOutcome) -> PostRunReport:
        raise RuntimeError("post_run boom")

    def detect(self, ctx: RunContext) -> float:
        return 1.0


def test_failing_adapter_does_not_affect_the_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str]
) -> None:
    store = FileStore(tmp_path / "s")
    with caplog.at_level(logging.WARNING):
        result = lifecycle.run(
            [PY, "-c", "print('still runs'); raise SystemExit(2)"],
            store=store,
            project="p",
            adapters=[GenericAdapter(), _ExplodingAdapter()],
            cwd=tmp_path,
            environ={},
        )
    assert result.exit_code == 2
    assert capfd.readouterr().out == "still runs\n"
    assert "discover_config failed" in caplog.text and "parse_config failed" in caplog.text
    record = _only_record(tmp_path / "s")
    assert record.model.adapter == "exploding" and record.status is Status.FAILED
    _assert_valid(record)


class _ToyAdapter(GenericAdapter):
    """Config + input + fileset output + a fatal event despite exit code 0."""

    name = "toy"

    def detect(self, ctx: RunContext) -> float:
        return 0.9

    def discover_config(self, ctx: RunContext) -> list[ConfigFile]:
        return [
            ConfigFile(role="main", path=PurePosixPath(ctx.cwd / "toy.cfg")),
            ConfigFile(role="big", path=PurePosixPath(ctx.cwd / "big.cfg")),
            ConfigFile(role="biology", path=PurePosixPath(ctx.cwd / "bio.in"), active=False),
        ]

    def discover_inputs(self, cfg: ParsedConfig) -> list[FileRef]:
        return [
            FileRef(role="grid", path=PurePosixPath("grid.nc"), direction="in", exists=False),
            FileRef(role="ini", path=PurePosixPath("missing.nc"), direction="in", exists=False),
        ]

    def post_run(self, cfg: ParsedConfig, outcome: RunOutcome) -> PostRunReport:
        out = PurePosixPath(cfg.context.cwd / "outputs")
        return PostRunReport(
            outputs=[
                FileRef(
                    role="his",
                    kind="fileset",
                    path=out,
                    pattern="his_*.nc",
                    direction="out",
                    exists=False,
                )
            ],
            events=[Event(type="fatal", message="see Errfile")],
        )


def test_adapter_results_are_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "toy.cfg").write_text("NX = 10\n")
    (tmp_path / "big.cfg").write_text("x" * 2048)
    (tmp_path / "grid.nc").write_bytes(b"\x89HDF" + b"\0" * 100)
    monkeypatch.setattr(lifecycle, "CONFIG_BLOB_MAX_BYTES", 1024)
    store = FileStore(tmp_path / "s")
    script = (
        "import pathlib; d = pathlib.Path('outputs'); d.mkdir();"
        "[(d / f'his_{i:04d}.nc').write_bytes(b'x' * 10) for i in range(3)]"
    )
    result = lifecycle.run(
        [PY, "-c", script],
        store=store,
        project="p",
        adapters=[_ToyAdapter()],
        cwd=tmp_path,
        environ={},
    )
    assert result.exit_code == 0
    r = _only_record(tmp_path / "s")
    assert r.status is Status.FAILED  # fatal event wins over exit code 0
    assert r.status_detail is not None and r.status_detail.message == "see Errfile"
    assert r.config is not None
    main, big, bio = r.config.files
    assert main.blob is not None and store.read_blob(main.blob) == b"NX = 10\n"
    assert big.blob is None and big.fingerprint is not None and big.size == 2048
    assert bio.exists is False and bio.active is False
    assert r.inputs is not None
    grid, ini = r.inputs
    assert (
        grid.exists
        and grid.fingerprint is not None
        and grid.path == PurePosixPath(tmp_path / "grid.nc")
    )
    assert not ini.exists and ini.fingerprint is None
    assert r.outputs is not None and r.outputs[0].count == 3 and r.outputs[0].exists
    _assert_valid(r)


def test_unwritable_store_object_still_runs(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    class BrokenStore:
        def put_blob(self, data: bytes) -> str:
            raise OSError("disk quota exceeded")

        def write_run(self, record: RunRecord) -> None:
            raise OSError("disk quota exceeded")

    result = lifecycle.run(
        [PY, "-c", "print('ok')"],
        store=BrokenStore(),  # type: ignore[arg-type]
        project="p",
        adapters=[_ToyAdapter()],
        cwd=tmp_path,
        environ={},
    )
    assert result.exit_code == 0 and capfd.readouterr().out == "ok\n"


# ------------------------------------------------------------------------ ls/show


def test_ls_and_show(tmp_path: Path) -> None:
    store = tmp_path / "s"
    assert _cli(["run", "-p", "demo", "-n", "first", "--", "true"], store, tmp_path).returncode == 0
    listing = _cli(["ls"], store, tmp_path)
    assert listing.returncode == 0
    lines = listing.stdout.decode().splitlines()
    assert lines[0].split()[:3] == ["RUN", "ID", "STATUS"] and "first" in lines[1]
    run_id = lines[1].split()[0]
    shown = _cli(["show", run_id[-6:]], store, tmp_path)
    assert shown.returncode == 0 and f"run       {run_id}  (first)" in shown.stdout.decode()
    as_json = json.loads(_cli(["show", run_id, "--json"], store, tmp_path).stdout)
    assert as_json["run_id"] == run_id
    missing = _cli(["show", "ZZZZZZ"], store, tmp_path)
    assert missing.returncode == 1 and b"no run matches" in missing.stderr
    assert _cli(["ls"], tmp_path / "empty", tmp_path).stderr.startswith(b"no runs in")


def test_logs(tmp_path: Path) -> None:
    store = tmp_path / "s"
    model = "import sys; print('\\n'.join(map(str, range(1, 101)))); print('oops', file=sys.stderr)"
    assert _cli(["run", "--", PY, "-c", model], store, tmp_path).returncode == 0
    run_id = _only_record(store).run_id
    out = _cli(["logs", run_id[-6:]], store, tmp_path)
    assert out.returncode == 0 and out.stdout.decode().splitlines() == [
        str(i) for i in range(1, 101)
    ]
    assert _cli(["logs", run_id, "-n", "2"], store, tmp_path).stdout == b"99\n100\n"
    assert _cli(["logs", run_id, "--stderr"], store, tmp_path).stdout == b"oops\n"
    path = Path(_cli(["logs", run_id, "--path"], store, tmp_path).stdout.decode().strip())
    assert path.name.startswith("stdout.log.") and path.is_file()  # compressed
    listed = _cli(["logs", run_id, "--list"], store, tmp_path).stdout.decode()
    assert [line.split()[0] for line in listed.splitlines()] == ["stdout", "stderr"]
    missing = _cli(["logs", run_id, "--role", "mirror"], store, tmp_path)
    assert missing.returncode == 1 and b"saved: stdout, stderr" in missing.stderr


def test_logs_of_an_unfinished_run(tmp_path: Path) -> None:
    """A run killed before post-run keeps an uncompressed log its record does not list."""
    store = tmp_path / "s"
    assert _cli(["run", "--", PY, "-c", "print('hi')"], store, tmp_path).returncode == 0
    record = _only_record(store)
    run_dir = FileStore(store).run_dir(record.project, record.run_id)
    for f in run_dir.glob("std*.log.*"):
        f.unlink()
    (run_dir / "stdout.log").write_bytes(b"partial\n")
    record.logs = None
    FileStore(store).write_run(record)
    assert _cli(["logs", record.run_id], store, tmp_path).stdout == b"partial\n"
