# SPDX-License-Identifier: Apache-2.0
"""Entry point for the ``sounding`` command."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import re
import signal
import sys
from collections import deque
from collections.abc import Sequence
from pathlib import Path

from sounding import __version__
from sounding.core import lifecycle
from sounding.core.configdiff import diff_configs
from sounding.core.logfollow import LOG_SUFFIXES, LogUnreadable, open_log
from sounding.core.models import RunRecord, format_timestamp
from sounding.core.registry import load_adapters
from sounding.store.base import RunNotFound
from sounding.store.filestore import STORE_ENV, FileStore

DEFAULT_PROJECT = "default"
_PROJECT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_TAG_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")


def _project(value: str) -> str:
    if not _PROJECT_RE.match(value):
        raise argparse.ArgumentTypeError(
            f"invalid project name {value!r}: use letters, digits, '.', '_' or '-'"
        )
    return value


def _tag(value: str) -> tuple[str, str]:
    key, _, val = value.partition("=")
    if not _TAG_KEY_RE.match(key):
        raise argparse.ArgumentTypeError(f"invalid tag {value!r}: expected KEY or KEY=VALUE")
    return key, val


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sounding",
        description="Lightweight experiment tracking for ocean models.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--store",
        type=Path,
        help=f"store directory (default: ${STORE_ENV}, else ./.sounding)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="show informational logs")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    run = sub.add_parser(
        "run",
        help="run a model command and record it",
        description="Run COMMAND unchanged and record the run. "
        "Example: sounding run -p wc13 -- srun ./romsM roms_wc13.in",
    )
    run.add_argument("-p", "--project", type=_project, default=DEFAULT_PROJECT)
    run.add_argument("-n", "--name", help="human-readable label for the run")
    run.add_argument("-t", "--tag", type=_tag, action="append", default=[], metavar="KEY[=VALUE]")
    run.add_argument("--adapter", help="force a model adapter instead of auto-detection")
    run.add_argument(
        "--full-hash",
        action="store_true",
        help="hash inputs and outputs completely (slow for large files; default: sampled)",
    )
    run.add_argument("cmd", nargs=argparse.REMAINDER, metavar="-- COMMAND ...")

    ls = sub.add_parser("ls", help="list recorded runs, newest first")
    ls.add_argument("-p", "--project", type=_project)
    ls.add_argument("--json", action="store_true", help="one JSON record per line")

    show = sub.add_parser("show", help="show one run")
    show.add_argument("run_id", help="run id, or a unique prefix or suffix of it")
    show.add_argument("--json", action="store_true", help="print the full run.json")

    diff = sub.add_parser(
        "diff",
        help="show differences between the config files of two runs",
        description="Unified diff of the config files of RUN_A and RUN_B, paired by role. "
        "Exit status: 0 if identical, 1 if different, 2 on error.",
    )
    diff.add_argument("run_a", help="run id, or a unique prefix or suffix of it")
    diff.add_argument("run_b", help="run id, or a unique prefix or suffix of it")
    diff.add_argument("--stat", action="store_true", help="list files and their status only")

    logs = sub.add_parser(
        "logs",
        help="print a saved log of a run (default: stdout)",
        description="Print a log saved with a run, decompressed. Default: the model's stdout.",
    )
    logs.add_argument("run_id", help="run id, or a unique prefix or suffix of it")
    which = logs.add_mutually_exclusive_group()
    which.add_argument("--stderr", action="store_true", help="print stderr instead")
    which.add_argument("--role", help="print another saved log, e.g. a model-written file")
    logs.add_argument("-n", "--tail", type=int, metavar="N", help="print only the last N lines")
    logs.add_argument("--path", action="store_true", help="print the log's path, not its content")
    logs.add_argument("--list", action="store_true", help="list the saved logs of the run")
    return parser


def _store(args: argparse.Namespace) -> FileStore:
    return FileStore(args.store) if args.store else FileStore.default(Path.cwd())


def _cmd_run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("run: no command given (usage: sounding run [options] -- COMMAND ...)")
    try:
        store: FileStore | None = _store(args)
        adapters = load_adapters()
    except Exception as exc:  # never block the model over sounding problems
        logging.getLogger("sounding").warning("setup failed (%s); running unrecorded", exc)
        store, adapters = None, []
    result = lifecycle.run(
        cmd,
        store=store,
        project=args.project,
        name=args.name,
        tags=dict(args.tag) or None,
        adapters=adapters,
        adapter_name=args.adapter,
        fingerprint_tier=2 if args.full_hash else 1,
    )
    if result.signal is not None:
        # Die from the same signal, so our parent (shell, Slurm) sees what the child did.
        sys.stdout.flush()
        sys.stderr.flush()
        with contextlib.suppress(OSError, ValueError):  # SIGKILL/SIGSTOP cannot be reset
            signal.signal(result.signal, signal.SIG_DFL)
        with contextlib.suppress(OSError):
            os.kill(os.getpid(), result.signal)
    return result.exit_code  # 128 + signal if we are still alive (shell convention)


def _short_time(record: RunRecord) -> str:
    return record.times.created.strftime("%Y-%m-%d %H:%M")


def _cmd_ls(args: argparse.Namespace) -> int:
    store = _store(args)
    records = list(store.iter_runs(args.project))
    if args.json:
        for record in records:
            print(json.dumps(record.to_dict(), ensure_ascii=False))
        return 0
    if not records:
        print(f"no runs in {store.root}", file=sys.stderr)
        return 0
    rows = [("RUN ID", "STATUS", "PROJECT", "ADAPTER", "CREATED (UTC)", "NAME")]
    rows += [
        (r.run_id, r.status.value, r.project, r.model.adapter, _short_time(r), r.name or "")
        for r in records
    ]
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]) - 1)]
    for row in rows:
        print(
            "  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=False)) + "  " + row[-1]
        )
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    store = _store(args)
    try:
        record = store.find_run(args.run_id)
    except RunNotFound as exc:
        print(f"sounding: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(record.to_json(), end="")
        return 0
    ex, t = record.execution, record.times
    lines = [
        f"run       {record.run_id}" + (f"  ({record.name})" if record.name else ""),
        f"project   {record.project}",
        f"status    {record.status.value}"
        + (
            f"  ({record.status_detail.message})"
            if record.status_detail and record.status_detail.message
            else ""
        ),
        f"model     {record.model.adapter} {record.model.adapter_version}",
        f"created   {format_timestamp(t.created)}",
    ]
    if t.wall_s is not None:
        lines.append(f"wall time {t.wall_s:.1f} s")
    if ex is not None:
        if ex.command:
            lines.append(f"command   {' '.join(ex.command)}")
        if ex.cwd:
            lines.append(f"cwd       {ex.cwd}")
        if ex.host:
            lines.append(f"host      {ex.host}")
        if ex.scheduler and ex.scheduler.job_id:
            lines.append(f"job       {ex.scheduler.type} {ex.scheduler.job_id}")
        if ex.exit_code is not None or ex.signal:
            lines.append(f"exit      {ex.exit_code if ex.exit_code is not None else ex.signal}")
    if record.tags:
        lines.append(
            "tags      " + ", ".join(f"{k}={v}" if v else k for k, v in record.tags.items())
        )
    if record.build and record.build.executable:
        lines.append(f"exe       {record.build.executable.path}")
    for label, refs in (("configs", record.config.files if record.config else []),):
        for f in refs:
            note = "" if f.active else "  (inactive)"
            if f.active and not f.exists:
                note = "  (missing)"
            lines.append(f"{label:9} {f.role}: {f.path or '<stdin>'}{note}")
    for label, frefs in (("inputs", record.inputs or []), ("outputs", record.outputs or [])):
        for r in frefs:
            mark = "" if r.exists else "  (missing)"
            lines.append(
                f"{label:9} {r.role}: {r.path}{'/' + r.pattern if r.pattern else ''}{mark}"
            )
    print("\n".join(lines))
    return 0


_STATUS_WORDS = {
    "same": "identical",
    "changed": "changed",
    "only_a": "only in A",
    "only_b": "only in B",
    "unknown": "cannot compare",
}


def _cmd_diff(args: argparse.Namespace) -> int:
    store = _store(args)
    try:
        a, b = store.find_run(args.run_a), store.find_run(args.run_b)
    except RunNotFound as exc:
        print(f"sounding: {exc}", file=sys.stderr)
        return 2
    print(f"A {a.run_id}" + (f"  ({a.name})" if a.name else ""))
    print(f"B {b.run_id}" + (f"  ({b.name})" if b.name else ""))
    pairs = list(diff_configs(a, b, store.read_blob))
    if not pairs:
        print("neither run recorded config files")
        return 0
    width = max(len(p.role) for p in pairs)
    differs = False
    for pair in pairs:
        f = pair.a or pair.b
        path = (str(f.path) if f and f.path else "<stdin>") if f else ""
        note = f" ({pair.reason})" if pair.reason else ""
        print(f"  {pair.role:{width}}  {_STATUS_WORDS[pair.status]:14}  {path}{note}")
        differs = differs or pair.status != "same"
    if not args.stat:
        for pair in pairs:
            if pair.diff:
                print()
                for line in pair.diff:
                    sys.stdout.write(line if line.endswith("\n") else line + "\n")
    return 1 if differs else 0


def _log_paths(run_dir: Path, record: RunRecord) -> dict[str, Path]:
    """Saved logs by role. A run killed before post-run has uncompressed logs that its
    record may not list yet, so also look for ``stdout.log`` / ``stderr.log`` (+ suffix)."""
    found: dict[str, Path] = {}
    for log in record.logs or []:
        path = run_dir / log.ref
        if path.is_file():
            found[log.role] = path
    for role in ("stdout", "stderr"):
        if role not in found:
            for suffix in LOG_SUFFIXES:
                path = run_dir / f"{role}.log{suffix}"
                if path.is_file():
                    found[role] = path
                    break
    return found


def _cmd_logs(args: argparse.Namespace) -> int:
    store = _store(args)
    try:
        record = store.find_run(args.run_id)
    except RunNotFound as exc:
        print(f"sounding: {exc}", file=sys.stderr)
        return 1
    run_dir = store.run_dir(record.project, record.run_id)
    paths = _log_paths(run_dir, record)
    if args.list:
        for role, path in paths.items():
            print(f"{role:12} {path}")
        return 0
    role = args.role or ("stderr" if args.stderr else "stdout")
    path = paths.get(role)
    if path is None:
        have = ", ".join(paths) or "none"
        print(
            f"sounding: run {record.run_id} has no saved {role} log (saved: {have})",
            file=sys.stderr,
        )
        return 1
    if args.path:
        print(path)
        return 0
    out = sys.stdout.buffer
    try:
        with open_log(path) as fh:
            if args.tail is not None:
                out.writelines(deque(fh, maxlen=max(args.tail, 0)))
            else:
                while chunk := fh.read(1 << 16):
                    out.write(chunk)
        out.flush()
    except LogUnreadable as exc:
        print(f"sounding: {exc}", file=sys.stderr)
        return 1
    except BrokenPipeError:  # `sounding logs ID | head`
        with contextlib.suppress(OSError):
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    except (OSError, EOFError) as exc:  # truncated .gz of a run that was killed mid-write
        print(f"sounding: cannot read {path}: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        format="sounding: %(levelname)s: %(message)s",
        level=logging.INFO if args.verbose else logging.WARNING,
        stream=sys.stderr,
    )
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "run":
        return _cmd_run(args, parser)
    if args.command == "ls":
        return _cmd_ls(args)
    if args.command == "show":
        return _cmd_show(args)
    if args.command == "diff":
        return _cmd_diff(args)
    if args.command == "logs":
        return _cmd_logs(args)
    parser.error(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
