# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic helpers for interpreting a wrapped command line."""

from __future__ import annotations

import os
import shutil
from collections.abc import Sequence
from pathlib import Path

LAUNCHERS = frozenset(
    {"mpirun", "mpiexec", "mpiexec.hydra", "srun", "aprun", "ibrun", "jsrun", "orterun", "prun"}
)

#: Programs that run another command unchanged (``timeout 600 mpirun ...``). Like
#: launchers, they are looked past when finding the model executable.
WRAPPERS = frozenset(
    {"timeout", "time", "nice", "ionice", "env", "nohup", "stdbuf", "numactl", "taskset", "chrt"}
)


def _resolve_executable(token: str, cwd: Path) -> Path | None:
    if "/" in token:
        path = Path(token) if Path(token).is_absolute() else cwd / token
        if path.is_file() and os.access(path, os.X_OK):
            return path.resolve()
        return None
    found = shutil.which(token)
    return Path(found).resolve() if found else None


def find_executable(cmd: Sequence[str], cwd: Path) -> Path | None:
    """The program a command line actually runs, looking past MPI/scheduler launchers
    and wrappers.

    ``srun -n 8 ./romsM ocean.in`` -> ``<cwd>/romsM``; ``timeout 600 mpirun -np 8
    pschism_TVD-VL 4`` -> ``pschism_TVD-VL``. After a launcher or wrapper, the first
    argument that is an executable file and not another launcher or wrapper is taken
    (their options and values are skipped because they are not executable files).
    """
    if not cmd:
        return None
    skip = LAUNCHERS | WRAPPERS
    if Path(cmd[0]).name not in skip:
        return _resolve_executable(cmd[0], cwd)
    for token in cmd[1:]:
        if token.startswith("-") or "=" in token:  # options; env's NAME=value
            continue
        exe = _resolve_executable(token, cwd)
        if exe is not None and Path(token).name not in skip:
            return exe
    return None


def launcher_args(cmd: Sequence[str]) -> Sequence[str]:
    """``cmd`` from its first MPI/scheduler launcher on (wrappers before it dropped), or
    an empty sequence if there is no launcher before the first other program."""
    for i, token in enumerate(cmd):
        name = Path(token).name
        if name in LAUNCHERS:
            return cmd[i:]
        if name not in WRAPPERS and not token.startswith("-") and not token.isdigit():
            if "=" in token:  # env NAME=value
                continue
            return ()
    return ()


def launcher_ntasks(cmd: Sequence[str], cwd: Path) -> int | None:
    """Number of MPI tasks a launcher at the front of ``cmd`` starts (``-np 8``,
    ``-n 8``, ``--ntasks=8``), or None. Options after the model executable are the
    model's own and are not read."""
    args = launcher_args(cmd)
    if not args:
        return None
    # mpirun's -c is a synonym for -np; srun's -c is CPUs per task
    short = ("-n",) if Path(args[0]).name == "srun" else ("-n", "-np", "-c")
    long = ("--n", "--np", "--ntasks")
    for i, token in enumerate(args[1:], start=1):
        name, eq, value = token.partition("=")
        if eq and name in long:
            return int(value) if value.isdigit() else None
        if token in short or token in long:
            following = args[i + 1] if i + 1 < len(args) else ""
            return int(following) if following.isdigit() else None
        program = not token.startswith("-") and Path(token).name not in LAUNCHERS | WRAPPERS
        if program and not token.isdigit() and _resolve_executable(token, cwd):
            return None  # reached the model
    return None
