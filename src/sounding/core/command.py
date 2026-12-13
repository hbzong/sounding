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


def _resolve_executable(token: str, cwd: Path) -> Path | None:
    if "/" in token:
        path = Path(token) if Path(token).is_absolute() else cwd / token
        if path.is_file() and os.access(path, os.X_OK):
            return path.resolve()
        return None
    found = shutil.which(token)
    return Path(found).resolve() if found else None


def find_executable(cmd: Sequence[str], cwd: Path) -> Path | None:
    """The program a command line actually runs, looking past MPI/scheduler launchers.

    ``srun -n 8 ./romsM ocean.in`` -> ``<cwd>/romsM``. After a launcher, the first
    argument that is an executable file is taken (launcher options and their values are
    skipped because they are not executable files).
    """
    if not cmd:
        return None
    if Path(cmd[0]).name not in LAUNCHERS:
        return _resolve_executable(cmd[0], cwd)
    for token in cmd[1:]:
        if token.startswith("-"):
            continue
        exe = _resolve_executable(token, cwd)
        if exe is not None and Path(token).name not in LAUNCHERS:
            return exe
    return None
