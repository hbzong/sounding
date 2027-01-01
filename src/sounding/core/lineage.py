# SPDX-License-Identifier: Apache-2.0
"""Resolving lineage hints to runs.

An adapter says "this run restarts from ``ocean_rst.nc``" (a :class:`LineageHint`). The
core fingerprints that file *before* the model runs (the run may overwrite it) and,
after the run, looks for earlier runs in the store that wrote a file with the same
content. The newest such run is linked (``resolved_by: "fingerprint"``); without one the
link keeps only the path.

Two fingerprints match when they are comparable and equal:

- tier 1 vs tier 1: same algorithm, same sampling, same size and digest;
- tier 2 vs tier 2: same algorithm, same size and digest;
- otherwise (tier 0 on either side, or tier 1 vs tier 2): same path, size and mtime.
  The file was not touched since the earlier run recorded it.

Content matches do not need the same path: a restart file copied to another
directory still links to the run that wrote it.

A hint for a file set (``pattern`` set, e.g. SCHISM per-rank hotstarts) matches only
file set outputs with the same pattern, by the same rules applied to the set's
fingerprint (its digest covers every member's name and digest). The link's ``path`` is
the directory joined with the pattern.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import PurePosixPath

from sounding.core.models import Fingerprint, LineageLink, LineageType, RunRecord

log = logging.getLogger("sounding.lineage")


@dataclass(frozen=True)
class PendingLink:
    """A hint with the fingerprint its file had before the model started."""

    type: LineageType
    path: PurePosixPath
    fingerprint: Fingerprint
    role: str | None = None
    pattern: str | None = None  # a file set: glob under the directory ``path``

    @property
    def link_path(self) -> PurePosixPath:
        return self.path / self.pattern if self.pattern else self.path


def same_content(
    a: Fingerprint, b: Fingerprint, a_path: PurePosixPath, b_path: PurePosixPath
) -> bool:
    if a.size != b.size:
        return False
    if a.tier == b.tier and a.tier >= 1 and a.digest and a.algorithm:
        if a.digest != b.digest or a.algorithm != b.algorithm:
            return False
        return a.tier == 2 or a.sampling == b.sampling
    return a_path == b_path and a.mtime == b.mtime


def _when(record: RunRecord) -> datetime:
    return record.times.ended or record.times.started or record.times.created


def resolve(
    pending: Sequence[PendingLink],
    runs: Iterable[RunRecord],
    *,
    this_run_id: str,
    created: datetime,
) -> list[LineageLink]:
    """Links for ``pending``, matched against the outputs of runs created before
    ``created``."""
    best: list[RunRecord | None] = [None] * len(pending)
    for run in runs:
        if run.run_id == this_run_id or run.times.created >= created:
            continue
        for ref in run.outputs or ():
            if ref.fingerprint is None:
                continue
            pattern = ref.pattern if ref.kind == "fileset" else None
            for i, link in enumerate(pending):
                if link.pattern != pattern:
                    continue
                if not same_content(link.fingerprint, ref.fingerprint, link.path, ref.path):
                    continue
                current = best[i]
                if current is None or _when(run) > _when(current):
                    best[i] = run
    links = []
    for link, match in zip(pending, best, strict=True):
        if match is None:
            links.append(LineageLink(type=link.type, path=link.link_path))
        else:
            links.append(
                LineageLink(
                    type=link.type,
                    run_id=match.run_id,
                    path=link.link_path,
                    resolved_by="fingerprint",
                )
            )
    return links
