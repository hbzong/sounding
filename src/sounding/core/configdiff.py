# SPDX-License-Identifier: Apache-2.0
"""Plain-text diff of the config files of two runs (``sounding diff``).

Files are paired by ``role`` (e.g. ``main`` in both runs, even if ``ocean.in`` was
renamed); when a role occurs more than once in a run, by role and file name. Stored
blobs are compared line by line; files recorded only by fingerprint (too large to
store) are compared by digest when the fingerprints are comparable.
"""

from __future__ import annotations

import difflib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Literal

from sounding.core.models import ConfigFile, Fingerprint, RunRecord

PairStatus = Literal["same", "changed", "only_a", "only_b", "unknown"]


@dataclass
class FilePair:
    role: str
    a: ConfigFile | None
    b: ConfigFile | None
    status: PairStatus = "unknown"
    reason: str | None = None  # for "unknown" and non-text "changed"
    diff: list[str] = field(default_factory=list)  # unified diff lines, with newlines


def _label(f: ConfigFile | None) -> str:
    if f is None:
        return "/dev/null"
    return "<stdin>" if f.source == "stdin" or f.path is None else str(f.path)


def _name(f: ConfigFile) -> str:
    return f.path.name if f.path is not None else "<stdin>"


def pair_files(a: list[ConfigFile], b: list[ConfigFile]) -> list[FilePair]:
    """Pair config files of two runs, keeping the order of run ``a`` then ``b``."""
    pairs: list[FilePair] = []
    roles = list(dict.fromkeys([f.role for f in a] + [f.role for f in b]))
    for role in roles:
        in_a = [f for f in a if f.role == role]
        in_b = [f for f in b if f.role == role]
        if len(in_a) == 1 and len(in_b) == 1:
            pairs.append(FilePair(role, in_a[0], in_b[0]))
            continue
        rest_b = list(in_b)
        for fa in in_a:
            match = next((fb for fb in rest_b if _name(fb) == _name(fa)), None)
            if match is not None:
                rest_b.remove(match)
            pairs.append(FilePair(role, fa, match))
        pairs += [FilePair(role, None, fb) for fb in rest_b]
    return pairs


def _comparable(x: Fingerprint, y: Fingerprint) -> bool:
    return (
        x.digest is not None
        and y.digest is not None
        and (x.tier, x.algorithm, x.sampling) == (y.tier, y.algorithm, y.sampling)
    )


def compare(
    pair: FilePair, read_blob: Callable[[str], bytes], labels: tuple[str, str] = ("a", "b")
) -> FilePair:
    """Fill ``status``, ``reason`` and ``diff`` of ``pair``."""
    a, b = pair.a, pair.b
    if a is None or b is None:
        pair.status = "only_b" if a is None else "only_a"
        return pair
    if not a.exists or not b.exists:
        if not a.exists and not b.exists:
            pair.status, pair.reason = "same", "missing in both runs"
        else:
            pair.status = "changed"
            pair.reason = f"missing in run {labels[0] if not a.exists else labels[1]}"
        return pair
    if a.blob is not None and b.blob is not None:
        if a.blob == b.blob:
            pair.status = "same"
            return pair
        try:
            old, new = read_blob(a.blob), read_blob(b.blob)
        except Exception as exc:
            pair.reason = f"stored copy unreadable ({type(exc).__name__}: {exc})"
            return pair
        pair.status = "changed"
        if b"\0" in old or b"\0" in new:
            pair.reason = "binary files differ"
            return pair
        pair.diff = list(
            difflib.unified_diff(
                old.decode("utf-8", errors="replace").splitlines(keepends=True),
                new.decode("utf-8", errors="replace").splitlines(keepends=True),
                fromfile=f"{labels[0]}: {_label(a)}",
                tofile=f"{labels[1]}: {_label(b)}",
            )
        )
        return pair
    fa, fb = a.fingerprint, b.fingerprint
    if fa is not None and fb is not None and _comparable(fa, fb):
        same = fa.digest == fb.digest and fa.size == fb.size
        pair.status = "same" if same else "changed"
        pair.reason = None if same else "content differs (too large to show)"
        return pair
    if a.size is not None and b.size is not None and a.size != b.size:
        pair.status, pair.reason = "changed", f"size differs ({a.size} vs {b.size} bytes)"
        return pair
    pair.reason = "not stored and no comparable fingerprint"
    return pair


def diff_configs(
    a: RunRecord, b: RunRecord, read_blob: Callable[[str], bytes]
) -> Iterator[FilePair]:
    labels = (a.run_id, b.run_id)
    files_a = a.config.files if a.config else []
    files_b = b.config.files if b.config else []
    for pair in pair_files(files_a, files_b):
        yield compare(pair, read_blob, labels)
