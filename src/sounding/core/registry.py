# SPDX-License-Identifier: Apache-2.0
"""Adapter discovery (entry points) and selection (highest ``detect()`` score)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from importlib.metadata import entry_points

from sounding.adapters.base import ModelAdapter, RunContext
from sounding.adapters.generic import GenericAdapter

log = logging.getLogger("sounding.registry")

ENTRY_POINT_GROUP = "sounding.adapters"


def load_adapters() -> list[ModelAdapter]:
    """Instantiate every installed adapter. Broken plugins are skipped with a warning.

    The generic adapter is always available, even if package metadata is missing.
    """
    adapters: dict[str, ModelAdapter] = {}
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        try:
            adapter = ep.load()()
        except Exception as exc:
            log.warning("cannot load adapter %r (%s): %s", ep.name, ep.value, exc)
            continue
        if not isinstance(adapter, ModelAdapter):
            log.warning("ignoring adapter %r: it does not implement ModelAdapter", ep.name)
            continue
        if adapter.name in adapters:
            log.warning("ignoring duplicate adapter %r from %s", adapter.name, ep.value)
            continue
        adapters[adapter.name] = adapter
    adapters.setdefault(GenericAdapter.name, GenericAdapter())
    return list(adapters.values())


def select_adapter(
    ctx: RunContext, adapters: Sequence[ModelAdapter], override: str | None = None
) -> ModelAdapter:
    """The adapter named ``override``, else the one with the highest ``detect()`` score.

    Falls back to the generic adapter; never raises for adapter failures.
    """
    by_name = {a.name: a for a in adapters}
    fallback = by_name.get(GenericAdapter.name) or GenericAdapter()
    if override is not None:
        if override in by_name:
            return by_name[override]
        log.warning(
            "adapter %r is not installed (available: %s); using %r",
            override,
            ", ".join(sorted(by_name)) or "none",
            fallback.name,
        )
        return fallback

    best, best_score = fallback, -1.0
    for adapter in adapters:
        try:
            score = float(adapter.detect(ctx))
        except Exception as exc:
            log.warning("adapter %r failed in detect(): %s", adapter.name, exc)
            continue
        if not 0.0 <= score <= 1.0:
            log.warning("adapter %r returned detect() score %r; ignored", adapter.name, score)
            continue
        if score > best_score:
            best, best_score = adapter, score
    return best
