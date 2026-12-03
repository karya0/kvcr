# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Move low-score local DRAM blocks to another tier ahead of capacity need."""

import logging
import math
from collections import Counter
from collections.abc import Collection, Iterable
from contextlib import closing
from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING, Protocol

from ..types import BlockKey, CacheTier, PlacementAction

if TYPE_CHECKING:
    from ..backends.local_dram_pools import _LocalDramResidency
    from .core import _BlockRecord, _KVCRCore

logger = logging.getLogger(__name__)


class _OffloadTarget(Protocol):
    """A destination tier for proactive moves; every call is on the owner thread
    and must not block.

    The target owns source protection and removal for the keys it accepts; the
    offloader never claims or frees a block, so the allocator can still drop
    one before the target protects it.
    """

    tier: CacheTier

    def admits(self, key: BlockKey, record: "_BlockRecord") -> bool:
        """Cheap synchronous filter for one candidate."""
        ...

    def start(
        self, keys: Collection[BlockKey], deadline: float
    ) -> Collection[BlockKey]:
        """Begin moving ``keys``; return the keys accepted for transfer."""
        ...

    def poll(self) -> Iterable[tuple[BlockKey, bool]]:
        """Terminal outcomes since the previous poll, as (key, moved)."""
        ...

    def close(self) -> None: ...


@dataclass(slots=True)
class _InFlight:
    residency: "_LocalDramResidency"
    deadline: float


class _Offloader:
    """Keep up to ``max_in_flight`` low-score blocks moving to one target while a
    pool's free slots plus in-flight slots are below its watermark.

    Runs from poll_completed under the state lock. An entry closes when the
    target reports it, when its residency is gone (dropped or replaced), or at
    its deadline; a batch that only expires pauses offload for the backoff.
    """

    def __init__(
        self,
        core: "_KVCRCore",
        target: _OffloadTarget,
        *,
        low_watermark_percent: float,
        max_in_flight: int,
        backoff_ms: int,
    ) -> None:
        self._core = core
        self._target = target
        pools = core._local_dram._pools
        self._watermarks = {
            name: math.ceil(length // size * low_watermark_percent / 100)
            for name, (_, length, size) in pools._regions.items()
        }
        self._max_in_flight = max_in_flight
        self._backoff = backoff_ms / 1000
        config = core.config
        # Roughly outlasts a write's WAITING_ACK extension (remote_ops WAITING_ACK).
        # Only bounds how long a move holds budget: it is no correctness guarantee,
        # and the target keeps a late move's record until the move finishes.
        self._timeout = (config.abandon_timeout_ms + config.operation_timeout_ms) / 1000
        self._in_flight: dict[BlockKey, _InFlight] = {}
        self._retry_after: dict[BlockKey, float] = {}
        self._paused_until = -math.inf
        self._last_moved = -math.inf
        self.moved = 0

    @property
    def in_flight(self) -> int:
        return len(self._in_flight)

    def poll(self) -> None:
        core = self._core
        now = core._clock()
        in_flight = self._in_flight
        # Outcomes first: an accepted block was just dropped by the drain, and
        # the residency check below would close it as gone.
        moved = failed = 0
        for key, success in self._target.poll():
            # Moves this offloader did not start (e.g. a router kv.move) are
            # ignored unless they settle one of its own keys.
            if in_flight.pop(key, None) is None:
                continue
            if success:
                moved += 1
            else:
                failed += 1
                self._retry_after[key] = now + self._backoff
        records = core._block_record_map
        gone = [
            key
            for key, entry in in_flight.items()
            if (record := records.get(key)) is None
            or record.local_dram is not entry.residency
        ]
        for key in gone:
            del in_flight[key]
        expired = [key for key, entry in in_flight.items() if now >= entry.deadline]
        # Pause only if nothing moved since the expired batch started.
        idle = any(
            in_flight[key].deadline - self._timeout > self._last_moved
            for key in expired
        )
        for key in expired:
            del in_flight[key]
            self._retry_after[key] = now + self._backoff
        if moved:
            self.moved += moved
            self._last_moved = now
            self._paused_until = -math.inf
        elif idle:
            self._paused_until = now + self._backoff
            logger.warning(
                "KVCR offload to %s tier unanswered: %d moves expired, paused %.1fs",
                self._target.tier.value,
                len(expired),
                self._backoff,
            )
        if failed:
            logger.info("KVCR offload failed moves=%d", failed)
        if (moved or failed or gone or expired) and logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "KVCR_EVENT offload_settled tier=%s moved=%d failed=%d gone=%d "
                "expired=%d in_flight=%d paused=%s",
                self._target.tier.value,
                moved,
                failed,
                len(gone),
                len(expired),
                len(in_flight),
                now < self._paused_until,
            )
        if now >= self._paused_until:
            self._start(now)

    def _start(self, now: float) -> None:
        if self._retry_after:
            self._retry_after = {
                key: until for key, until in self._retry_after.items() if until > now
            }
        budget = self._max_in_flight - len(self._in_flight)
        if budget <= 0:
            return
        core = self._core
        pools = core._local_dram._pools
        moving: Counter[str] = Counter()
        for entry in self._in_flight.values():
            for pool, count in entry.residency.pool_counts:
                moving[pool] += count

        def short() -> set[str]:
            return {
                name
                for name, mark in self._watermarks.items()
                if mark and len(pools._free_slots[name]) + moving[name] < mark
            }

        deficient = short()
        if not deficient:
            return
        target = self._target
        wanted = (PlacementAction.MOVE_TO, target.tier)
        state = pools._source_state
        picked: list[tuple[BlockKey, "_LocalDramResidency"]] = []
        excluded = frozenset(self._in_flight.keys() | self._retry_after.keys())
        # Same queue and scores the allocator evicts from; close it before start.
        with closing(pools._evictable.candidates(excluded)) as candidates:
            for key in islice(candidates, 4 * self._max_in_flight):
                record = core._block_record_map[key]
                residency = record.local_dram
                if deficient.isdisjoint(pool for pool, _ in residency.pool_counts):
                    continue
                with state.lock:
                    if residency.source_readers:
                        continue
                if not target.admits(key, record):
                    continue
                meta = core._block_meta(key, record, pools._size_bytes(residency))
                if core._policy.decide_eviction(meta, CacheTier.LOCAL_G2) != wanted:
                    continue
                picked.append((key, residency))
                for pool, count in residency.pool_counts:
                    moving[pool] += count
                deficient = short()
                if not deficient or len(picked) == budget:
                    break
        if not picked:
            return
        deadline = now + self._timeout
        accepted = set(target.start([key for key, _ in picked], deadline))
        for key, residency in picked:
            if key in accepted:
                self._in_flight[key] = _InFlight(residency, deadline)
            else:
                self._retry_after[key] = now + self._backoff
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "KVCR_EVENT offload_started tier=%s blocks=%d in_flight=%d",
                target.tier.value,
                len(accepted),
                len(self._in_flight),
            )

    def close(self) -> None:
        self._in_flight.clear()
        self._retry_after.clear()
        self._target.close()
