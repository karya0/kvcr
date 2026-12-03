# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Offload target that moves local DRAM blocks to a remote KVCR (a DRAM Guard)."""

import logging
from collections.abc import Collection, Iterable
from typing import TYPE_CHECKING

from ..types import BlockKey, CacheTier
from .remote_ops import _fetch_groups, _KeysToFetch

if TYPE_CHECKING:
    from ..runtime.core import _BlockRecord, _KVCRCore

logger = logging.getLogger(__name__)


class _RemoteDramTarget:
    """Ask a remote KVCR to pull blocks with move semantics.

    One one-way _KeysToFetch(move=True) per batch. The remote answers with
    start_write; this source protects the blocks from then on and drops them
    after the remote's write_accepted. Nothing else comes back: a refusal, an
    unreachable remote or a remote without a return address all surface only
    as the offloader's deadline, and the blocks stay.
    """

    tier = CacheTier.REMOTE_G2

    def __init__(self, core: "_KVCRCore", endpoint: str) -> None:
        self._core = core
        self._endpoint = endpoint
        config = core.config
        self._max_in_flight = config.offload_max_in_flight
        self._max_records = config.offload_max_moved_records
        # An unfinished move stops counting against the in-flight bound this long
        # after its deadline, so a Guard that refused it cannot block offload
        # forever; its record is kept all the same.
        self._stale_after = (
            10 * (config.abandon_timeout_ms + config.operation_timeout_ms) / 1000
        )
        self._outcomes: list[tuple[BlockKey, bool]] = []
        # Moved keys -> (remote endpoint, hash), so they can be fetched back
        # without a router hint; capped, oldest first. Records can go stale: the
        # Guard may evict a key by its own LRU, and a fetch-back that fails on the
        # Guard side then clears the record (proof row S5 covers the rest).
        self.moved_to: dict[BlockKey, tuple[str, int]] = {}
        # Moves sent and not yet finished, by (key, destination endpoint), with
        # their deadlines. An entry is released only when its move finishes, its
        # block is gone locally or the cap evicts it, never by time: a Guard that
        # accepts late still needs the record.
        self._sent: dict[tuple[BlockKey, str], float] = {}
        core._remote_fw_dram._sources.move_finished = self._move_finished
        core._remote_fw_dram._sources.invalidated = self._invalidated

    def _record(self, key: BlockKey, block_hash: int) -> None:
        moved_to = self.moved_to
        moved_to.pop(key, None)
        moved_to[key] = (self._endpoint, block_hash)
        while len(moved_to) > self._max_records:
            del moved_to[next(iter(moved_to))]

    def _prune_sent(self) -> None:
        records = self._core._block_record_map
        gone = [
            entry
            for entry in self._sent
            if (record := records.get(entry[0])) is None or record.local_dram is None
        ]
        for entry in gone:
            del self._sent[entry]

    def admits(self, key: BlockKey, record: "_BlockRecord") -> bool:
        # The remote rejects a whole request over one bad or repeated hash, so
        # send only u64 hashes that name this key alone (which also dedupes).
        block_hash = record.block_hash
        core = self._core
        return (
            type(block_hash) is int
            and 0 <= block_hash < 1 << 64
            and core._block_hash_map.get(block_hash) == key
            and core._local_dram._pools._source_state.index.get(key) is not None
        )

    def start(
        self, keys: Collection[BlockKey], deadline: float
    ) -> Collection[BlockKey]:
        core = self._core
        now = core._clock()
        self._prune_sent()
        # Unfinished moves count against the in-flight bound, also past their
        # deadline, so a stalled Guard stops receiving new requests.
        resent = {(key, self._endpoint) for key in keys}
        unfinished = sum(
            now < until + self._stale_after
            for entry, until in self._sent.items()
            if entry not in resent
        )
        keys = list(keys)[: max(0, self._max_in_flight - unfinished)]
        if not keys:
            logger.warning(
                "KVCR offload to %s paused: %d unfinished moves",
                self._endpoint,
                unfinished,
            )
            return keys
        for key in keys:
            self._sent.pop((key, self._endpoint), None)
            self._sent[(key, self._endpoint)] = deadline
        while len(self._sent) > self._max_records:
            del self._sent[next(iter(self._sent))]
        groups = core.resolve_keys(keys)
        core._progress.submit(
            _KeysToFetch(
                action_id=None,
                message_id=None,
                move=True,
                groups=_fetch_groups(groups),
                source_control_endpoint=self._endpoint,
            )
        )
        return keys

    def _move_finished(
        self,
        marked: tuple[BlockKey, ...],
        kept: tuple[BlockKey, ...],
        endpoint: str | None,
    ) -> None:
        # A move to another destination (a router's kv.move) is not ours.
        if endpoint != self._endpoint:
            return
        kept_keys = set(kept)
        records = self._core._block_record_map
        for key in marked:
            moved = key not in kept_keys
            self._outcomes.append((key, moved))
            # The source copy drops later, in the invalidation drain.
            sent = self._sent.pop((key, endpoint), None) is not None
            record = records.get(key)
            if sent and moved and record is not None:
                if type(block_hash := record.block_hash) is int:
                    self._record(key, block_hash)

    def _invalidated(self, sender: str | None, keys: tuple[BlockKey, ...]) -> None:
        # The Guard sent an invalidation for keys it already holds, e.g. a
        # re-offload that hit its cache: that is a finished move.
        if sender != self._endpoint:
            return
        records = self._core._block_record_map
        for key in keys:
            record = records.get(key)
            if record is not None and type(block_hash := record.block_hash) is int:
                self._record(key, block_hash)
                if self._sent.pop((key, sender), None) is not None:
                    self._outcomes.append((key, True))

    def poll(self) -> Iterable[tuple[BlockKey, bool]]:
        outcomes, self._outcomes = self._outcomes, []
        return outcomes

    def close(self) -> None:
        self._outcomes.clear()
        self.moved_to.clear()
        self._sent.clear()
        sources = self._core._remote_fw_dram._sources
        sources.move_finished = sources.invalidated = None
