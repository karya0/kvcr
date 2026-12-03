# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Offload target that moves local DRAM blocks to a remote KVCR (a DRAM Guard)."""

import logging
import random
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..types import BlockKey, CacheTier
from .remote_ops import _fetch_groups, _KeysToFetch

if TYPE_CHECKING:
    from ..runtime.core import _BlockRecord, _KVCRCore

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _Sent:
    move_id: int
    deadline: float
    # The Guard's start_write for it was admitted at the source pin.
    started: bool = False


class _RemoteDramTarget:
    """Ask a remote KVCR to pull blocks with move semantics.

    One one-way _KeysToFetch(move=True) per batch. The remote answers with
    start_write; this source protects the blocks from then on and drops them
    after the remote's write_accepted. Nothing else comes back: a refusal, an
    unreachable remote or a remote without a return address all surface only
    as the offloader's deadline, and the blocks stay.

    Each batch carries a fresh move_id that the remote echoes on its
    start_write and invalidate. A key moves only under the batch it was last
    sent in, and only if that batch's start_write reaches the source pin
    before the batch's deadline; so at most max_in_flight keys are ever
    between this source and the remote.
    """

    tier = CacheTier.REMOTE_G2

    def __init__(self, core: "_KVCRCore", endpoint: str) -> None:
        self._core = core
        self._endpoint = endpoint
        config = core.config
        self._max_in_flight = config.offload_max_in_flight
        self._max_records = config.offload_max_moved_records
        self._outcomes: list[tuple[BlockKey, bool]] = []
        # Moved keys -> (remote endpoint, hash), so they can be fetched back
        # without a router hint; capped, oldest first. Records can go stale: the
        # Guard may evict a key by its own LRU, and a fetch-back the Guard answers
        # with not_resident then clears the record (proof row S5 covers the rest).
        self.moved_to: dict[BlockKey, tuple[str, int]] = {}
        # Keys sent and not yet settled, at most max_in_flight. An entry is
        # released when its move finishes or the Guard's invalidate answers it,
        # or by _release; a started move ends by its own write deadline.
        self._sent: dict[BlockKey, _Sent] = {}
        # A random start keeps a restarted source's ids apart from late echoes.
        self._next_move_id = random.getrandbits(48)
        sources = core._remote_fw_dram._sources
        sources.move_finished = self._move_finished
        sources.admit_move = self._admit_move
        sources.invalidated = self._invalidated

    def _record(self, key: BlockKey, block_hash: int) -> None:
        moved_to = self.moved_to
        moved_to.pop(key, None)
        moved_to[key] = (self._endpoint, block_hash)
        while len(moved_to) > self._max_records:
            del moved_to[next(iter(moved_to))]

    def _release(self) -> None:
        """Release entries whose move cannot take the block any more: unstarted
        at the deadline (abandoned), block gone, or started and no longer
        pending removal while the block stays (failed)."""
        core = self._core
        now = core._clock()
        records = core._block_record_map
        pending = core._invalidation_handler._pending
        for key, sent in list(self._sent.items()):
            record = records.get(key)
            if record is None or record.local_dram is None:
                del self._sent[key]
            elif not sent.started:
                if now >= sent.deadline:
                    del self._sent[key]
            elif key not in pending:
                del self._sent[key]
                self._outcomes.append((key, False))

    def _matching(self, move_id: int, keys: Iterable[BlockKey]) -> list[BlockKey]:
        """Keys whose entry is this batch's, not yet started and not expired."""
        now = self._core._clock()
        return [
            key
            for key in keys
            if (sent := self._sent.get(key)) is not None
            and sent.move_id == move_id
            and not sent.started
            and now < sent.deadline
        ]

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
        self._release()
        sent = self._sent
        # Keys still in flight are not resent; only free slots take new keys.
        keys = [key for key in keys if key not in sent][
            : max(0, self._max_in_flight - len(sent))
        ]
        if not keys:
            logger.warning(
                "KVCR offload to %s paused: %d unfinished moves",
                self._endpoint,
                len(sent),
            )
            return keys
        move_id = self._next_move_id
        self._next_move_id += 1
        for key in keys:
            sent[key] = _Sent(move_id, deadline)
        groups = core.resolve_keys(keys)
        core._progress.submit(
            _KeysToFetch(
                action_id=None,
                message_id=None,
                move=True,
                groups=_fetch_groups(groups),
                source_control_endpoint=self._endpoint,
                move_id=move_id,
            )
        )
        return keys

    def _admit_move(self, move_id: int, keys: Iterable[BlockKey]) -> set[BlockKey]:
        # The source pin admits only this batch's live keys and marks them
        # started; anything else is left out of the write.
        admitted = set(self._matching(move_id, keys))
        for key in admitted:
            self._sent[key].started = True
        return admitted

    def _move_finished(
        self,
        marked: tuple[BlockKey, ...],
        kept: tuple[BlockKey, ...],
        move_id: int | None,
    ) -> None:
        # Moves of other batches or without an id (a router's kv.move) are
        # not ours.
        kept_keys = set(kept)
        records = self._core._block_record_map
        for key in marked:
            sent = self._sent.get(key)
            if sent is None or sent.move_id != move_id:
                continue
            del self._sent[key]
            moved = key not in kept_keys
            self._outcomes.append((key, moved))
            # The source copy drops later, in the invalidation drain.
            record = records.get(key)
            if moved and record is not None:
                if type(block_hash := record.block_hash) is int:
                    self._record(key, block_hash)

    def _invalidated(
        self, move_id: int, keys: tuple[BlockKey, ...]
    ) -> tuple[BlockKey, ...]:
        # The Guard already held these keys of the batch (e.g. a re-offload that
        # hit its cache): that is a finished move. Of this invalidate, only
        # they drop.
        matched = self._matching(move_id, keys)
        records = self._core._block_record_map
        for key in matched:
            del self._sent[key]
            self._outcomes.append((key, True))
            record = records.get(key)
            if record is not None and type(block_hash := record.block_hash) is int:
                self._record(key, block_hash)
        return tuple(matched)

    def poll(self) -> Iterable[tuple[BlockKey, bool]]:
        outcomes, self._outcomes = self._outcomes, []
        return outcomes

    def close(self) -> None:
        self._outcomes.clear()
        self.moved_to.clear()
        self._sent.clear()
        sources = self._core._remote_fw_dram._sources
        sources.move_finished = sources.admit_move = sources.invalidated = None
