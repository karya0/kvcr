# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Offload target that moves local DRAM blocks to a remote KVCR (a DRAM Guard)."""

from collections.abc import Collection, Iterable
from typing import TYPE_CHECKING

from ..types import BlockKey, CacheTier
from .remote_ops import _fetch_groups, _KeysToFetch

if TYPE_CHECKING:
    from ..runtime.core import _BlockRecord, _KVCRCore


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
        self._outcomes: list[tuple[BlockKey, bool]] = []
        # Moved keys -> (remote endpoint, hash), so they can be fetched back
        # without a router hint; a failed fetch removes the entry.
        self.moved_to: dict[BlockKey, tuple[str, int]] = {}
        # Keys sent to this remote and their deadlines; other moves (a router's
        # kv.move elsewhere) are not recorded.
        self._sent: dict[BlockKey, float] = {}
        core._remote_fw_dram._sources.move_finished = self._move_finished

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
        self._sent = {key: until for key, until in self._sent.items() if until > now}
        self._sent.update(dict.fromkeys(keys, deadline))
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
        self, marked: tuple[BlockKey, ...], kept: tuple[BlockKey, ...]
    ) -> None:
        kept_keys = set(kept)
        records = self._core._block_record_map
        for key in marked:
            moved = key not in kept_keys
            self._outcomes.append((key, moved))
            # The source copy drops later, in the invalidation drain.
            sent = self._sent.pop(key, None) is not None
            if sent and moved and type(block_hash := records[key].block_hash) is int:
                self.moved_to[key] = (self._endpoint, block_hash)

    def poll(self) -> Iterable[tuple[BlockKey, bool]]:
        outcomes, self._outcomes = self._outcomes, []
        return outcomes

    def close(self) -> None:
        self._outcomes.clear()
        self.moved_to.clear()
        self._sent.clear()
        self._core._remote_fw_dram._sources.move_finished = None
