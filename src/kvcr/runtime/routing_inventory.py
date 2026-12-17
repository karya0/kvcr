# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Advisory prefix events for confirmed independent transfers."""

import logging
from collections.abc import Callable, Collection
from typing import TYPE_CHECKING

from ..types import BlockKey, RoutingBlock

if TYPE_CHECKING:
    from .core import _KVCRCore

logger = logging.getLogger(__name__)

RoutingInventorySink = Callable[
    [tuple[RoutingBlock, ...], tuple[RoutingBlock, ...]], None
]


class _RoutingInventory:
    def __init__(self, core: "_KVCRCore", sink: RoutingInventorySink) -> None:
        self._core = core
        self._sink = sink
        self._published: dict[BlockKey, RoutingBlock] = {}
        # One published native alias per routing hash. Supporting several
        # aliases would require alias-only removal when another survives.
        self._routing_keys: dict[int, BlockKey] = {}

    def admit(
        self,
        blocks: tuple[RoutingBlock, ...],
        completed: list[tuple[int, BlockKey]],
    ) -> None:
        """Publish complete text prefixes in order, even across layout groups."""
        if len({block.native_hash for block in blocks}) != len(blocks):
            return
        core = self._core
        still_held = {
            native_hash: key
            for native_hash, key in completed
            if core._block_hash_map.get(native_hash) == key
            and core._has_complete_local(key)
        }
        accepted: dict[int, RoutingBlock] = {}
        stored = []
        for block in sorted(blocks, key=lambda item: item.position):
            key = still_held.get(block.native_hash)
            if key is None or block.mm_extra_info is not None:
                continue
            if self._routing_keys.get(block.routing_hash, key) != key:
                continue
            if block.parent_hash is None:
                if block.position != 0:
                    continue
            else:
                parent = accepted.get(block.parent_hash)
                if parent is None or block.position != parent.position + 1:
                    continue
            if previous := self._published.get(key):
                if previous != block:
                    continue
            else:
                self._published[key] = block
                self._routing_keys[block.routing_hash] = key
                stored.append(block)
            accepted[block.routing_hash] = block
        if stored:
            self._emit(tuple(stored), ())

    def local_changed(self, keys: Collection[BlockKey], *, removed: bool) -> None:
        """Withdraw lost G2 residency and native hashes that became ambiguous."""
        if not self._published:
            return
        if removed:
            retired = keys
        else:
            retired = set()
            for key in keys:
                record = self._core._block_record_map.get(key)
                if record is not None:
                    matching = self._core._block_hash_map.get(record.block_hash)
                    if isinstance(matching, set):
                        retired.update(matching)
        withdrawn = []
        for key in retired:
            if (block := self._published.pop(key, None)) is not None:
                del self._routing_keys[block.routing_hash]
                withdrawn.append(block)
        if withdrawn:
            self._emit((), tuple(withdrawn))

    def _emit(
        self, stored: tuple[RoutingBlock, ...], removed: tuple[RoutingBlock, ...]
    ) -> None:
        try:
            self._sink(stored, removed)
        except Exception:
            logger.warning("KVCR routing inventory sink failed", exc_info=True)
