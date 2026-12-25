# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The list of blocks that a capacity-only Guard holds."""

import logging
from typing import TYPE_CHECKING

from ..types import BlockKey

if TYPE_CHECKING:
    from ..runtime.core import _BlockRecord, _KVCRCore

logger = logging.getLogger(__name__)

_MAX_IDS = 16_384


class _ResidencyFeed:
    """List the vLLM block hashes that a pull from this Guard can resolve.

    Used by the Guard's actor thread only, so it has no lock.
    """

    def __init__(self) -> None:
        # A hash names one block here, but one block per group on the engine.
        self._single_group = True
        self._ids: dict[int, None] = {}  # Oldest first.
        self._cap_logged = False

    def attach(self, core: "_KVCRCore") -> None:
        """Follow a core that has not started."""
        self._block_hash_map = core._block_hash_map
        self._source_index = core._local_dram._pools._source_state.index
        core._local_dram._pools.observe_residency(self._observe)

    def _observe(self, key: BlockKey, record: "_BlockRecord") -> None:
        # vLLM keys end in the block hash and four bytes of KV cache group index.
        if self._single_group and key[-4:] != bytes(4):
            logger.warning(
                "KVCR residency feed stays empty: block %r is not in KV cache group 0",
                key,
            )
            self._single_group = False
            self._ids.clear()
        block_hash, local = record.block_hash, record.local_dram
        self._ids.pop(block_hash, None)
        if (
            self._single_group
            and local is not None
            and not local.pending_labels
            # The index can lag this call: it may still name a removed block, not
            # name a new one yet, or hold a set when two blocks share the hash.
            and self._block_hash_map.get(block_hash) == key
            and int.from_bytes(key[-12:-4], "big") == block_hash
        ):
            self._ids[block_hash] = None
            if len(self._ids) > _MAX_IDS:
                del self._ids[next(iter(self._ids))]
                if not self._cap_logged:
                    logger.warning(
                        "KVCR residency feed lists only the newest %d blocks: older "
                        "blocks are still served but not advertised",
                        _MAX_IDS,
                    )
                    self._cap_logged = True

    def block_hashes(self) -> list[int]:
        """Return the whole list, not the changes since the last call."""
        # Removal can withdraw a block without telling the observer.
        return [
            block_hash
            for block_hash in self._ids
            if isinstance(key := self._block_hash_map.get(block_hash), bytes)
            and self._source_index.get(key) is not None
        ]
