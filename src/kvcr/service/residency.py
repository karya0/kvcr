# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""A file that tells a colocated process which blocks a capacity-only Guard holds."""

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

import msgspec

if TYPE_CHECKING:
    from ..runtime.core import _KVCRCore

logger = logging.getLogger(__name__)

_WRITE_SECONDS = 1.0
_MAX_IDS = 16_384


class _ResidencyFeed:
    """List the vLLM block hashes that a pull from this Guard can resolve.

    Every write is the whole list, and the file's modification time is the
    Guard's heartbeat. Used by the Guard's actor thread only, so it has no lock.
    """

    def __init__(self, path: Path, group_count: int) -> None:
        if not path.parent.is_dir():
            raise ValueError(f"KVCR residency feed directory not found: {path.parent}")
        self._path = path
        # A hash names one block here, but one block per group on the engine.
        self._single_group = group_count == 1
        self._next_write = 0.0
        self._write_failed = False
        self._cap_logged = False

    def attach(self, core: "_KVCRCore", endpoint: str) -> None:
        """Follow a core that has not started."""
        self._endpoint = endpoint
        self._incarnation = core._remote_fw_dram._dangling_ops.incarnation
        self._block_hash_map = core._block_hash_map
        self._source_index = core._local_dram._pools._source_state.index

    def _held_ids(self) -> list[int]:
        """The newest blocks whose hash a pull resolves now."""
        ids: list[int] = []
        if not self._single_group:
            return ids
        for block_hash, entry in reversed(self._block_hash_map.items()):
            shared = isinstance(entry, set)
            key = max(entry, key=lambda key: key[-4:]) if shared else entry
            # vLLM keys end in the block hash and four bytes of KV cache group index.
            if key[-4:] != bytes(4):
                logger.warning(
                    "KVCR residency feed stays empty: block %r is not in KV cache "
                    "group 0",
                    key,
                )
                self._single_group = False
                return []
            if (
                shared
                or int.from_bytes(key[-12:-4], "big") != block_hash
                # A block being removed leaves this index first.
                or self._source_index.get(key) is None
            ):
                continue
            if len(ids) == _MAX_IDS:
                if not self._cap_logged:
                    logger.warning(
                        "KVCR residency feed lists only the newest %d blocks: older "
                        "blocks are still served but not advertised",
                        _MAX_IDS,
                    )
                    self._cap_logged = True
                break
            ids.append(block_hash)
        return ids

    def write(self) -> None:
        """Replace the file once per interval, even if the list is unchanged."""
        now = time.monotonic()
        if now < self._next_write:
            return
        self._next_write = now + _WRITE_SECONDS
        cut = {
            "guard_endpoint": self._endpoint,
            "guard_incarnation": self._incarnation,
            "complete_native_ids": self._held_ids(),
        }
        temporary = self._path.with_name(f"{self._path.name}.tmp")
        try:
            temporary.write_bytes(msgspec.json.encode(cut))
            temporary.replace(self._path)
        except OSError:
            # The Guard keeps serving; readers expire the last list by its age.
            if not self._write_failed:
                logger.exception("Cannot write KVCR residency feed %s", self._path)
            self._write_failed = True
        else:
            self._write_failed = False
