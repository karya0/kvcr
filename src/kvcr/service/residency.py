# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Publish over ZMQ which blocks a capacity-only Guard holds."""

import logging
import time
from typing import TYPE_CHECKING

import msgspec
import zmq

from ..types import BlockKey

if TYPE_CHECKING:
    from ..runtime.core import _BlockRecord, _KVCRCore

logger = logging.getLogger(__name__)

_SIGN_OF_LIFE_SECONDS = 1.0
# Per slow subscriber: about ten seconds of the most that the Guard's loop sends.
_MAX_QUEUED = 10_000


class _ResidencyFeed:
    """Tell subscribers the engine's IDs of the blocks this Guard can serve.

    A new subscription brings the whole list to all of them; after it come only
    changes and signs of life. Bound before the Guard's actor thread starts and
    then used by that thread only, so it has no lock.
    """

    def __init__(self, bind_host: str, bind_port: int) -> None:
        self._bind_endpoint = f"tcp://{bind_host}:{bind_port}"
        self._socket: zmq.Socket | None = None
        self._next_sign_of_life = 0.0
        # With several cache groups, each has its own key for one ID, and the Guard
        # cannot tell whether it holds them all.
        self._one_key_per_id = True
        self._ids: set[int] = set()
        self._changed: set[int] = set()  # Added or removed since the last message.
        self._list_due = False

    def bind(self) -> None:
        self._socket = zmq.Context.instance().socket(zmq.XPUB)
        self._socket.linger = 0
        self._socket.sndhwm = _MAX_QUEUED
        # Report every subscription, not only the first of several equal ones.
        self._socket.xpub_verbose = True
        self._socket.bind(self._bind_endpoint)

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close()
            self._socket = None

    def attach(self, core: "_KVCRCore", endpoint: str) -> None:
        """Follow a core that has not started."""
        self._endpoint = endpoint
        self._incarnation = core._remote_fw_dram._dangling_ops.incarnation
        self._block_hash_map = core._block_hash_map
        core._local_dram._pools.observe_residency(self._observe)
        # Send "added" for a moved block before its source can report "removed".
        core._before_handoff = self.publish

    def _observe(self, key: BlockKey, record: "_BlockRecord") -> None:
        # The offering worker's key adapter made this ID; it needs no conversion.
        block_hash, local = record.block_hash, record.local_dram
        resolved = self._block_hash_map.get(block_hash)
        if self._one_key_per_id and isinstance(resolved, set):
            logger.warning(
                "KVCR residency feed stays empty: several blocks share ID %r",
                block_hash,
            )
            self._one_key_per_id = False
            self._ids.clear()
            self._list_due = True
        listed = (
            self._one_key_per_id
            and local is not None
            and not local.pending_labels
            # The index can lag: it may name a removed block, or not a new one yet.
            and resolved == key
        )
        if listed != (block_hash in self._ids):
            self._ids ^= {block_hash}
            self._changed ^= {block_hash}  # A second change undoes the first.

    def handle_connections(self) -> None:
        """Note new subscriptions, and let the socket free subscribers that left.

        Needed while nothing is sent too: ZMQ queues both until the socket's
        thread calls into it.
        """
        try:
            while True:
                if self._socket.recv(zmq.NOBLOCK).startswith(b"\x01"):
                    self._list_due = True
        except zmq.Again:
            pass

    def publish(self) -> None:
        """Send the list if it is due, else any changes; also a sign of life."""
        self.handle_connections()
        if self._list_due:
            self._list_due = False
            self._send(complete_native_ids=list(self._ids))
        elif self._changed:
            self._send_changes()
        self._changed.clear()
        now = time.monotonic()
        if now >= self._next_sign_of_life:
            self._next_sign_of_life = now + _SIGN_OF_LIFE_SECONDS
            self._send_changes()

    def _send_changes(self) -> None:
        self._send(
            added_native_ids=list(self._changed & self._ids),
            removed_native_ids=list(self._changed - self._ids),
        )

    def _send(self, **ids: list[int]) -> None:
        message = msgspec.msgpack.encode(
            {
                "guard_endpoint": self._endpoint,
                "guard_incarnation": self._incarnation,
                **ids,
            }
        )
        try:
            # XPUB drops the message for a subscriber whose queue is full.
            self._socket.send(message, flags=zmq.NOBLOCK)
        except zmq.ZMQError:
            logger.warning("KVCR residency feed send failed", exc_info=True)
