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
    """Tell subscribers which vLLM block hashes a pull from this Guard can resolve.

    A new subscription brings the whole list to all of them; after it come only
    changes and signs of life. Bound before the Guard's actor thread starts and
    then used by that thread only, so it has no lock.
    """

    def __init__(self, bind_host: str, bind_port: int) -> None:
        self._bind_endpoint = f"tcp://{bind_host}:{bind_port}"
        self._socket: zmq.Socket | None = None
        self._next_sign_of_life = 0.0
        # A hash names one block here, but one block per group on the engine.
        self._single_group = True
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

    def _observe(self, key: BlockKey, record: "_BlockRecord") -> None:
        # vLLM keys end in the block hash and four bytes of KV cache group index.
        if self._single_group and key[-4:] != bytes(4):
            logger.warning(
                "KVCR residency feed stays empty: block %r is not in KV cache group 0",
                key,
            )
            self._single_group = False
            self._ids.clear()
            self._list_due = True
        block_hash, local = record.block_hash, record.local_dram
        listed = (
            self._single_group
            and local is not None
            and not local.pending_labels
            # The index can lag this call: it may still name a removed block, not
            # name a new one yet, or hold a set when two blocks share the hash.
            and self._block_hash_map.get(block_hash) == key
            # The ID that vLLM reports in its KV events: the digest's low 64 bits.
            and int.from_bytes(key[-12:-4], "big") == block_hash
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
