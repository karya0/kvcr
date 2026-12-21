# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""In-process snapshots of confirmed capacity-Guard residency."""

import logging
import os
import tempfile
from collections import OrderedDict
from collections.abc import Collection
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Lock, Thread

import msgspec

from ..types import BlockKey

logger = logging.getLogger(__name__)
_MAX_HASHES = 16_384


class _ConfirmedSnapshot(msgspec.Struct, frozen=True):
    guard_incarnation: str
    guard_endpoint: str
    complete_native_ids: tuple[int, ...]


def _write_residency_snapshot(snapshot: _ConfirmedSnapshot, path: Path) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        try:
            file.write(msgspec.json.encode(snapshot))
            file.flush()
            os.replace(file.name, path)
        finally:
            Path(file.name).unlink(missing_ok=True)


@contextmanager
def _publish_residency(residency: "GuardResidency", path: Path, *, guard_endpoint: str):
    """Publish full cuts every second to a private volume owned by this service."""
    stop = Event()
    _write_residency_snapshot(residency.snapshot(guard_endpoint), path)

    def publish() -> None:
        failing = False
        while not stop.wait(1):
            try:
                _write_residency_snapshot(residency.snapshot(guard_endpoint), path)
            except RuntimeError:
                return  # The Guard closes residency when it can no longer serve.
            except OSError:
                # Readers can expire the last cut while writes are failing.
                if not failing:
                    logger.exception("Cannot publish Guard residency to %s", path)
                failing = True
            else:
                failing = False

    thread = Thread(target=publish, name="kvcr-residency-publisher", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=1)


class GuardResidency:
    """Track confirmed copies within one compatibility domain.

    Consumers poll snapshots and must expire a Guard that stops answering.
    Retention is bounded by the number of live confirmed entries.
    """

    def __init__(
        self,
        guard_incarnation: str,
        *,
        compatibility_digest: str,
        vllm_group_count: int | None = None,
    ) -> None:
        self.guard_incarnation = guard_incarnation
        self.compatibility_digest = compatibility_digest
        self._vllm_group_count = vllm_group_count
        self._lock = Lock()
        self._closed = False
        self._confirmed: OrderedDict[int, BlockKey] = OrderedDict()
        self._hash_by_key: dict[BlockKey, int] = {}

    def _drop(self, native_hash: int) -> None:
        if (old := self._confirmed.pop(native_hash, None)) is not None:
            self._hash_by_key.pop(old, None)

    def remove(self, keys: Collection[BlockKey]) -> None:
        with self._lock:
            for key in keys:
                if (native_hash := self._hash_by_key.get(key)) is not None:
                    self._drop(native_hash)

    def withdraw_ambiguous(self, hashes: Collection[int]) -> None:
        with self._lock:
            for native_hash in hashes:
                self._drop(native_hash)

    def confirm(self, blocks: tuple[tuple[int, BlockKey], ...]) -> None:
        """Record confirmed fills when their independent hint settles."""
        # The transfer protocol resolves one key per hash. Only a verified
        # single-group vLLM layout can establish that the copy is complete.
        if not blocks or self._vllm_group_count != 1:
            return
        with self._lock:
            if self._closed:
                return
            for native_hash, key in blocks:
                self._drop(native_hash)
                # vLLM appends the group index as four big-endian bytes.
                if (
                    len(key) < 12
                    or key[-4:] != bytes(4)
                    or int.from_bytes(key[-12:-4], "big") != native_hash
                ):
                    continue
                self._confirmed[native_hash] = key
                self._hash_by_key[key] = native_hash
                if len(self._confirmed) > _MAX_HASHES:
                    _, old_key = self._confirmed.popitem(last=False)
                    del self._hash_by_key[old_key]

    def snapshot(self, guard_endpoint: str) -> _ConfirmedSnapshot:
        """Read one immutable view without touching the Guard's cache core."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Guard residency is closed")
            confirmed = tuple(self._confirmed)
        return _ConfirmedSnapshot(
            self.guard_incarnation,
            guard_endpoint,
            tuple(sorted(confirmed)),
        )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._confirmed.clear()
            self._hash_by_key.clear()
