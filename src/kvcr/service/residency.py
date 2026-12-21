# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""In-process snapshots of confirmed capacity-Guard residency."""

import logging
import os
import tempfile
import uuid
from collections import OrderedDict
from collections.abc import Collection, Mapping
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Annotated

import msgspec

from ..types import BlockKey

logger = logging.getLogger(__name__)
_MAX_HASHES = 16_384
_Nonempty = Annotated[str, msgspec.Meta(min_length=1)]


class ResidencySource(msgspec.Struct, frozen=True):
    """Source identity and publisher incarnation from the router integration."""

    source_id: _Nonempty
    source_incarnation: _Nonempty


class ResidencyBatch(ResidencySource):
    hashes: tuple[int, ...]


class ResidencySnapshot(msgspec.Struct, frozen=True):
    guard_incarnation: str
    sequence: int
    sources: tuple[ResidencyBatch, ...]


class _SourceBinding(ResidencySource, forbid_unknown_fields=True):
    endpoint: _Nonempty
    incarnation: _Nonempty


class _ResidencyConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    compatibility_digest: _Nonempty
    sources: Annotated[tuple[_SourceBinding, ...], msgspec.Meta(min_length=1)]


def _load_residency(path: Path) -> "GuardResidency":
    config = msgspec.json.decode(path.read_bytes(), type=_ResidencyConfig)
    bindings = {
        (row.endpoint, row.incarnation): ResidencySource(
            row.source_id, row.source_incarnation
        )
        for row in config.sources
    }
    if len(bindings) != len(config.sources):
        raise ValueError("Guard residency source bindings must be unique")
    return GuardResidency(
        uuid.uuid4().hex, bindings, compatibility_digest=config.compatibility_digest
    )


def _write_residency_snapshot(snapshot: ResidencySnapshot, path: Path) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        try:
            file.write(msgspec.json.encode(snapshot))
            file.flush()
            os.replace(file.name, path)
        finally:
            Path(file.name).unlink(missing_ok=True)


@contextmanager
def _publish_residency(residency: "GuardResidency", path: Path):
    """Publish full cuts every second to a private volume owned by this service."""
    stop = Event()
    _write_residency_snapshot(residency.snapshot(), path)

    def publish() -> None:
        while not stop.wait(1):
            try:
                _write_residency_snapshot(residency.snapshot(), path)
            except RuntimeError:
                return  # The Guard closes residency when it can no longer serve.
            except OSError:
                # Stop refreshing the lease. The last cut expires at the reader.
                logger.exception("Cannot publish Guard residency to %s", path)
                return

    thread = Thread(target=publish, name="kvcr-residency-publisher", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=1)


class GuardResidency:
    """Track only confirmed copies from explicitly bound sender processes.

    Bindings are supplied by the trusted integration for this Guard lifetime.
    An endpoint or a KVCR process incarnation alone is not a router identity.
    Consumers poll snapshots and must expire a Guard that stops answering.
    Retention is bounded by the number of hash entries in recent confirmations.
    """

    def __init__(
        self,
        guard_incarnation: str,
        sources: Mapping[tuple[str, str], ResidencySource],
        *,
        compatibility_digest: str,
    ) -> None:
        self.guard_incarnation = guard_incarnation
        self.compatibility_digest = compatibility_digest
        self._sources = dict(sources)
        self._batch_entries = 0
        self._lock = Lock()
        self._closed = False
        self._sequence = self._generation = 0
        self._confirmed: dict[int, tuple[BlockKey, int, ResidencySource]] = {}
        self._hash_by_key: dict[BlockKey, int] = {}
        self._batches: OrderedDict[
            tuple[ResidencySource, tuple[tuple[int, int], ...]], None
        ] = OrderedDict()

    def source(
        self, endpoint: str | None, incarnation: str | None
    ) -> ResidencySource | None:
        if endpoint and incarnation:
            return self._sources.get((endpoint, incarnation))
        return None

    def _drop(self, native_hash: int) -> None:
        if (old := self._confirmed.pop(native_hash, None)) is not None:
            self._hash_by_key.pop(old[0], None)

    def remove(self, keys: Collection[BlockKey]) -> None:
        with self._lock:
            for key in keys:
                if (native_hash := self._hash_by_key.get(key)) is not None:
                    self._drop(native_hash)

    def withdraw_ambiguous(self, hashes: Collection[int]) -> None:
        with self._lock:
            for native_hash in hashes:
                self._drop(native_hash)

    def confirm(
        self, source: ResidencySource, blocks: tuple[tuple[int, BlockKey], ...]
    ) -> None:
        if not blocks or len(blocks) > _MAX_HASHES:
            return
        with self._lock:
            if self._closed:
                return
            members = []
            for native_hash, key in blocks:
                current = self._confirmed.get(native_hash)
                if current is None or current[0] != key:
                    self._drop(native_hash)
                    self._generation += 1
                    current = (key, self._generation, source)
                    self._confirmed[native_hash] = current
                    self._hash_by_key[key] = native_hash
                # A different writer can settle a local hit without moving bytes.
                # Keep the existing provenance for that resident generation.
                if current[2] == source:
                    members.append((native_hash, current[1]))
            if not members:
                return
            batch = (source, tuple(sorted(members)))
            if batch not in self._batches:
                self._batches[batch] = None
                self._batch_entries += len(members)
            self._batches.move_to_end(batch)
            while self._batch_entries > _MAX_HASHES:
                (_, evicted), _ = self._batches.popitem(last=False)
                self._batch_entries -= len(evicted)

    def snapshot(self) -> ResidencySnapshot:
        """Read one immutable view without touching the Guard's cache core."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Guard residency is closed")
            self._sequence += 1
            sequence = self._sequence
            confirmed = self._confirmed.copy()
            batches = tuple(self._batches)
        rows = []
        for source, members in batches:
            hashes = tuple(
                h
                for h, generation in members
                if h in confirmed and confirmed[h][1] == generation
            )
            if hashes:
                rows.append(
                    ResidencyBatch(source.source_id, source.source_incarnation, hashes)
                )
        return ResidencySnapshot(
            self.guard_incarnation, sequence, tuple(dict.fromkeys(rows))
        )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._confirmed.clear()
            self._hash_by_key.clear()
            self._batches.clear()
