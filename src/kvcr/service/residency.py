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


class ResidencySource(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Source identity and publisher incarnation from the router integration."""

    source_id: _Nonempty
    source_incarnation: _Nonempty
    endpoint: _Nonempty
    incarnation: _Nonempty
    rank: Annotated[int, msgspec.Meta(ge=0, le=2**32 - 1)] = 0
    vllm_group_count: Annotated[int, msgspec.Meta(ge=1)] | None = None


class _ConfirmedBatch(ResidencySource, kw_only=True):
    complete_native_ids: tuple[int, ...]


class _ConfirmedSnapshot(msgspec.Struct, frozen=True):
    guard_incarnation: str
    guard_endpoint: str
    sequence: int
    compatibility_digest: str
    sources: tuple[_ConfirmedBatch, ...]


class _ResidencyConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    compatibility_digest: _Nonempty
    sources: Annotated[tuple[ResidencySource, ...], msgspec.Meta(min_length=1)]


def _load_residency(path: Path) -> "GuardResidency":
    config = msgspec.json.decode(path.read_bytes(), type=_ResidencyConfig)
    bindings = {(row.endpoint, row.incarnation): row for row in config.sources}
    if len(bindings) != len(config.sources):
        raise ValueError("Guard residency source bindings must be unique")
    return GuardResidency(
        uuid.uuid4().hex, bindings, compatibility_digest=config.compatibility_digest
    )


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
    """Track only confirmed copies from explicitly bound sender processes.

    Bindings are supplied by the trusted integration for this Guard lifetime.
    An endpoint or a KVCR process incarnation alone is not a router identity.
    Consumers poll snapshots and must expire a Guard that stops answering.
    Retention is bounded by the number of live confirmed entries.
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
        self._lock = Lock()
        self._closed = False
        self._sequence = 0
        self._confirmed: OrderedDict[int, tuple[BlockKey, ResidencySource]] = (
            OrderedDict()
        )
        self._hash_by_key: dict[BlockKey, int] = {}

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
        """Record fills from this source once, when their independent hint settles."""
        # The transfer protocol resolves one key per hash. Only a verified
        # single-group vLLM layout can establish that the copy is complete.
        if not blocks or source.vllm_group_count != 1:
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
                self._confirmed[native_hash] = (key, source)
                self._hash_by_key[key] = native_hash
                if len(self._confirmed) > _MAX_HASHES:
                    _, (old_key, _) = self._confirmed.popitem(last=False)
                    del self._hash_by_key[old_key]

    def snapshot(self, guard_endpoint: str) -> _ConfirmedSnapshot:
        """Read one immutable view without touching the Guard's cache core."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Guard residency is closed")
            self._sequence += 1
            sequence = self._sequence
            confirmed = tuple(self._confirmed.items())
        by_source: dict[ResidencySource, list[int]] = {}
        for native_hash, (_, source) in confirmed:
            by_source.setdefault(source, []).append(native_hash)
        return _ConfirmedSnapshot(
            self.guard_incarnation,
            guard_endpoint,
            sequence,
            self.compatibility_digest,
            tuple(
                _ConfirmedBatch(
                    source_id=source.source_id,
                    source_incarnation=source.source_incarnation,
                    endpoint=source.endpoint,
                    incarnation=source.incarnation,
                    rank=source.rank,
                    vllm_group_count=source.vllm_group_count,
                    complete_native_ids=tuple(sorted(hashes)),
                )
                for source, hashes in by_source.items()
            ),
        )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._confirmed.clear()
            self._hash_by_key.clear()
