# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Request advice, independent transfers, and local cache hints."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import msgspec

from ..types import Reason
from .hint_types import (
    _Hint,
    _KVFetchHint,
    _KVInvalidateHint,
    _KVNoRetainHint,
    _KVPrefetchHint,
)
from .parser import reject_hint
from .results import HintResult, HintStatus

if TYPE_CHECKING:
    from ..backends.local_dram_pools import _LocalDramResidency
    from ..backends.remote_ops import _KeysToFetch
    from ..runtime.core import _KVCRCore
    from ..service.residency import ResidencySource
    from ..types import BlockKey, OpEntryResult, OpHandle
    from .dispatcher import HintDispatcher


logger = logging.getLogger(__name__)


class _HintHandler(ABC):
    """Base for handlers of one or more action types.

    ``submit`` runs on the caller's thread without the state lock and reports
    admission once. Handlers acquire the lock as needed for cache operations.
    """

    @abstractmethod
    def submit(
        self,
        hint: _Hint,
        request_id: str | None,
        message_id: str | None,
    ) -> None: ...

    def close(self) -> None:
        """Release handler state after the progress loop is quiescent."""


class _FetchHintHandler(_HintHandler):
    """Store request advice and apply any retention setting immediately."""

    def __init__(self, core: _KVCRCore, dispatcher: HintDispatcher) -> None:
        self._core = core  # backend access only
        self._dispatcher = dispatcher  # results

    def submit(
        self,
        hint: _Hint,
        request_id: str | None,
        message_id: str | None,
    ) -> None:
        hint = cast(_KVFetchHint, hint)
        _NoRetainHintHandler.apply(self._core, hint)
        # One store call per hint; the store's own rules apply (a later hint
        # replaces the request's hashes, a different source fails the request).
        admitted = self._core._remote_fw_dram.submit_hint(
            hint.source_endpoint,
            hint.block_hashes,
            request_id,
            evict_on_finish=hint.ACTION_TYPE == "kv.evict_on_fetch",
            source_incarnation=hint.source_incarnation,
        )
        rejected = request_id is not None and not admitted
        self._dispatcher.report(
            HintResult(
                action_id=hint.action_id,
                action_type=hint.ACTION_TYPE,
                status=HintStatus.REJECTED if rejected else HintStatus.ACCEPTED,
                reason=Reason.HINT_CONFLICT.value if rejected else None,
                request_id=request_id,
                message_id=message_id,
            )
        )
        if (
            admitted
            and hint.ACTION_TYPE == "kv.fetch"
            and hint.source_incarnation is not None
            and logger.isEnabledFor(logging.DEBUG)
        ):
            logger.debug(
                "KVCR_EVENT remote_hint_admitted request_id=%s message_id=%s "
                "action_id=%s source=%s source_incarnation=%s block_hashes=%s",
                request_id,
                message_id,
                hint.action_id,
                hint.source_endpoint,
                hint.source_incarnation,
                json.dumps(sorted(hint.block_hashes), separators=(",", ":")),
            )


class _NoRetainHintHandler(_HintHandler):
    """Set or clear retention advice on the receiving KVCR."""

    def __init__(self, core: _KVCRCore, dispatcher: HintDispatcher) -> None:
        self._core = core
        self._dispatcher = dispatcher

    def submit(
        self,
        hint: _Hint,
        request_id: str | None,
        message_id: str | None,
    ) -> None:
        hint = cast(_KVNoRetainHint, hint)
        self.apply(self._core, hint)
        self._dispatcher.report(
            HintResult(
                action_id=hint.action_id,
                action_type=hint.ACTION_TYPE,
                status=HintStatus.COMPLETED,
                request_id=request_id,
                message_id=message_id,
            )
        )

    @staticmethod
    def apply(core: _KVCRCore, hint: _KVFetchHint | _KVNoRetainHint) -> None:
        """Record standalone or piggybacked advice; a rule is just a hash."""
        if hint.no_retain is None:
            return
        if hint.no_retain:
            core._no_retain.update(hint.block_hashes)
        else:
            core._no_retain.difference_update(hint.block_hashes)


@dataclass
class _PendingHint:
    receipt: HintResult
    remaining: int
    # Move keys for which the owner has queued the source handoff.
    handed_off: set[BlockKey] | None
    # Hashes this destination now holds, for the completion ack.
    completed: list[tuple[int, BlockKey]] = field(default_factory=list)
    residency_source: ResidencySource | None = None
    source_incarnation: str | None = None
    filled_residencies: dict[BlockKey, _LocalDramResidency] = field(
        default_factory=dict
    )


@dataclass
class _HintFetch:
    hint: _PendingHint
    targets: dict[int, BlockKey]
    results: dict[BlockKey, OpEntryResult] = field(default_factory=dict)
    handle: OpHandle | None = None


class _IndependentHintHandler(_HintHandler):
    """Resolve independent hints for transfers or local invalidation."""

    def __init__(self, core: _KVCRCore) -> None:
        self._core = core
        self._received: deque[_KeysToFetch] = deque()
        # Layout fetches share one receipt and completion count per hint.
        self._pending_operations: dict[OpHandle, _HintFetch] = {}

    # Source: the hint's recipient.

    def submit(
        self,
        hint: _Hint,
        request_id: str | None,
        message_id: str | None,
    ) -> None:
        """Resolve hashes for local invalidation or a destination fetch.

        Admission reports the hashes that did not resolve; the destination
        reports one combined outcome for all forwarded groups under the same
        action and message IDs.
        """
        from ..backends.remote_ops import _FetchGroup, _KeysToFetch

        hint = cast(_KVPrefetchHint | _KVInvalidateHint, hint)
        core = self._core
        if core._local_dram is None:
            reason = "source_has_no_managed_dram"
        elif isinstance(hint, _KVPrefetchHint) and hint.destination_endpoint == getattr(
            core.framework_control, "endpoint", None
        ):
            reason = "self_destination"
        else:
            reason = None
        if reason is not None:
            core._hints_dispatcher.report(
                reject_hint(
                    hint.action_id, hint.ACTION_TYPE, reason, message_id, request_id
                )
            )
            return
        groups, failures = core.resolve_hashes(hint.block_hashes)
        status = HintStatus.ACCEPTED if groups else HintStatus.FAILED
        if isinstance(hint, _KVInvalidateHint):
            by_hash = {h: k for group in groups.values() for k, h in group.items()}
            for fetch in self._pending_operations.values():
                handed_off = fetch.hint.handed_off
                if handed_off is None:
                    continue
                for h in hint.block_hashes & fetch.targets.keys():
                    key = fetch.targets[h]
                    # An indexed hash must identify this particular move target.
                    if core._block_hash_map.get(h, key) != key:
                        continue
                    result = fetch.results.get(key)
                    if key not in handed_off and (result is None or result.success):
                        failures[h] = "protected"
                        by_hash.pop(h, None)
            with core._state_lock:
                queued = set(core._invalidation_handler.submit(by_hash.values()))
                core._drain_invalidation()
            for h, key in by_hash.items():
                if key not in queued:
                    failures[h] = "protected"
            status = HintStatus.COMPLETED if queued else HintStatus.FAILED
        elif groups:
            core._progress.submit(
                _KeysToFetch(
                    action_id=hint.action_id,
                    message_id=message_id,
                    move=hint.ACTION_TYPE == "kv.move",
                    groups=tuple(
                        _FetchGroup(
                            keys=tuple(hashes_by_key),
                            block_hashes=tuple(hashes_by_key.values()),
                            key_layout=layout,
                            sizes=sizes,
                        )
                        for (layout, sizes), hashes_by_key in groups.items()
                    ),
                    source_control_endpoint=hint.destination_endpoint,
                )
            )
        core._hints_dispatcher.report(
            HintResult(
                action_id=hint.action_id,
                action_type=hint.ACTION_TYPE,
                status=status,
                request_id=request_id,
                message_id=message_id,
                failures=failures or None,
            )
        )

    # Destination: the request's recipient.

    def receive(self, request: _KeysToFetch) -> None:
        """Queue a source's request; ``poll`` starts it outside the state lock."""
        self._received.append(request)

    def poll(self) -> None:
        while self._received:
            self.requested(self._received.popleft())

    def register_fetch(self, handle: OpHandle, fetch: _HintFetch) -> None:
        # Admission can publish evictions before core.fetch returns.
        fetch.handle = handle
        self._pending_operations[handle] = fetch

    def requested(self, request: _KeysToFetch) -> None:
        """Fetch the requested blocks through the existing copy/move path."""
        core = self._core
        failures: dict[int, str] = {}
        receipt = HintResult(
            action_id=request.action_id,
            action_type="kv.move" if request.move else "kv.prefetch",
            status=HintStatus.ACCEPTED,
            message_id=request.message_id,
            failures=failures,
        )
        source = request.sender_control_endpoint
        groups = request.groups
        key_count = sum(len(group.keys) for group in groups)
        residency = core._guard_residency
        binding = (
            residency.source(source, request.sender_incarnation) if residency else None
        )
        if core._local_dram is None:
            reason = "destination_has_no_managed_dram"
        elif not source or not request.sender_incarnation:
            reason = "invalid_request"
        elif residency is not None and binding is None:
            reason = "unbound_residency_source"
        elif (
            request.sender_incarnation == core._remote_fw_dram._dangling_ops.incarnation
        ):
            # An alias of this node's own endpoint: a move must not drop its
            # own copies through a self-addressed invalidation.
            reason = "self_source"
        elif (
            not groups
            or any(
                not group.keys or len(group.keys) != len(group.block_hashes)
                for group in groups
            )
            or len({key for g in groups for key in g.keys}) != key_count
            or len({h for g in groups for h in g.block_hashes if h >= 0}) != key_count
        ):
            reason = "invalid_request"
        else:
            reason = None
        if reason is not None:
            hashes = (h for group in groups for h in group.block_hashes)
            core._hints_dispatcher.report(
                msgspec.structs.replace(
                    receipt,
                    status=HintStatus.FAILED,
                    reason=reason,
                    failures=dict.fromkeys(hashes, reason) or None,
                )
            )
            return

        pending = _PendingHint(
            receipt,
            len(groups),
            set() if request.move else None,
            residency_source=binding,
            source_incarnation=request.sender_incarnation if binding else None,
        )
        # Move protection starts with each layout group's fetch. An inventory
        # callback that calls submit_hint() can still invalidate a key in a later group.
        for group in groups:
            operation = _HintFetch(pending, dict(zip(group.block_hashes, group.keys)))
            if self._layout_sizes(group.key_layout) != group.sizes:
                self._complete(operation, {}, reason="incompatible_layout")
                continue
            try:
                core.fetch(
                    group.keys,
                    expected_layout=list(group.key_layout),
                    source_endpoint=source,
                    source_hashes=dict(zip(group.keys, group.block_hashes)),
                    move=request.move,
                    hint_fetch=operation,
                )
            except Exception as error:
                if operation.handle is not None:
                    self._pending_operations.pop(operation.handle, None)
                # Fatal progress failures retain their ordinary API behavior.
                core._progress.raise_if_failed()
                # Fail this group without escaping the owner's poll. Layout
                # conflicts are expected; anything else warns once.
                if not isinstance(error, ValueError):
                    core._hints_dispatcher.warn_handler_error(
                        receipt.action_type, "admission"
                    )
                self._complete(operation, {})

    def _layout_sizes(self, layout: tuple[str, ...]) -> tuple[int, ...] | None:
        """Return piece sizes for a layout this destination can store."""
        core = self._core
        try:
            core._validate_expected_layout(list(layout))
        except ValueError:
            return None
        return tuple(core._block_sizes[label.partition(":")[0]] for label in layout)

    def finish(self, completed):
        """Consume independent completions and return framework operations."""
        framework = []
        for handle, entries in completed:
            operation = self._pending_operations.pop(handle, None)
            if operation is None:
                framework.append((handle, entries))
                continue
            self._complete(operation, entries)
        return framework

    def _complete(
        self,
        fetch: _HintFetch,
        results: dict[BlockKey, OpEntryResult],
        *,
        reason: str = "operation_failed",
    ) -> None:
        """Release this group's claims; report once all groups have settled."""
        handles = tuple(
            result.release_handle
            for result in results.values()
            if result.release_handle is not None
        )
        if handles:
            self._core.release(handles)
        pending = fetch.hint
        receipt = pending.receipt
        failures = receipt.failures
        assert failures is not None
        for block_hash, key in fetch.targets.items():
            result = results.get(key)
            if (
                result is None
                or not result.success
                or (pending.handed_off is not None and key not in pending.handed_off)
            ):
                failures[block_hash] = reason
            else:
                pending.completed.append((block_hash, key))
        pending.remaining -= 1
        if pending.remaining:
            return
        core = self._core
        ack = core._hint_ack_sink
        if ack is not None or pending.residency_source is not None:
            # Exclude evictions, reused hashes and ambiguous hashes at settle.
            # Residency additionally requires a readable DRAM copy.
            with core._state_lock:
                index = core._block_hash_map
                held = tuple(
                    (h, key) for h, key in pending.completed if index.get(h) == key
                )
                if pending.residency_source is not None:
                    readable = core._local_dram._pools._source_state.index
                    # A local hit can succeed before the writer's other groups
                    # settle. Only this hint's actual, still-resident fills count.
                    core._guard_residency.confirm(
                        pending.residency_source,
                        tuple(
                            (h, key)
                            for h, key in held
                            if key in pending.filled_residencies
                            and readable.get(key)
                            and core._block_record_map[key].local_dram
                            is pending.filled_residencies[key]
                        ),
                    )
            if ack is not None and held:
                ack(receipt, tuple(h for h, _ in held))
        core._hints_dispatcher.report(
            msgspec.structs.replace(
                receipt,
                status=HintStatus.FAILED if failures else HintStatus.COMPLETED,
                failures=failures or None,
            )
        )

    def close(self) -> None:
        self._received.clear()
        self._pending_operations.clear()
