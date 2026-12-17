# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Carry native source metadata through a capacity Guard copy."""

import os
from pathlib import Path

import msgspec
import pytest
from _kvcr_test_utils import _decode_control_message, _HintAction, _poll_until
from test_capacity_guard import _set_digest
from test_capacity_guard import guard_pair as guard_pair
from test_hints_fetch import _envelope, _idle, _independent

from kvcr.hints.results import HintStatus
from kvcr.runtime.routing_inventory import _RoutingInventory
from kvcr.types import BlockKey, CacheTier, QueryStatus, RoutingBlock

_DEFAULT = (
    RoutingBlock(1001, 71, 31, None, 0),
    RoutingBlock(1002, 72, 32, 71, 1),
)
_HIT = (QueryStatus.HIT, CacheTier.LOCAL_G2)
_MISS = (QueryStatus.MISS, None)


def _stage(pair, blocks, monkeypatch):
    source, target = pair.source, pair.target
    source_core = source.kvcr._core
    target_core = target.kvcr._core
    target_core._key_adapter = None
    _set_digest(pair, pair.gate.compatibility_digest)
    # Free the preloaded slot. Keep distinct layouts within the same pool so
    # the source forms two _FetchGroup entries, then submit the suffix first.
    _invalidate(source, 123)
    keys = tuple(
        BlockKey(block.native_hash.to_bytes(8, "big") + b"kvcr-key") for block in blocks
    )
    root, suffix = keys
    source.deposit(root)
    source.agent.state = "DONE"
    op = source.kvcr.deposit({suffix: [source.ref(1, ":tail")]})
    assert dict(_poll_until(source.kvcr, bool))[op][suffix].success
    by_key = dict(zip(keys, blocks, strict=True))
    monkeypatch.setattr(source_core, "_routing_block", lambda key, _: by_key[key])
    resolve = source_core.resolve_hashes

    def suffix_first(hashes):
        groups, failures = resolve(hashes)
        return dict(sorted(groups.items(), reverse=True)), failures

    monkeypatch.setattr(source_core, "resolve_hashes", suffix_first)
    events = []
    target_core._routing_inventory = _RoutingInventory(
        target_core, lambda stored, removed: events.append((stored, removed))
    )
    return keys, events


def _invalidate(peer, block_hash):
    peer.kvcr.submit_hint(
        _envelope(
            _HintAction(
                "remove", "kv.invalidate", "1.0", {"block_hashes": [block_hash]}
            )
        )
    )


def _copy(pair, blocks):
    pair.source.kvcr.submit_hint(
        _envelope(
            _independent(
                "copy",
                pair.target.control.endpoint,
                tuple(block.native_hash for block in blocks),
                "kv.prefetch",
            )
        )
    )
    pair.until(lambda: pair.target_reports)
    _idle(pair)
    messages = [
        decoded
        for _, wire in pair.source.control.sent
        if (decoded := _decode_control_message(wire))["type"] == "keys_to_fetch"
    ]
    assert len(messages) == 1
    forwarded = messages[0]
    assert [group["block_hashes"] for group in forwarded["groups"]] == [
        [blocks[1].native_hash],
        [blocks[0].native_hash],
    ]
    return forwarded


def test_native_metadata_crosses_capacity_transfer(guard_pair, monkeypatch):
    """Optionally exchange actual normalized metadata with Dynamo's CPU test."""
    input_file = os.getenv("GAAS_BRIDGE_INPUT")
    blocks = (
        msgspec.json.decode(
            Path(input_file).read_bytes(), type=tuple[RoutingBlock, ...]
        )
        if input_file
        else _DEFAULT
    )
    pair = guard_pair
    keys, events = _stage(pair, blocks, monkeypatch)
    wire = _copy(pair, blocks)
    assert [block["native_hash"] for block in wire["routing_blocks"]] == [
        blocks[1].native_hash,
        blocks[0].native_hash,
    ]
    assert pair.target_reports[-1].status is HintStatus.COMPLETED
    assert pair.target.kvcr.query(keys) == [_HIT, _HIT]
    assert events == [(blocks, ())]
    if output_file := os.getenv("GAAS_BRIDGE_OUTPUT"):
        Path(output_file).write_bytes(msgspec.json.encode(events[0][0]))

    # Remove the suffix via the normal owner's hint path. The eviction event
    # carries the previously published native ID even after the key is gone.
    _invalidate(pair.target, blocks[1].native_hash)
    assert pair.target.kvcr.query(keys) == [_HIT, _MISS]
    assert events == [(blocks, ()), ((), (blocks[1],))]


@pytest.mark.parametrize(
    "failure", ["mismatch", "missing_parent", "partial", "duplicate_routing_id"]
)
def test_does_not_publish_unproven_prefix(guard_pair, monkeypatch, failure):
    pair = guard_pair
    root, suffix = _DEFAULT
    blocks = (root, suffix)
    if failure == "missing_parent":
        blocks = (root, msgspec.structs.replace(suffix, parent_hash=999))
    elif failure == "duplicate_routing_id":
        blocks = (root, msgspec.structs.replace(suffix, routing_hash=root.routing_hash))
    keys, events = _stage(pair, blocks, monkeypatch)
    if failure == "mismatch":
        monkeypatch.setattr(pair.source.kvcr._core, "_routing_block", lambda *_: suffix)
    elif failure == "partial":
        handler = pair.target.kvcr._core._independent_hint_handler
        sizes = handler._layout_sizes
        monkeypatch.setattr(
            handler,
            "_layout_sizes",
            lambda layout: sizes(layout) if layout != ("",) else None,
        )
    _copy(pair, blocks)
    if failure == "partial":
        assert pair.target_reports[-1].status is HintStatus.FAILED
        assert pair.target.kvcr.query(keys) == [_MISS, _HIT]
    else:
        assert pair.target_reports[-1].status is HintStatus.COMPLETED
        assert pair.target.kvcr.query(keys) == [_HIT, _HIT]
    assert events == (
        [((root,), ())] if failure in {"missing_parent", "duplicate_routing_id"} else []
    )


def test_second_key_with_same_native_hash_withdraws_residency(guard_pair, monkeypatch):
    pair = guard_pair
    root, suffix = _DEFAULT
    keys, events = _stage(pair, _DEFAULT, monkeypatch)
    _copy(pair, _DEFAULT)
    _invalidate(pair.target, suffix.native_hash)  # Leave room for a second root.
    _invalidate(pair.source, root.native_hash)
    other_key = BlockKey(root.native_hash.to_bytes(8, "big") + b"other-key")
    pair.source.deposit(other_key)
    monkeypatch.setattr(pair.source.kvcr._core, "_routing_block", lambda *_: root)
    pair.source.agent.state = "DONE"
    pair.target_reports.clear()
    pair.source.kvcr.submit_hint(
        _envelope(
            _independent(
                "collision",
                pair.target.control.endpoint,
                (root.native_hash,),
                "kv.prefetch",
            )
        )
    )
    pair.until(lambda: pair.target_reports)
    _idle(pair)
    assert pair.target_reports[-1].status is HintStatus.COMPLETED
    assert pair.target.kvcr.query((keys[0], other_key)) == [_HIT, _HIT]
    assert events == [
        (_DEFAULT, ()),
        ((), (suffix,)),
        ((), (root,)),
    ]
