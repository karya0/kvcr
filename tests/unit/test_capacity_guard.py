# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import json
from threading import Event

import msgspec
import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    _HintAction,
    _PrefixAdapter,
    _record_hint_results,
    _router_hint,
)
from test_hints_fetch import _envelope, _idle, _independent
from test_kvcr_remote_target import _Pair, _Peer

from kvcr.backends.remote_ops import (
    _FetchGroup,
    _KeysToFetch,
    _StartWrite,
    _TargetMetadata,
)
from kvcr.hints.hint_handler import _HintFetch, _IndependentHintHandler, _PendingHint
from kvcr.hints.results import HintResult, HintStatus
from kvcr.service import residency as residency_module
from kvcr.service.guard import _FirstWriterGate, _JsonlInventorySink
from kvcr.service.residency import (
    GuardResidency,
    ResidencySource,
    _load_residency,
    _publish_residency,
)
from kvcr.types import (
    BlockKey,
    CacheTier,
    OpEntryResult,
    OpEntryStatus,
    QueryStatus,
    Reason,
)

_LAYOUT = [("", 16)]
_DIGEST = "model-a"
_HIT = (QueryStatus.HIT, CacheTier.LOCAL_G2)
_MISS = (QueryStatus.MISS, None)


def _offer(incarnation="i1", layouts=_LAYOUT, digest=_DIGEST, endpoint="tcp://w:1"):
    return msgspec.msgpack.encode(
        _KeysToFetch(
            action_id="copy",
            message_id="m1",
            move=False,
            groups=(_FetchGroup((b"k",), (1,), ("",), (16,)),),
            sender_control_endpoint=endpoint,
            sender_incarnation=incarnation,
            pool_layouts=layouts,
            compatibility_digest=digest,
        )
    )


def test_capacity_gate_holds_first_writer_and_checks_new_incarnations():
    channel = FakeBytesControl("tcp://guard:1", answers=False)
    gate = _FirstWriterGate(channel)
    # Control messages received before the first writer must never be replayed.
    metadata = msgspec.msgpack.encode(_TargetMetadata())
    channel.incoming.extend(
        [metadata, _offer(endpoint=None), _offer(layouts=[("", 64)])]
    )
    assert not gate.take_first_writer(lambda layouts: layouts == _LAYOUT)
    channel.incoming.append(_offer())
    assert gate.take_first_writer(lambda layouts: layouts == _LAYOUT)
    # A restarted peer must supply its terms and cannot change its refusal.
    bare = _offer(layouts=None, digest=None)
    channel.incoming.extend(
        [
            bare,
            _offer("i2", layouts=None),
            _offer("i2", digest="other"),
            _offer("i2"),
            _offer("i3", digest=None),
            metadata,
        ]
    )
    assert [message for message, _ in gate.recv()] == [
        _offer(),
        bare,
        _offer("i3", digest=None),
        metadata,
    ]


def _key(native_hash, group=0):
    return BlockKey(native_hash.to_bytes(8, "big") + f"group-{group}".encode())


def _producer(peer, *keys):
    core = peer.kvcr._core
    core._key_adapter = _PrefixAdapter()
    remote = core._remote_fw_dram
    remote._options = msgspec.structs.replace(
        remote._options, compatibility_digest=_DIGEST
    )
    for index, key in enumerate(keys):
        peer.deposit(key, index)
    peer.agent.state = "DONE"


def _binding(peer):
    return {
        "endpoint": peer.control.endpoint,
        "incarnation": peer.kvcr.peer_incarnation,
        "source_id": peer.name,
        "source_incarnation": peer.name + "-owner",
    }


def _bind(pair, tmp_path, *producers, vllm_group_count=None):
    config = tmp_path / "sources.json"
    sources = [_binding(peer) for peer in producers]
    if vllm_group_count is not None:
        for source in sources:
            source["vllm_group_count"] = vllm_group_count
    config.write_text(json.dumps({"compatibility_digest": _DIGEST, "sources": sources}))
    pair.target.control.close = lambda: None
    target = pair.target.kvcr._core
    residency = target._guard_residency = _load_residency(config)
    gate = _FirstWriterGate(pair.target.control, residency)
    gate._initialized = True
    gate.pool_layouts, gate.compatibility_digest = _LAYOUT, _DIGEST
    target._remote_fw_dram._control = target.framework_control = gate
    target._remote_fw_dram._dangling_ops.incarnation = residency.guard_incarnation
    return residency


def _hint(pair, *hashes):
    return _envelope(
        _independent("copy", pair.target.control.endpoint, hashes, "kv.prefetch")
    )


def _copy(pair, reports, *hashes):
    count = len(reports)
    pair.source.kvcr.submit_hint(_hint(pair, *hashes))
    pair.until(lambda: len(reports) > count)
    _idle(pair)


def _invalidate(peer, *hashes):
    peer.kvcr.submit_hint(
        _envelope(
            _HintAction(
                "remove", "kv.invalidate", "1.0", {"block_hashes": list(hashes)}
            )
        )
    )


@pytest.mark.parametrize(
    "incarnation,digest,reason",
    [
        (None, _DIGEST, None),
        ("old", _DIGEST, Reason.SOURCE_RESTARTED),
        (None, "other", Reason.LAYOUT_MISMATCH),
    ],
)
def test_bound_guard_publishes_and_serves_confirmed_bytes(
    monkeypatch, tmp_path, incarnation, digest, reason
):
    pair = _Pair()
    worker, guard = pair.source, pair.target
    _producer(worker, _key(1), _key(2))
    residency = _bind(pair, tmp_path, worker)
    reports = _record_hint_results(monkeypatch, guard.kvcr)
    path = tmp_path / "inventory.jsonl"
    sink = _JsonlInventorySink(str(path), 0)
    guard.kvcr._core._hint_ack_sink = sink.ack
    guard.kvcr._core._inventory_sink_callback = sink
    try:
        _copy(pair, reports, 1, 2, 999)
        _invalidate(guard, 2)
    finally:
        sink.close()
    events = [json.loads(line) for line in path.read_text().splitlines()]
    (ack,) = [row for row in events if row.get("kind") == "hint_completed"]
    assert ack["block_hashes"] == [1, 2]
    assert {
        h for row in events if row.get("removed") is False for h in row["block_hashes"]
    } == {1, 2}
    assert [row["keys"] for row in events if row.get("removed")] == [[_key(2).hex()]]
    cut = tmp_path / "cut.json"
    with _publish_residency(residency, cut):
        snapshot = json.loads(cut.read_bytes())
    assert snapshot["sources"] == [
        {"source_id": "source", "source_incarnation": "source-owner", "hashes": [1]}
    ]

    _invalidate(worker, 1)
    assert worker.kvcr.query((_key(1),)) == [_MISS]
    remote = worker.kvcr._core._remote_fw_dram
    remote._options = msgspec.structs.replace(
        remote._options, compatibility_digest=digest
    )
    advice = _router_hint(guard.control.endpoint, (1,))
    advice.actions[0].payload["source_incarnation"] = (
        incarnation or snapshot["guard_incarnation"]
    )
    worker.kvcr.submit_hint(advice, "read")
    guard.agent.state = "DONE"
    op = worker.kvcr.deliver({_key(1): [worker.ref(1)]}, request_id="read")
    pair.until(lambda: op in worker.results)
    result = worker.results[op][_key(1)]
    assert result.success == (reason is None)
    if reason is None:
        assert worker.primary.raw[16:] == b"a" * 16
    else:
        assert result.reason == reason and not guard.agent.xfers


def test_bound_gate_checks_source_digest_and_layout_on_every_offer():
    channel = FakeBytesControl("tcp://guard:1", answers=False)
    residency = GuardResidency(
        "guard",
        {("tcp://w:1", "i1"): ResidencySource("worker", "owner")},
        compatibility_digest=_DIGEST,
    )
    gate = _FirstWriterGate(channel, residency)
    invalid = [_offer("old"), _offer(digest=None)]
    channel.incoming.extend(invalid)
    assert not gate.take_first_writer(lambda _: True)
    channel.incoming.append(_offer())
    assert gate.take_first_writer(lambda _: True)
    channel.incoming.extend([*invalid, _offer(layouts=[("", 8)])])
    assert [message for message, _ in gate.recv()] == [_offer()]


def test_local_hit_does_not_reassign_another_producers_copy(monkeypatch, tmp_path):
    pair = _Pair()
    first, second = pair.source, _Peer("second")
    _producer(first, _key(1))
    _producer(second, _key(1), _key(2))
    residency = _bind(pair, tmp_path, first, second)
    reports = _record_hint_results(monkeypatch, pair.target.kvcr)
    _copy(pair, reports, 1)

    pair.source = second
    pair.offsets[0] = [0, 0]
    pair.delivered.clear()
    _copy(pair, reports, 1, 2)
    assert [(row.source_id, row.hashes) for row in residency.snapshot().sources] == [
        (first.name, (1,)),
        (second.name, (2,)),
    ]
    _invalidate(pair.target, 1)
    _copy(pair, reports, 1)
    assert all(row.source_id == second.name for row in residency.snapshot().sources)


def test_ambiguous_native_hash_withdraws_the_published_copy(monkeypatch, tmp_path):
    pair = _Pair()
    worker = pair.source
    _producer(worker, _key(1))
    residency = _bind(pair, tmp_path, worker)
    reports = _record_hint_results(monkeypatch, pair.target.kvcr)
    _copy(pair, reports, 1)
    assert residency.snapshot().sources
    _invalidate(worker, 1)
    _producer(worker, _key(1, group=1))
    _copy(pair, reports, 1)
    assert pair.target.kvcr.query((_key(1), _key(1, group=1))) == [_HIT, _HIT]
    assert not residency.snapshot().sources


def test_source_restart_between_offer_and_pull_never_publishes(monkeypatch, tmp_path):
    pair = _Pair()
    worker = pair.source
    _producer(worker, _key(1))
    residency = _bind(pair, tmp_path, worker)
    source = worker.kvcr._core._remote_fw_dram._dangling_ops
    target = pair.target.kvcr._core._remote_fw_dram
    send = target._send_control

    def restart(progress, endpoint, message):
        if isinstance(message, _StartWrite):
            source.incarnation = "replacement"
        return send(progress, endpoint, message)

    monkeypatch.setattr(target, "_send_control", restart)
    reports = _record_hint_results(monkeypatch, pair.target.kvcr)
    _copy(pair, reports, 1)
    assert reports[-1].status is HintStatus.FAILED
    assert not residency.snapshot().sources


def test_local_hit_before_settlement_cannot_claim_fill_provenance(tmp_path):
    pair = _Pair()
    guard = pair.target
    _producer(guard, _key(1), _key(2))
    incarnation = guard.kvcr.peer_incarnation
    residency = _bind(pair, tmp_path, guard)
    source = residency.source(guard.control.endpoint, incarnation)
    core, acks = guard.kvcr._core, []
    core._hint_ack_sink = lambda _, hashes: acks.append(hashes)
    pending = _PendingHint(
        HintResult("copy", "kv.prefetch", HintStatus.ACCEPTED, failures={}),
        2,
        None,
        residency_source=source,
    )
    handler = _IndependentHintHandler(core)
    ok = OpEntryResult(OpEntryStatus.SUCCESS)
    pending.filled_residencies.update(
        (key, core._block_record_map[key].local_dram) for key in (_key(1), _key(2))
    )
    handler._complete(_HintFetch(pending, {1: _key(1)}), {_key(1): ok})
    local_hit = _PendingHint(
        HintResult("hit", "kv.prefetch", HintStatus.ACCEPTED, failures={}),
        1,
        None,
        residency_source=ResidencySource("second", "second-owner"),
    )
    handler._complete(_HintFetch(local_hit, {1: _key(1)}), {_key(1): ok})
    assert not residency.snapshot().sources
    _invalidate(guard, 1)
    handler._complete(_HintFetch(pending, {2: _key(2)}), {_key(2): ok})
    assert acks == [(1,), (2,)]
    assert [(row.source_id, row.hashes) for row in residency.snapshot().sources] == [
        (source.source_id, (2,)),
    ]


def test_snapshot_batch_eviction_bounds_both_indexes(monkeypatch):
    monkeypatch.setattr(residency_module, "_MAX_HASHES", 2)
    source = ResidencySource("worker", "owner")
    residency = GuardResidency("guard", {}, compatibility_digest=_DIGEST)
    residency.confirm(source, ((1, _key(1)), (2, _key(2))))
    residency.remove((_key(2),))
    residency.confirm(source, ((2, _key(2)),))
    assert set(residency._confirmed) == {2}
    assert set(residency._hash_by_key) == {_key(2)}
    assert [row.hashes for row in residency.snapshot().sources] == [(2,)]


def test_snapshot_publisher_resumes_after_transient_write_failure(
    monkeypatch, tmp_path
):
    residency = GuardResidency("guard", {}, compatibility_digest=_DIGEST)
    write = residency_module._write_residency_snapshot
    recovered = Event()

    def flaky_write(snapshot, path):
        if snapshot.sequence == 2:
            raise OSError("transient write failure")
        write(snapshot, path)
        if snapshot.sequence > 2:
            recovered.set()

    monkeypatch.setattr(residency_module, "_write_residency_snapshot", flaky_write)
    path = tmp_path / "cut.json"
    with _publish_residency(residency, path):
        assert recovered.wait(5)
    assert json.loads(path.read_text())["sequence"] >= 3


def test_copy_feed_publishes_only_complete_confirmed_ids(monkeypatch, tmp_path):
    pair = _Pair()
    worker, guard = pair.source, pair.target
    native_id = 10944118617442981928  # An unsigned native ID from the r24 capture.
    # The test adapter encodes the first eight bytes, unlike vLLM, so repeat
    # the ID there to drive the real hint path while preserving the vLLM suffix.
    native_bytes = native_id.to_bytes(8, "big")
    key = BlockKey(native_bytes + bytes(16) + native_bytes + bytes(4))
    _producer(worker, key)
    residency = _bind(pair, tmp_path, worker, vllm_group_count=1)
    reports = _record_hint_results(monkeypatch, guard.kvcr)
    _copy(pair, reports, native_id)

    path = tmp_path / "feed.json"
    endpoint = guard.control.endpoint
    with _publish_residency(residency, path, guard_endpoint=endpoint):
        cut = json.loads(path.read_bytes())
    assert cut["guard_endpoint"] == endpoint
    assert cut["guard_incarnation"] == guard.kvcr.peer_incarnation
    assert cut["compatibility_digest"] == _DIGEST
    assert cut["sources"] == [
        {
            **_binding(worker),
            "rank": 0,
            "vllm_group_count": 1,
            "complete_native_ids": [native_id],
        },
    ]

    _invalidate(guard, native_id)
    assert not residency.snapshot(endpoint).sources
    _copy(pair, reports, native_id)
    next_cut = residency.snapshot(endpoint)
    assert next_cut.sequence > cut["sequence"]
    assert next_cut.sources[0].complete_native_ids == (native_id,)
    residency.close()
    with pytest.raises(RuntimeError, match="closed"):
        residency.snapshot(endpoint)


@pytest.mark.parametrize(
    "group_count, group, native_id", [(None, 0, 1), (2, 0, 1), (1, 1, 1), (1, 0, 2)]
)
def test_copy_feed_withholds_unverified_or_partial_copy(
    tmp_path, group_count, group, native_id
):
    pair = _Pair()
    worker = pair.source
    residency = _bind(pair, tmp_path, worker, vllm_group_count=group_count)
    source = residency.source(worker.control.endpoint, worker.kvcr.peer_incarnation)
    assert source is not None
    key = BlockKey((1).to_bytes(8, "big") + group.to_bytes(4, "big"))
    residency.confirm(source, ((native_id, key),))
    assert not residency.snapshot(pair.target.control.endpoint).sources
