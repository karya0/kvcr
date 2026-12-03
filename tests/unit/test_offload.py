# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Proactive offload of local DRAM to a remote KVCR (option C)."""

import ctypes

import msgspec
import pytest
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    _buffer_region,
    _decode_control_message,
    _new_kvcr,
    _poll_until,
    _wait_until,
)
from test_kvcr_remote_target import _CopyingWriteAgent, _Pair, _Peer

from kvcr.backends.remote_offload import _RemoteDramTarget
from kvcr.backends.remote_ops import _failed_result, _fetch_groups, _KeysToFetch
from kvcr.config import KVCRConfig, LocalDramOptions, RemoteOffloadOptions
from kvcr.policy import RemoteG2LRUPolicy
from kvcr.runtime.progress import _FAILED_RESULT
from kvcr.types import BlockKey, CacheTier, PlacementAction, QueryStatus

GUARD = "tcp://target:1"
_HIT = (QueryStatus.HIT, CacheTier.LOCAL_G2)
_MISS = (QueryStatus.MISS, None)


def _key(index: int) -> BlockKey:
    return BlockKey(index.to_bytes(8, "big"))


class _PrefixAdapter:
    def encode_to_router(self, key):
        return int.from_bytes(key[:8], "big")


class _ScoredPolicy(RemoteG2LRUPolicy):
    """Scores by key index; DROP routes a key away from the remote tier."""

    def __init__(self, scores, drop=()):
        self.scores, self.drop = scores, set(drop)

    def eviction_score(self, meta, source):
        return float(self.scores[int.from_bytes(meta.block_key[:8], "big")])

    def decide_eviction(self, meta, source):
        if int.from_bytes(meta.block_key[:8], "big") in self.drop:
            return (PlacementAction.DROP, None)
        return super().decide_eviction(meta, source)


class _FakeTarget:
    tier = CacheTier.REMOTE_G2

    def __init__(self):
        self.started: list[list[BlockKey]] = []
        self.outcomes: list[tuple[BlockKey, bool]] = []
        self.closed = False
        self.admitting = True

    def admits(self, key, record):
        return self.admitting

    def start(self, keys, deadline):
        self.started.append(list(keys))
        return keys

    def poll(self):
        outcomes, self.outcomes = self.outcomes, []
        return outcomes

    def close(self):
        self.closed = True


class _Worker(_Peer):
    """A _Peer that offloads to GUARD, with room for ``slots`` blocks and a
    framework buffer of twice that, block i filled with byte i."""

    def __init__(
        self,
        name="source",
        slots=4,
        *,
        watermark=50,
        max_in_flight=16,
        backoff_ms=1000,
        max_records=65536,
        policy=None,
        key_adapter=None,
    ):
        self.name = name
        self.primary = ctypes.create_string_buffer(
            b"".join(bytes([i]) * 16 for i in range(2 * slots)), 32 * slots
        )
        self.local = ctypes.create_string_buffer(16 * slots)
        self.agent = _CopyingWriteAgent(metadata=name.encode())
        self.control = FakeBytesControl(f"tcp://{name}:1", answers=False)
        self.events, self.results = [], {}
        self.kvcr = _new_kvcr(
            self.agent,
            FakePrimaryPinning(),
            self.control,
            KVCRConfig(
                nixl_agent_name=name,
                pool_layouts=[("", 16)],
                offload_low_watermark_percent=watermark,
                offload_max_in_flight=max_in_flight,
                offload_backoff_ms=backoff_ms,
                offload_max_moved_records=max_records,
            ),
            name=name,
            key_adapter=key_adapter or _PrefixAdapter(),
            framework_regions=[_buffer_region(self.primary, 16)],
            local_dram=LocalDramOptions(
                [("", ctypes.addressof(self.local), len(self.local))]
            ),
            inventory_sink=self.events.append,
            policy=policy,
            remote_offload=RemoteOffloadOptions(GUARD),
        )
        self.now = 0.0
        self.kvcr._core._clock = lambda: self.now

    def store(self, indices):
        self.agent.state = "DONE"
        handle = self.kvcr.deposit({_key(i): [self.ref(i)] for i in indices})
        results = dict(_poll_until(self.kvcr, lambda done: handle in dict(done)))
        self.agent.state = "PROC"
        assert all(result.success for result in results[handle].values())

    def fake_target(self) -> _FakeTarget:
        fake = _FakeTarget()
        self.kvcr._core._offloader._target = fake
        return fake

    def removed(self) -> set[BlockKey]:
        return {key for event in self.events if event.removed for key in event.keys}


class _OffloadPair(_Pair):
    def __init__(self, **options):
        self.source = _Worker("source", **options)
        self.target = _Peer("target", slots=4)
        self.offsets = [[0, 0], [0, 0]]
        self.delivered = set()


@pytest.fixture
def pairs():
    made = []

    def make(**options):
        made.append(_OffloadPair(**options))
        return made[-1]

    yield make
    for pair in made:
        pair.source.agent.state = pair.target.agent.state = "DONE"
        pair.until(pair.idle)


# U1
def test_offload_starts_lowest_scores_only_below_the_watermark():
    scores = {0: 5, 1: 3, 2: 1, 3: 4, 4: 0, 5: 2, 6: 6, 7: 7}
    worker = _Worker(slots=8, max_in_flight=2, policy=_ScoredPolicy(scores, drop={2}))
    fake = worker.fake_target()
    worker.store([0, 1, 2])  # 5 free of 8: at or above the 4-slot watermark
    worker.kvcr.poll_completed()
    assert fake.started == []
    # The deposit takes the free slots before its own blocks are evictable, so
    # admit nothing until every block can be ranked.
    fake.admitting = False
    worker.store([3, 4, 5, 6, 7])
    fake.admitting = True
    for _ in range(3):
        worker.kvcr.poll_completed()
    # Lowest scores first, key 2 routed to DROP, at most N in one batch.
    assert fake.started == [[_key(4), _key(5)]]
    assert worker.kvcr._core._offloader.in_flight == 2


# U2
def test_in_flight_is_bounded_and_the_allocator_can_still_drop():
    worker = _Worker(slots=4, max_in_flight=2)
    fake = worker.fake_target()
    worker.store([0, 1, 2, 3])
    for _ in range(3):
        worker.kvcr.poll_completed()
    assert fake.started == [[_key(0), _key(1)]]
    offloader = worker.kvcr._core._offloader
    assert offloader.in_flight == 2
    # The allocator drops in-flight key 0; its entry closes and one more starts,
    # never re-picking key 1.
    worker.store([4])
    assert worker.kvcr.query([_key(0)]) == [_MISS]
    assert _key(0) in worker.removed()
    assert fake.started == [[_key(0), _key(1)], [_key(2)]]
    assert offloader.in_flight == 2


# U3
def test_expired_batch_backs_off_then_resumes():
    worker = _Worker(slots=4, max_in_flight=2, backoff_ms=1000)
    fake = worker.fake_target()
    worker.store([0, 1, 2, 3])
    assert len(fake.started) == 1
    offloader = worker.kvcr._core._offloader
    # Deadline is abandon + operation timeout (5 s + 1 s by default).
    worker.now = 6.0
    worker.kvcr.poll_completed()
    assert offloader.in_flight == 0 and len(fake.started) == 1
    worker.now = 6.5
    worker.kvcr.poll_completed()
    assert len(fake.started) == 1
    worker.now = 7.0
    worker.kvcr.poll_completed()
    assert fake.started[1:] == [[_key(0), _key(1)]]
    # A reported failure does not pause; it only delays that key.
    fake.outcomes = [(_key(0), False), (_key(1), False)]
    worker.kvcr.poll_completed()
    assert offloader.moved == 0
    assert fake.started[2:] == [[_key(2), _key(3)]]


# U4
def test_remote_policy_drops_at_eviction_without_waiting():
    worker = _Worker(slots=2, watermark=0)
    core = worker.kvcr._core
    assert core._offloader is None
    worker.store([0, 1])
    meta = core._block_meta(_key(0), core._block_record_map[_key(0)], 16)
    assert core._policy.decide_eviction(meta, CacheTier.LOCAL_G2) == (
        PlacementAction.MOVE_TO,
        CacheTier.REMOTE_G2,
    )
    assert core._decide_eviction(meta, CacheTier.LOCAL_G2, 1.0) == (
        (PlacementAction.DROP, None),
        False,
    )
    worker.store([2])  # completes in one poll: no pending capacity eviction
    assert core._local_dram._pools._capacity_eviction_key is None
    assert worker.kvcr.query([_key(0), _key(2)]) == [_MISS, _HIT]
    assert worker.removed() == {_key(0)}


# U5
def test_remote_target_sends_one_move_built_from_keys():
    hashes = {1: 1, 2: b"bytes-hash", 3: -5, 4: 7, 5: 7, 6: 6}

    class Adapter:
        def encode_to_router(self, key):
            return hashes[int.from_bytes(key[:8], "big")]

    worker = _Worker(slots=8, watermark=0, key_adapter=Adapter())
    worker.store([1, 2, 3, 4, 5, 6])
    core = worker.kvcr._core
    target = _RemoteDramTarget(core, GUARD)
    with core._state_lock:
        admitted = [
            index
            for index in hashes
            if target.admits(_key(index), core._block_record_map[_key(index)])
        ]
        # Not an int, negative, or shared by two keys (C3): not admitted.
        assert admitted == [1, 6]
        assert target.start([_key(1), _key(6)], 1.0) == [_key(1), _key(6)]
        expected = _fetch_groups(core.resolve_keys([_key(1), _key(6)]))
        assert expected == _fetch_groups(core.resolve_hashes([1, 6])[0])

    def moves():
        return [
            (endpoint, raw)
            for endpoint, raw in worker.control.sent
            if _decode_control_message(raw)["type"] == "keys_to_fetch"
        ]

    _wait_until(lambda: moves())
    [(endpoint, raw)] = moves()
    message = msgspec.msgpack.decode(raw, type=_KeysToFetch)
    assert endpoint == GUARD and message.move and message.action_id is None
    assert message.groups == expected
    assert message.sender_control_endpoint == worker.control.endpoint
    assert message.sender_incarnation


# U6
@pytest.mark.parametrize("accepted", [True, False], ids=["accepted", "no_ack"])
def test_remote_target_moves_only_after_write_accepted(pairs, monkeypatch, accepted):
    pair = pairs(watermark=0)
    source, target = pair.source, pair.target
    source.store([3])
    core = source.kvcr._core
    key = _key(3)
    remote = _RemoteDramTarget(core, GUARD)
    held, send = [], target.control.send

    def hold_ack(endpoint, raw):
        if _decode_control_message(raw)["type"] == "write_accepted":
            held.append(raw)
            return True
        return send(endpoint, raw)

    if not accepted:
        monkeypatch.setattr(target.control, "send", hold_ack)
    with core._state_lock:
        assert remote.admits(key, core._block_record_map[key])
        remote.start([key], 0.0)
    source.agent.state = "DONE"
    if not accepted:
        pair.until(lambda: held)
        source.now = 100.0  # past the write's WAITING_ACK deadline
    pair.until(lambda: remote._outcomes and pair.idle())
    assert remote.poll() == [(key, accepted)]
    if accepted:
        assert key not in core._block_record_map
        assert source.removed() == {key}
        assert target.kvcr.query([key]) == [_HIT]
        assert bytes([3]) * 16 in bytes(target.local)
    else:
        assert source.kvcr.query([key]) == [_HIT]  # reopened
        assert source.removed() == set()


# U1 and U6 through the real target: the watermark starts a real move.
def test_offloader_moves_a_block_to_a_remote_kvcr(pairs):
    pair = pairs(slots=4, watermark=50)
    source, target = pair.source, pair.target
    source.store([0, 1, 2])  # 1 free of 4, below the 2-slot watermark
    offloader = source.kvcr._core._offloader
    assert offloader.in_flight == 1
    source.agent.state = "DONE"
    pair.until(lambda: offloader.moved == 1 and pair.idle())
    assert offloader.in_flight == 0
    # The moved-to record keeps key 0 fetchable from the remote, without a hint.
    assert source.kvcr.query([_key(i) for i in range(3)]) == [_FETCHABLE, _HIT, _HIT]
    assert source.removed() == {_key(0)}
    assert target.kvcr.query([_key(0)]) == [_HIT]
    # Two free slots meet the watermark: nothing else starts.
    pair.until(pair.idle)
    assert offloader.in_flight == 0


# U7
def test_offload_off_leaves_poll_unchanged(monkeypatch):
    worker = _Worker(slots=2, watermark=0)
    core = worker.kvcr._core
    assert core._offloader is None
    assert core._remote_fw_dram._sources.move_finished is None
    # Two deposits: one deposit cannot evict its own blocks to fit a third.
    worker.store([0, 1])
    worker.store([2])
    assert not any(
        _decode_control_message(raw)["type"] == "keys_to_fetch"
        for _, raw in worker.control.sent
    )


def test_offload_config_is_validated():
    def build(config_changes, *, control=True, offload=GUARD):
        local = ctypes.create_string_buffer(64)
        _new_kvcr(
            FakeNixlAgent(),
            FakePrimaryPinning(),
            FakeBytesControl("tcp://worker:1") if control else None,
            msgspec.structs.replace(
                KVCRConfig(nixl_agent_name="worker", pool_layouts=[("", 16)]),
                **config_changes,
            ),
            name="worker",
            local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]),
            remote_offload=None if offload is None else RemoteOffloadOptions(offload),
        )

    with pytest.raises(ValueError, match="requires remote_offload"):
        build({"offload_low_watermark_percent": 10}, offload=None)
    with pytest.raises(ValueError, match="must not be this KVCR"):
        build({}, offload="tcp://worker:1")
    with pytest.raises(ValueError, match="control endpoint"):
        build({}, control=False)
    with pytest.raises(ValueError, match="offload_max_in_flight"):
        build({"offload_max_in_flight": 0})
    with pytest.raises(ValueError, match="between 0 and 100"):
        build({"offload_low_watermark_percent": 101})


_FETCHABLE = (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)


def _start_writes_to(peer, endpoint) -> int:
    return sum(
        sent == endpoint and _decode_control_message(raw)["type"] == "start_write"
        for sent, raw in peer.control.sent
    )


def _moved_pair(pairs):
    """Source moves key 1 to the target by watermark; returns the pair."""
    pair = pairs(slots=4, watermark=50)
    source = pair.source
    source.store([1, 2, 3])  # 1 free of 4, below the 2-slot watermark
    source.agent.state = "DONE"
    pair.until(lambda: source.kvcr._core._offloader.moved == 1 and pair.idle())
    assert source.kvcr._core._moved_to == {_key(1): (GUARD, 1)}
    return pair


# Moved-to record: query and fetch back without a hint.
def test_moved_key_is_fetchable_without_a_hint_and_reads_back(pairs):
    pair = _moved_pair(pairs)
    source, target = pair.source, pair.target
    # No request id, no hint: the moved key is FETCHABLE from REMOTE_G2.
    assert source.kvcr.query([_key(1), _key(2), _key(9)]) == [
        _FETCHABLE,
        _HIT,
        _MISS,
    ]
    ctypes.memset(source.local, 0, len(source.local))
    target.agent.state = "DONE"
    writes = _start_writes_to(source, GUARD)
    handle = source.kvcr.fetch([_key(1)])
    pair.until(lambda: handle in source.results and pair.idle())
    result = source.results.pop(handle)[_key(1)]
    assert result.success
    assert _start_writes_to(source, GUARD) == writes + 1
    assert bytes([1]) * 16 in bytes(source.local)
    assert source.kvcr.release([result.release_handle]) == [
        (result.release_handle, True)
    ]
    assert _key(1) in source.kvcr._core._moved_to  # the Guard still holds it


def test_failed_fetch_back_clears_the_moved_to_entry(pairs):
    pair = _moved_pair(pairs)
    source, target = pair.source, pair.target
    with target.kvcr._core._state_lock:
        target.kvcr._core._invalidation_handler.submit([_key(1)])
    pair.until(lambda: target.kvcr.query([_key(1)]) == [_MISS])
    target.agent.state = "DONE"
    handle = source.kvcr.fetch([_key(1)])
    pair.until(lambda: handle in source.results and pair.idle())
    assert not source.results.pop(handle)[_key(1)].success
    assert _key(1) not in source.kvcr._core._moved_to
    assert source.kvcr.query([_key(1)]) == [_MISS]


def test_non_moved_keys_do_not_use_the_moved_to_record(pairs):
    pair = _moved_pair(pairs)
    source = pair.source
    writes = _start_writes_to(source, GUARD)
    handle = source.kvcr.fetch([_key(9)])
    pair.until(lambda: handle in source.results and pair.idle())
    assert not source.results.pop(handle)[_key(9)].success
    assert _start_writes_to(source, GUARD) == writes
    assert not source.kvcr._core._moved_fetches
    assert source.kvcr._core._moved_to == {_key(1): (GUARD, 1)}


def _locked_target(worker, slots_stored):
    worker.store(slots_stored)
    core = worker.kvcr._core
    return core, _RemoteDramTarget(core, GUARD)


def _start(core, target, keys, deadline):
    with core._state_lock:
        return target.start(keys, deadline)


# F1: a late move_finished still records; the sent entry is not pruned by time.
def test_late_move_finished_after_the_deadline_still_records():
    worker = _Worker(slots=8, watermark=0)
    core, target = _locked_target(worker, [1, 2])
    assert _start(core, target, [_key(1)], 6.0) == [_key(1)]
    worker.now = 7.0  # past the deadline; a later start does not drop the entry
    assert _start(core, target, [_key(2)], 13.0) == [_key(2)]
    target._move_finished((_key(1),), (), GUARD)
    assert target.moved_to == {_key(1): (GUARD, 1)}
    assert target.poll() == [(_key(1), True)]


# F1: expired but unfinished moves keep counting, so a stalled Guard gets no more.
def test_stalled_guard_bound_stops_new_starts():
    worker = _Worker(slots=8, watermark=0, max_in_flight=2)
    core, target = _locked_target(worker, [1, 2, 3])
    assert _start(core, target, [_key(1), _key(2)], 6.0) == [_key(1), _key(2)]
    worker.now = 7.0
    assert _start(core, target, [_key(3)], 13.0) == []
    target._move_finished((_key(1),), (), GUARD)  # the Guard answers, late
    assert _start(core, target, [_key(3)], 13.0) == [_key(3)]


# F2: only a Guard-side failure clears the moved-to record.
def test_fetch_failure_clears_the_record_only_on_the_source_side():
    worker = _Worker(slots=8, watermark=0)
    core = worker.kvcr._core
    core._moved_to[_key(1)] = (GUARD, 1)
    core._moved_to[_key(2)] = (GUARD, 2)
    core._moved_fetches[7] = (_key(1), _key(2))
    core._completion_queue.append(
        (7, {_key(1): _FAILED_RESULT, _key(2): _failed_result("remote_failure")})
    )
    assert [handle for handle, _ in worker.kvcr.poll_completed()] == [7]
    assert list(core._moved_to) == [_key(1)]


# F2: an invalidation from the Guard for a key it already holds is a finished move.
def test_invalidation_from_the_guard_records_moved_to():
    worker = _Worker(slots=8, watermark=0)
    core, target = _locked_target(worker, [1, 2])
    _start(core, target, [_key(1)], 6.0)
    target._invalidated("tcp://other:1", (_key(2),))
    assert target.moved_to == {}
    target._invalidated(GUARD, (_key(1), _key(2)))
    assert target.moved_to == {_key(1): (GUARD, 1), _key(2): (GUARD, 2)}
    assert target.poll() == [(_key(1), True)]
    assert not target._sent


# F3: the moved-to record is capped, oldest first.
def test_moved_to_cap_evicts_the_oldest():
    worker = _Worker(slots=8, watermark=0, max_records=2)
    core, target = _locked_target(worker, [1, 2, 3])
    for index in (1, 2, 3):
        target._invalidated(GUARD, (_key(index),))
    assert list(target.moved_to) == [_key(2), _key(3)]
    target._invalidated(GUARD, (_key(2),))  # a refreshed key is the newest
    target._invalidated(GUARD, (_key(1),))
    assert list(target.moved_to) == [_key(2), _key(1)]


# F4: a move of the same key to another destination is not ours.
def test_same_key_moved_to_two_destinations_records_only_the_guard():
    worker = _Worker(slots=8, watermark=0)
    core, target = _locked_target(worker, [1])
    _start(core, target, [_key(1)], 6.0)
    target._move_finished((_key(1),), (), "tcp://peer:1")
    assert target.moved_to == {} and target.poll() == []
    target._move_finished((_key(1),), (), GUARD)
    assert target.moved_to == {_key(1): (GUARD, 1)}
    assert target.poll() == [(_key(1), True)]


# A named-source (router hint) move ignores the moved-to record and leaves it be.
def test_named_source_move_with_a_moved_key_ignores_the_record(pairs):
    pair = _moved_pair(pairs)
    source = pair.source
    core = source.kvcr._core
    writes = _start_writes_to(source, GUARD)
    other = "tcp://peer:1"
    handle = core.fetch(
        [_key(1), _key(2)],
        source_endpoint=other,
        source_hashes={_key(1): 1},
        move=True,
    )
    assert handle not in core._moved_fetches
    assert _start_writes_to(source, GUARD) == writes
    assert core._moved_to == {_key(1): (GUARD, 1)}


# A moved key deferred for capacity still reads back from the Guard.
def test_capacity_deferred_moved_key_reads_back(pairs):
    pair = _moved_pair(pairs)
    source, target = pair.source, pair.target
    held = source.kvcr.fetch([_key(2), _key(3)])
    pair.until(lambda: held in source.results and pair.idle())
    claims = [r.release_handle for r in source.results.pop(held).values()]
    source.store([4, 5])
    target.agent.state = "DONE"
    handle = source.kvcr.fetch([_key(1)])
    assert source.kvcr.release(claims)
    pair.until(lambda: handle in source.results and pair.idle())
    assert source.results.pop(handle)[_key(1)].success


# U1 schedule: blocks of a deposit still copying are not offered to the target.
def test_blocks_mid_deposit_are_not_moved_until_the_deposit_settles():
    worker = _Worker(slots=4, watermark=50)
    keys_to_fetch = lambda: sum(  # noqa: E731
        _decode_control_message(raw)["type"] == "keys_to_fetch"
        for _, raw in worker.control.sent
    )
    worker.agent.state = "PROC"
    handle = worker.kvcr.deposit({_key(i): [worker.ref(i)] for i in range(4)})
    for _ in range(3):
        worker.kvcr.poll_completed()
    assert keys_to_fetch() == 0
    worker.agent.state = "DONE"
    _poll_until(worker.kvcr, lambda done: handle in dict(done))
    worker.agent.state = "PROC"
    worker.kvcr.poll_completed()
    assert worker.kvcr._core._offloader.in_flight > 0
    _wait_until(lambda: keys_to_fetch() > 0)
