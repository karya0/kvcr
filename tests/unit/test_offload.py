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
    _HintAction,
    _HintEnvelope,
    _new_kvcr,
    _poll_until,
    _wait_until,
)
from test_kvcr_remote_target import _CopyingWriteAgent, _Pair, _Peer

from kvcr.backends.remote_offload import _RemoteDramTarget
from kvcr.backends.remote_ops import (
    _failed_result,
    _fetch_groups,
    _Invalidate,
    _KeysToFetch,
    _LocalEviction,
)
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
    # One fresh id per batch, kept for each of its keys.
    assert isinstance(message.move_id, int)
    assert {sent.move_id for sent in target._sent.values()} == {message.move_id}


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
        remote.start([key], 6.0)  # the source pin admits only before it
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
    result = source.results.pop(handle)[_key(1)]
    assert not result.success and result.reason == "not_resident"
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


def _hold_moves(monkeypatch, worker) -> list[bytes]:
    """Keep the worker's keys_to_fetch requests from reaching the Guard."""
    held, send = [], worker.control.send

    def hold(endpoint, raw):
        if _decode_control_message(raw)["type"] == "keys_to_fetch":
            held.append(raw)
            return True
        return send(endpoint, raw)

    monkeypatch.setattr(worker.control, "send", hold)
    return held


def _spy_admissions(core) -> list:
    """Record each source-pin admission as (move_id, keys, admitted)."""
    calls, sources = [], core._remote_fw_dram._sources
    admit = sources.admit_move

    def spy(move_id, keys):
        admitted = admit(move_id, keys)
        calls.append((move_id, set(keys), admitted))
        return admitted

    sources.admit_move = spy
    return calls


def _move_id(raw: bytes) -> int:
    return msgspec.msgpack.decode(raw, type=_KeysToFetch).move_id


def _start_writes_for(peer, key) -> int:
    return sum(
        (message := _decode_control_message(raw))["type"] == "start_write"
        and bytes(key) in message["keys"]
        for _, raw in peer.control.sent
    )


# T7 (F1): a move the source pin admitted before the deadline records, even
# when it finishes after it; a later start keeps its entry.
def test_move_admitted_before_the_deadline_records_when_it_finishes_late(
    pairs, monkeypatch
):
    pair = pairs(watermark=0)
    source, target = pair.source, pair.target
    source.store([1, 2])
    core = source.kvcr._core
    remote = _RemoteDramTarget(core, GUARD)
    held, send = [], target.control.send

    def hold_ack(endpoint, raw):
        if _decode_control_message(raw)["type"] == "write_accepted":
            held.append(raw)
            return True
        return send(endpoint, raw)

    monkeypatch.setattr(target.control, "send", hold_ack)
    key = _key(1)
    assert _start(core, remote, [key], 0.5) == [key]
    source.agent.state = "DONE"
    pair.until(lambda: held)
    assert remote._sent[key].started
    source.now = 0.7  # past the offloader's deadline, inside the write's
    assert _start(core, remote, [_key(2)], 6.7) == [_key(2)]
    assert remote._sent[key].started
    pair.until(lambda: len(held) == 2)
    source.control.incoming.extend(held)
    pair.until(lambda: len(remote._outcomes) == 2 and pair.idle())
    assert sorted(remote.poll()) == [(_key(1), True), (_key(2), True)]
    assert remote.moved_to[key] == (GUARD, 1)
    assert source.removed() == {_key(1), _key(2)}


# T7 (F1): a start_write that arrives after its batch was abandoned moves nothing.
def test_start_write_after_abandonment_moves_nothing(pairs, monkeypatch):
    pair = pairs(watermark=0)
    source, target = pair.source, pair.target
    source.store([1])
    core = source.kvcr._core
    remote = _RemoteDramTarget(core, GUARD)
    held = _hold_moves(monkeypatch, source)
    calls = _spy_admissions(core)
    key = _key(1)
    assert _start(core, remote, [key], 6.0) == [key]
    _wait_until(lambda: held)
    source.now = 6.5  # the offloader has abandoned the batch
    source.agent.state = "DONE"
    target.control.incoming.extend(held)
    pair.until(lambda: calls and pair.idle())
    assert [admitted for *_, admitted in calls] == [set()]
    assert source.kvcr.query([key]) == [_HIT]
    assert source.removed() == set()
    assert target.kvcr.query([key]) == [_MISS]
    assert remote.moved_to == {} and remote.poll() == []


# F1 (P2): a Guard that does not echo move_id cannot skip admission.
def test_echo_less_guard_move_write_moves_nothing(pairs, monkeypatch):
    pair = pairs(watermark=0)
    source, target = pair.source, pair.target
    source.store([1])
    core = source.kvcr._core
    remote = _RemoteDramTarget(core, GUARD)
    held = _hold_moves(monkeypatch, source)
    key = _key(1)
    assert _start(core, remote, [key], 6.0) == [key]
    _wait_until(lambda: held)
    request = msgspec.msgpack.decode(held[0], type=_KeysToFetch)
    request.move_id = None  # the Guard never sees, so never echoes, an id
    source.agent.state = "DONE"
    target.control.incoming.append(msgspec.msgpack.encode(request))
    pair.until(lambda: pair.idle() and _start_writes_for(target, key))
    assert source.kvcr.query([key]) == [_HIT]
    assert source.removed() == set()
    assert remote.moved_to == {} and remote.poll() == []


def _router_move(worker, destination):
    """A router kv.move of key 1 from ``worker`` to ``destination``."""
    action = _HintAction(
        "move", "kv.move", "1.0",
        {"destination_control_endpoint": destination, "block_hashes": [1]},
    )  # fmt: skip
    worker.kvcr.submit_hint(_HintEnvelope("0.1", "m1", [action]))


def _router_move_arriving_at(pairs, monkeypatch, offload, now):
    """The source offloads to ``offload``; its router kv.move of key 1 to the
    target, sent at time 0, reaches the target at ``now``."""
    pair = pairs(watermark=0)
    source, target = pair.source, pair.target
    source.store([1])
    remote = _RemoteDramTarget(source.kvcr._core, offload)
    held = _hold_moves(monkeypatch, source)
    _router_move(source, target.control.endpoint)
    _wait_until(lambda: held)
    source.now = now
    source.agent.state = "DONE"
    target.control.incoming.extend(held)
    pair.until(lambda: pair.idle() and _start_writes_for(target, _key(1)))
    return pair, remote


# F1: an offloading source still serves the router kv.move it sent, whether
# the destination is its Guard or another worker.
@pytest.mark.parametrize(
    "offload", [GUARD, "tcp://elsewhere:1"], ids=["to_guard", "to_worker"]
)
def test_router_move_on_an_offloading_source_moves(pairs, monkeypatch, offload):
    pair, remote = _router_move_arriving_at(pairs, monkeypatch, offload, 0.5)
    source, target, key = pair.source, pair.target, _key(1)
    pair.until(lambda: source.removed() == {key} and pair.idle())
    assert source.kvcr.query([key]) == [_MISS]
    assert target.kvcr.query([key]) == [_HIT]
    assert remote.moved_to == {} and remote.poll() == []
    assert source.kvcr._core._remote_fw_dram._sources.router_moves == {}


# F1: a router kv.move consent lapses with the operation timeout.
def test_expired_router_move_consent_moves_nothing(pairs, monkeypatch):
    pair, remote = _router_move_arriving_at(pairs, monkeypatch, GUARD, 1.5)
    source, target, key = pair.source, pair.target, _key(1)
    assert source.kvcr.query([key]) == [_HIT]
    assert source.removed() == set()
    assert target.kvcr.query([key]) == [_MISS]
    assert remote.moved_to == {} and remote.poll() == []
    assert source.kvcr._core._remote_fw_dram._sources.router_moves == {}


# F1: a router kv.move consent admits one write; a later echo-less Guard write
# of the same key moves nothing.
def test_used_router_move_consent_admits_no_echo_less_write(pairs, monkeypatch):
    pair = pairs(watermark=0)
    source, target = pair.source, pair.target
    source.store([1])
    core = source.kvcr._core
    remote = _RemoteDramTarget(core, GUARD)
    key = _key(1)
    _router_move(source, target.control.endpoint)
    source.agent.state = "DONE"
    pair.until(lambda: source.removed() == {key} and pair.idle())
    assert source.kvcr.query([key]) == [_MISS]
    # The key returns to the source and leaves the Guard, so the Guard writes
    # rather than answering with an invalidate.
    with target.kvcr._core._state_lock:
        target.kvcr._core._invalidation_handler.submit([key])
    pair.until(lambda: target.kvcr.query([key]) == [_MISS])
    source.store([1])
    held = _hold_moves(monkeypatch, source)
    assert _start(core, remote, [key], 6.0) == [key]
    _wait_until(lambda: held)
    request = msgspec.msgpack.decode(held[0], type=_KeysToFetch)
    request.move_id = None  # the Guard never sees, so never echoes, an id
    writes = _start_writes_for(target, key)
    source.agent.state = "DONE"
    target.control.incoming.append(msgspec.msgpack.encode(request))
    pair.until(lambda: pair.idle() and _start_writes_for(target, key) > writes)
    assert source.kvcr.query([key]) == [_HIT]
    assert target.kvcr.query([key]) == [_MISS]
    assert remote.moved_to == {} and remote.poll() == []


# F1 (P2): consent is spent even when its key is excluded (pending at the
# source), so a later echo-less Guard write of that key moves nothing.
def test_excluded_router_move_consent_admits_no_echo_less_write(pairs, monkeypatch):
    pair = pairs(watermark=0)
    source, target = pair.source, pair.target
    source.store([1])
    key = _key(1)
    _RemoteDramTarget(source.kvcr._core, GUARD)  # installs the admit_move gate
    held = _hold_moves(monkeypatch, source)
    _router_move(source, target.control.endpoint)
    _wait_until(lambda: held)
    source.now = 0.5  # inside the consent window
    source.agent.state = "DONE"
    handler = source.kvcr._core._invalidation_handler
    with source.kvcr._core._state_lock:
        handler._pending[key] = (None, None)  # key is pending at the source
    target.control.incoming.append(held[0])  # the router write: key excluded
    pair.until(lambda: pair.idle() and _start_writes_for(target, key))
    with source.kvcr._core._state_lock:
        handler._pending.pop(key)
    assert source.removed() == set()
    request = msgspec.msgpack.decode(held[0], type=_KeysToFetch)
    request.move_id = None  # an echo-less Guard write, no router consent left
    writes = _start_writes_for(target, key)
    target.control.incoming.append(msgspec.msgpack.encode(request))
    pair.until(lambda: pair.idle() and _start_writes_for(target, key) > writes)
    assert source.kvcr.query([key]) == [_HIT]
    assert source.removed() == set()
    assert target.kvcr.query([key]) == [_MISS]
    assert source.kvcr._core._remote_fw_dram._sources.router_moves == {}


# F1: started moves keep counting against the bound until they finish.
def test_stalled_guard_bound_stops_new_starts():
    worker = _Worker(slots=8, watermark=0, max_in_flight=2)
    core, target = _locked_target(worker, [1, 2, 3])
    keys = [_key(1), _key(2)]
    assert _start(core, target, keys, 6.0) == keys
    move_id = target._sent[_key(1)].move_id
    with core._state_lock:
        assert target._admit_move(move_id, keys) == set(keys)
        core._invalidation_handler.submit(keys)  # as the source pin does
    worker.now = 7.0
    assert _start(core, target, [_key(3)], 13.0) == []
    with core._state_lock:
        target._move_finished((_key(1),), (), move_id)  # the Guard answers, late
    assert _start(core, target, [_key(3)], 13.0) == [_key(3)]


# T1 (F1): a Guard stalled over three timeout/backoff cycles moves at most
# max_in_flight keys once it answers every request it was sent.
def test_stalled_guard_moves_at_most_max_in_flight_when_it_answers(pairs, monkeypatch):
    policy = _ScoredPolicy({i: i for i in range(8)})
    pair = pairs(slots=8, watermark=50, max_in_flight=1, policy=policy)
    source, target = pair.source, pair.target
    held = _hold_moves(monkeypatch, source)
    calls = _spy_admissions(source.kvcr._core)
    source.store([0, 1, 2, 3, 4, 5])  # 2 free of 8, below the 4-slot watermark
    offloader = source.kvcr._core._offloader
    for cycle in range(3):
        _wait_until(lambda: len(held) == cycle + 1)  # noqa: B023
        assert offloader.in_flight == 1
        source.now += 6.0  # the offloader's deadline
        pair.pump()
        policy.drop.add(cycle)  # the next batch offers the next key
        source.now += 1.0  # the backoff
        pair.pump()
    _wait_until(lambda: len(held) == 4)
    assert len({_move_id(raw) for raw in held}) == 4
    source.agent.state = "DONE"
    target.control.incoming.extend(held)
    pair.until(lambda: len(calls) == 4 and offloader.moved == 1 and pair.idle())
    assert [admitted for *_, admitted in calls] == [set(), set(), set(), {_key(3)}]
    assert source.removed() == {_key(3)}
    assert target.kvcr.query([_key(i) for i in range(4)]) == [_MISS] * 3 + [_HIT]


# T2 (F1, F4): a key retried under a new id moves only under that id.
def test_retried_key_moves_only_under_its_current_id(pairs, monkeypatch):
    pair = pairs(watermark=0, max_in_flight=1)
    source, target = pair.source, pair.target
    source.store([3])
    core = source.kvcr._core
    remote = _RemoteDramTarget(core, GUARD)
    held = _hold_moves(monkeypatch, source)
    calls = _spy_admissions(core)
    key = _key(3)
    assert _start(core, remote, [key], 6.0) == [key]
    source.now = 7.0  # past the first deadline: the retry is a new batch
    assert _start(core, remote, [key], 13.0) == [key]
    _wait_until(lambda: len(held) == 2)
    old, new = (_move_id(raw) for raw in held)
    assert old != new
    source.agent.state = "DONE"
    target.control.incoming.append(held[0])  # the old id's request, late
    pair.until(lambda: calls and pair.idle())
    assert calls == [(old, {key}, set())]
    assert source.kvcr.query([key]) == [_HIT]
    assert target.kvcr.query([key]) == [_MISS]
    target.control.incoming.append(held[1])
    pair.until(lambda: remote._outcomes and pair.idle())
    assert calls[1:] == [(new, {key}, {key})]
    assert remote.poll() == [(key, True)]
    assert remote.moved_to == {key: (GUARD, 3)}
    assert source.removed() == {key}


# T3 (F1): the record cap applies to finished records, never to live moves.
def test_record_cap_never_drops_a_live_move(pairs):
    pair = pairs(watermark=0, max_records=1, max_in_flight=2)
    source = pair.source
    source.store([1, 2])
    core = source.kvcr._core
    remote = _RemoteDramTarget(core, GUARD)
    recorded, record = [], remote._record

    def spy(key, block_hash):
        recorded.append(key)
        record(key, block_hash)

    remote._record = spy
    keys = [_key(1), _key(2)]
    assert _start(core, remote, keys, 6.0) == keys
    source.agent.state = "DONE"
    pair.until(lambda: len(remote._outcomes) == 2 and pair.idle())
    assert sorted(remote.poll()) == [(key, True) for key in keys]
    # Each dropped source copy got a record; the cap then kept the newest.
    assert sorted(recorded) == keys == sorted(source.removed())
    assert list(remote.moved_to) == recorded[-1:]


# T4 (F2, F4): the record is made whatever control endpoint the Guard advertises.
@pytest.mark.parametrize(
    "advertised", ["tcp://guard-pod:1", None], ids=["alias", "none"]
)
def test_move_records_whatever_the_guard_advertises(pairs, monkeypatch, advertised):
    pair = pairs(watermark=0)
    source, target = pair.source, pair.target
    target.control.endpoint = advertised
    send = source.control.send
    # The network routes the configured GUARD endpoint to the Guard.
    monkeypatch.setattr(
        source.control,
        "send",
        lambda endpoint, raw: send(advertised if endpoint == GUARD else endpoint, raw),
    )
    source.store([3])
    core = source.kvcr._core
    remote = _RemoteDramTarget(core, GUARD)
    key = _key(3)
    assert _start(core, remote, [key], 6.0) == [key]
    source.agent.state = "DONE"
    pair.until(lambda: remote._outcomes and pair.idle())
    assert remote.poll() == [(key, True)]
    assert remote.moved_to == {key: (GUARD, 3)}
    assert source.removed() == {key}
    assert target.kvcr.query([key]) == [_HIT]


# T5 (F1): a key the source pin admitted but prepare left out is released as
# failed, freeing its slot.
def test_admitted_key_left_out_at_prepare_is_released_as_failed(pairs, monkeypatch):
    pair = pairs(watermark=0, max_in_flight=1)
    source = pair.source
    source.store([1, 2])
    core = source.kvcr._core
    remote = _RemoteDramTarget(core, GUARD)
    key = _key(1)
    claim, missed = core._claim_local_dram_sources, []

    def claim_once(op_id, keys, **options):
        if op_id[0] == "source" and key in keys and not missed:
            missed.append(op_id)
            return {}
        return claim(op_id, keys, **options)

    monkeypatch.setattr(core, "_claim_local_dram_sources", claim_once)
    assert _start(core, remote, [key], 6.0) == [key]
    source.agent.state = "DONE"
    pair.until(lambda: missed and pair.idle())
    assert remote._sent[key].started
    assert source.kvcr.query([key]) == [_HIT]
    assert _start(core, remote, [_key(2)], 6.0) == [_key(2)]  # offload resumes
    assert key not in remote._sent
    assert remote.poll() == [(key, False)]


# F2: only the Guard answering not_resident clears the moved-to record.
def test_fetch_failure_clears_the_record_only_when_not_resident():
    worker = _Worker(slots=8, watermark=0)
    core = worker.kvcr._core
    for index in (1, 2, 3):
        core._moved_to[_key(index)] = (GUARD, index)
    core._moved_fetches[7] = (_key(1), _key(2), _key(3))
    core._completion_queue.append(
        (
            7,
            {
                _key(1): _FAILED_RESULT,
                _key(2): _failed_result("remote_failure"),
                _key(3): _failed_result("not_resident"),
            },
        )
    )
    assert [handle for handle, _ in worker.kvcr.poll_completed()] == [7]
    assert list(core._moved_to) == [_key(1), _key(2)]


# T6 (F2, P3b): re-offloading a key the Guard already holds is answered by an
# invalidate that echoes the batch's move_id; it records the key and drops it.
def test_reoffload_of_a_guard_held_key_records_via_the_invalidate(pairs):
    pair = pairs(watermark=0)
    source, target = pair.source, pair.target
    source.store([1])
    core = source.kvcr._core
    remote = _RemoteDramTarget(core, GUARD)
    key = _key(1)
    source.agent.state = "DONE"
    assert _start(core, remote, [key], 6.0) == [key]
    pair.until(lambda: remote._outcomes and pair.idle())
    assert remote.poll() == [(key, True)]
    # Fetch it back as a copy; the Guard keeps its own.
    target.agent.state = "DONE"
    handle = core.fetch([key], source_endpoint=GUARD, source_hashes={key: 1})
    pair.until(lambda: handle in source.results and pair.idle())
    result = source.results.pop(handle)[key]
    assert result.success
    assert source.kvcr.release([result.release_handle]) == [
        (result.release_handle, True)
    ]
    assert source.kvcr.query([key]) == [_HIT]
    assert target.kvcr.query([key]) == [_HIT]
    remote.moved_to.clear()
    writes = _start_writes_for(target, key)
    assert _start(core, remote, [key], 6.0) == [key]
    pair.until(lambda: remote._outcomes and pair.idle())
    assert remote.poll() == [(key, True)]
    assert remote.moved_to == {key: (GUARD, 1)}
    assert source.kvcr.query([key]) == [_MISS]
    # Answered by the invalidate alone, carrying the second batch's id.
    assert _start_writes_for(target, key) == writes
    moves = [
        _move_id(raw)
        for _, raw in source.control.sent
        if _decode_control_message(raw)["type"] == "keys_to_fetch"
    ]
    invalidates = [
        message.get("move_id")
        for _, raw in target.control.sent
        if (message := _decode_control_message(raw))["type"] == "invalidate"
    ]
    assert invalidates == moves[-1:]


def _guard_held_copy(pair):
    """Move key 1 to the Guard, then fetch a copy back: both hold it."""
    source, target = pair.source, pair.target
    source.store([1])
    core = source.kvcr._core
    remote = _RemoteDramTarget(core, GUARD)
    key = _key(1)
    source.agent.state = "DONE"
    assert _start(core, remote, [key], 6.0) == [key]
    pair.until(lambda: remote._outcomes and pair.idle())
    assert remote.poll() == [(key, True)]
    target.agent.state = "DONE"
    handle = core.fetch([key], source_endpoint=GUARD, source_hashes={key: 1})
    pair.until(lambda: handle in source.results and pair.idle())
    result = source.results.pop(handle)[key]
    assert source.kvcr.release([result.release_handle]) == [
        (result.release_handle, True)
    ]
    assert source.kvcr.query([key]) == target.kvcr.query([key]) == [_HIT]
    remote.moved_to.clear()
    return remote


def _spy_main(monkeypatch, worker, kind) -> list:
    """Record each ``kind`` item the worker's owner thread applies."""
    seen, backend = [], worker.kvcr._core._remote_fw_dram
    poll_main = backend.poll_main

    def spy(items):
        poll_main(items)
        seen.extend(item for item in items if isinstance(item, kind))

    monkeypatch.setattr(backend, "poll_main", spy)
    return seen


# P3: an echo-less Guard answering a re-offload from its cache sends an id-less
# invalidate; without router consent the offloading source keeps its copy.
@pytest.mark.parametrize("now", [0.5, 6.5], ids=["live", "abandoned"])
def test_echo_less_cached_hit_invalidate_drops_nothing(pairs, monkeypatch, now):
    pair = pairs(watermark=0)
    source, target = pair.source, pair.target
    remote = _guard_held_copy(pair)
    core, key = source.kvcr._core, _key(1)
    held = _hold_moves(monkeypatch, source)
    seen = _spy_main(monkeypatch, source, _Invalidate)
    assert _start(core, remote, [key], 6.0) == [key]
    _wait_until(lambda: held)
    request = msgspec.msgpack.decode(held[0], type=_KeysToFetch)
    request.move_id = None  # the Guard never sees, so never echoes, an id
    source.now = now
    target.control.incoming.append(msgspec.msgpack.encode(request))
    pair.until(lambda: seen and pair.idle())
    pair.pump()
    assert [item.move_id for item in seen] == [None]
    assert source.kvcr.query([key]) == target.kvcr.query([key]) == [_HIT]
    assert remote.moved_to == {} and remote.poll() == []


# P3: a router kv.move to a destination already holding the key is answered
# by an id-less invalidate; the offloading source drops its copy on consent.
def test_router_move_to_a_holder_drops_on_an_offloading_source(pairs):
    pair = pairs(watermark=0)
    source, target = pair.source, pair.target
    remote = _guard_held_copy(pair)
    key = _key(1)
    writes = _start_writes_for(target, key)
    _router_move(source, target.control.endpoint)
    pair.until(lambda: source.kvcr.query([key]) == [_MISS] and pair.idle())
    assert target.kvcr.query([key]) == [_HIT]
    assert _start_writes_for(target, key) == writes
    assert source.kvcr._core._remote_fw_dram._sources.router_moves == {}
    assert remote.moved_to == {} and remote.poll() == []


# P3: an offloading source still evicts what an evict_on_fetch took.
def test_evict_on_fetch_on_an_offloading_source_evicts(pairs, monkeypatch):
    pair = pairs(watermark=0)
    source, target = pair.source, pair.target
    source.store([1])
    _RemoteDramTarget(source.kvcr._core, GUARD)
    assert source.kvcr._core._remote_fw_dram._sources.admit_move is not None
    seen = _spy_main(monkeypatch, source, _LocalEviction)
    target.kvcr._core._key_adapter = _PrefixAdapter()
    action = _HintAction(
        "evict", "kv.evict_on_fetch", "1.0",
        {"source_control_endpoint": source.control.endpoint, "block_hashes": [1]},
    )  # fmt: skip
    target.kvcr.submit_hint(_HintEnvelope("0.1", "m1", [action]), "req")
    key = _key(1)
    source.agent.state = "DONE"
    handle = target.kvcr.deliver({key: [target.ref()]}, "req")
    pair.until(lambda: handle in target.results and pair.idle())
    assert target.results.pop(handle)[key].success
    pair.until(lambda: source.kvcr.query([key]) == [_MISS] and pair.idle())
    assert [item.keys for item in seen] == [(key,)]


def _consented_wire_invalidates(pair, monkeypatch, count, now):
    """Router kv.move of key 1 at time 0 (consent), then ``count`` id-less
    wire invalidates of it at ``now``. Returns the key tuples the source
    handed to its invalidation handler, one per invalidate."""
    source, key = pair.source, _key(1)
    source.store([1])
    _RemoteDramTarget(source.kvcr._core, GUARD)
    held = _hold_moves(monkeypatch, source)
    _router_move(source, pair.target.control.endpoint)
    _wait_until(lambda: held)
    layout = msgspec.msgpack.decode(held[0], type=_KeysToFetch).groups[0].key_layout
    handler = source.kvcr._core._invalidation_handler
    submit, submitted = handler.submit, []

    def spy(keys, **kwargs):
        submitted.append(tuple(keys))
        return submit(keys, **kwargs)

    monkeypatch.setattr(handler, "submit", spy)
    seen = _spy_main(monkeypatch, source, _Invalidate)
    source.now = now
    for n in range(1, count + 1):
        raw = msgspec.msgpack.encode(_Invalidate(keys=(key,), key_layout=layout))
        source.control.incoming.append(raw)
        pair.until(lambda: len(seen) == n and pair.idle())
    return submitted


# P3: router consent lapses with the operation timeout (consent at 0; now 100
# is far past it): an id-less wire invalidate of the key then drops nothing.
def test_expired_consent_admits_no_id_less_invalidate(pairs, monkeypatch):
    pair = pairs(watermark=0)
    submitted = _consented_wire_invalidates(pair, monkeypatch, 1, 100.0)
    assert submitted == [()]
    assert pair.source.removed() == set()
    assert pair.source.kvcr.query([_key(1)]) == [_HIT]


# P3: consent is single-use (popped on admit): the first id-less invalidate
# inside the window drops the key, an identical replay of it drops nothing.
def test_consumed_consent_admits_no_replayed_invalidate(pairs, monkeypatch):
    pair = pairs(watermark=0)
    submitted = _consented_wire_invalidates(pair, monkeypatch, 2, 0.5)
    assert submitted == [(_key(1),), ()]


# F2: an invalidate settles only keys of the batch whose id it echoes.
def test_invalidate_settles_only_its_own_batch():
    worker = _Worker(slots=8, watermark=0)
    core, target = _locked_target(worker, [1, 2])
    _start(core, target, [_key(1)], 6.0)
    move_id = target._sent[_key(1)].move_id
    with core._state_lock:
        assert target._invalidated(move_id + 1, (_key(1), _key(2))) == ()
        assert target.moved_to == {}
        assert target._invalidated(move_id, (_key(1), _key(2))) == (_key(1),)
    assert target.moved_to == {_key(1): (GUARD, 1)}
    assert target.poll() == [(_key(1), True)]
    assert not target._sent


# F3: the moved-to record is capped, oldest first.
def test_moved_to_cap_evicts_the_oldest():
    worker = _Worker(slots=8, watermark=0, max_records=2)
    core, target = _locked_target(worker, [1, 2, 3])
    for index in (1, 2, 3):
        target._record(_key(index), index)
    assert list(target.moved_to) == [_key(2), _key(3)]
    target._record(_key(2), 2)  # a refreshed key is the newest
    target._record(_key(1), 1)
    assert list(target.moved_to) == [_key(2), _key(1)]


# F4: a move of the same key under another id, or none, is not ours.
def test_move_of_the_same_key_under_another_id_is_not_ours():
    worker = _Worker(slots=8, watermark=0)
    core, target = _locked_target(worker, [1])
    _start(core, target, [_key(1)], 6.0)
    move_id = target._sent[_key(1)].move_id
    target._move_finished((_key(1),), (), None)  # a router's kv.move
    target._move_finished((_key(1),), (), move_id + 1)
    assert target.moved_to == {} and target.poll() == []
    target._move_finished((_key(1),), (), move_id)
    assert target.moved_to == {_key(1): (GUARD, 1)}
    assert target.poll() == [(_key(1), True)]


# A hinted op (named source) ignores the moved-to record and leaves it be.
def test_hinted_op_with_a_moved_key_ignores_the_record(pairs):
    pair = _moved_pair(pairs)
    source = pair.source
    core = source.kvcr._core
    pair.target.agent.state = "DONE"
    handle = core.fetch(
        [_key(1), _key(9)],
        source_endpoint=GUARD,
        source_hashes={_key(1): 1, _key(9): 9},
    )
    assert handle not in core._moved_fetches
    pair.until(lambda: handle in source.results and pair.idle())
    assert core._moved_to[_key(1)] == (GUARD, 1)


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
    pair.until(lambda: handle in source.results)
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
