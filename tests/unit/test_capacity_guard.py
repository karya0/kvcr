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
from kvcr.service.guard import _FirstWriterGate
from kvcr.service.residency import GuardResidency, _publish_residency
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


def _key(native_hash, group=0):
    encoded = native_hash.to_bytes(8, "big")
    return BlockKey(encoded + encoded + group.to_bytes(4, "big"))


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


def _configure_guard(pair, *, vllm_group_count=1):
    pair.target.control.close = lambda: None
    target = pair.target.kvcr._core
    residency = target._guard_residency = GuardResidency(
        pair.target.kvcr.peer_incarnation,
        compatibility_digest=_DIGEST,
        vllm_group_count=vllm_group_count,
    )
    gate = _FirstWriterGate(pair.target.control, residency)
    gate._initialized = True
    gate.pool_layouts = _LAYOUT
    target._remote_fw_dram._control = target.framework_control = gate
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
    "restart,digest,reason",
    [
        (False, _DIGEST, None),
        (True, _DIGEST, None),
        (False, None, Reason.LAYOUT_MISMATCH),
        (False, "other", Reason.LAYOUT_MISMATCH),
    ],
)
def test_guard_publishes_and_serves_confirmed_bytes(
    monkeypatch, restart, digest, reason
):
    pair = _Pair()
    worker, guard = pair.source, pair.target
    _producer(worker, _key(1), _key(2))
    residency = _configure_guard(pair)
    reports = _record_hint_results(monkeypatch, guard.kvcr)
    _copy(pair, reports, 1, 2, 999)
    _invalidate(guard, 2)
    snapshot = residency.snapshot(guard.control.endpoint)
    assert snapshot.complete_native_ids == (1,)

    _invalidate(worker, 1)
    assert worker.kvcr.query((_key(1),)) == [_MISS]
    remote = worker.kvcr._core._remote_fw_dram
    remote._options = msgspec.structs.replace(
        remote._options, compatibility_digest=digest
    )
    endpoint = guard.control.endpoint
    quotes = []
    if restart:
        remote._dangling_ops.sources[endpoint] = snapshot.guard_incarnation
        guard_peer = guard.kvcr._core._remote_fw_dram._dangling_ops
        send = remote._send_control

        def record_quote(progress, endpoint, message):
            if isinstance(message, _StartWrite):
                if not quotes:
                    guard_peer.incarnation = "replacement"
                quotes.append(message.source_incarnation)
            return send(progress, endpoint, message)

        monkeypatch.setattr(remote, "_send_control", record_quote)
    worker.kvcr.submit_hint(_router_hint(endpoint, (1,)), "read")
    guard.agent.state = "DONE"
    op = worker.kvcr.deliver({_key(1): [worker.ref(1)]}, request_id="read")
    pair.until(lambda: op in worker.results)
    result = worker.results[op][_key(1)]
    assert result.success == (reason is None)
    if reason is None:
        assert worker.primary.raw[16:] == b"a" * 16
        if restart:
            assert quotes == [snapshot.guard_incarnation, "replacement"]
    else:
        assert result.reason == reason and not guard.agent.xfers


@pytest.mark.parametrize(
    "digest,layout,success",
    [
        (None, _LAYOUT, False),
        ("other", _LAYOUT, False),
        (_DIGEST, [("other", 16)], False),
        (_DIGEST, _LAYOUT, True),
    ],
)
def test_configured_pull_checks_ordinary_worker_at_hint_endpoint(
    digest, layout, success
):
    pair = _Pair()
    consumer, replacement = pair.source, pair.target
    key = _key(1)
    _producer(consumer)
    _producer(replacement, key)
    core = replacement.kvcr._core
    remote = core._remote_fw_dram
    remote._options = msgspec.structs.replace(
        remote._options, compatibility_digest=digest
    )
    core.pool_layouts = layout
    prior_writes = len(replacement.agent.xfers)

    consumer.kvcr.submit_hint(_router_hint(replacement.control.endpoint, (1,)), "read")
    op = consumer.kvcr.deliver({key: [consumer.ref(1)]}, request_id="read")
    pair.until(lambda: op in consumer.results)
    result = consumer.results[op][key]
    assert result.success == success
    if success:
        assert consumer.primary.raw[16:] == b"a" * 16
    else:
        assert result.reason == Reason.LAYOUT_MISMATCH
        assert len(replacement.agent.xfers) == prior_writes


def test_gate_checks_sender_digest_and_layout_on_every_offer():
    channel = FakeBytesControl("tcp://guard:1", answers=False)
    residency = GuardResidency("guard", compatibility_digest=_DIGEST)
    gate = _FirstWriterGate(channel, residency)
    invalid = [
        _offer(None),
        _offer(endpoint=None),
        _offer(digest=None),
        _offer(digest="other"),
    ]
    metadata = msgspec.msgpack.encode(_TargetMetadata())
    wrong_layout = _offer(layouts=[("", 8)])
    channel.incoming.extend([metadata, *invalid, wrong_layout])
    assert not gate.take_first_writer(lambda layouts: layouts == _LAYOUT)
    channel.incoming.append(_offer())
    assert gate.take_first_writer(lambda _: True)
    replacement = _offer("i2")
    channel.incoming.extend([*invalid, wrong_layout, replacement, metadata])
    assert [message for message, _ in gate.recv()] == [_offer(), replacement, metadata]


def test_guard_confirms_ids_from_multiple_compatible_writers(monkeypatch):
    pair = _Pair()
    first, second = pair.source, _Peer("second")
    _producer(first, _key(1))
    _producer(second, _key(1), _key(2))
    residency = _configure_guard(pair)
    reports = _record_hint_results(monkeypatch, pair.target.kvcr)
    _copy(pair, reports, 1)

    pair.source = second
    pair.offsets[0] = [0, 0]
    pair.delivered.clear()
    _copy(pair, reports, 1, 2)
    snapshot = residency.snapshot(pair.target.control.endpoint)
    assert snapshot.complete_native_ids == (1, 2)


def test_ambiguous_native_hash_withdraws_the_published_copy(monkeypatch):
    pair = _Pair()
    worker = pair.source
    _producer(worker, _key(1))
    residency = _configure_guard(pair)
    reports = _record_hint_results(monkeypatch, pair.target.kvcr)
    _copy(pair, reports, 1)
    assert residency.snapshot(pair.target.control.endpoint).complete_native_ids == (1,)
    _invalidate(worker, 1)
    _producer(worker, _key(1, group=1))
    _copy(pair, reports, 1)
    assert pair.target.kvcr.query((_key(1), _key(1, group=1))) == [_HIT, _HIT]
    assert not residency.snapshot(pair.target.control.endpoint).complete_native_ids


def test_source_restart_between_offer_and_pull_never_publishes(monkeypatch):
    pair = _Pair()
    worker = pair.source
    _producer(worker, _key(1))
    residency = _configure_guard(pair)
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
    assert not residency.snapshot(pair.target.control.endpoint).complete_native_ids


def test_local_hit_before_settlement_cannot_claim_fill_provenance():
    pair = _Pair()
    guard = pair.target
    _producer(guard, _key(1), _key(2))
    residency = _configure_guard(pair)
    core = guard.kvcr._core
    pending = _PendingHint(
        HintResult("copy", "kv.prefetch", HintStatus.ACCEPTED, failures={}),
        2,
        None,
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
    )
    handler._complete(_HintFetch(local_hit, {1: _key(1)}), {_key(1): ok})
    assert not residency.snapshot(pair.target.control.endpoint).complete_native_ids
    _invalidate(guard, 1)
    handler._complete(_HintFetch(pending, {2: _key(2)}), {_key(2): ok})
    snapshot = residency.snapshot(pair.target.control.endpoint)
    assert snapshot.complete_native_ids == (2,)


def test_copy_feed_cap_counts_only_live_entries(monkeypatch):
    monkeypatch.setattr(residency_module, "_MAX_HASHES", 2)
    residency = GuardResidency(
        "guard", compatibility_digest=_DIGEST, vllm_group_count=1
    )
    residency.confirm(((1, _key(1)), (2, _key(2))))
    residency.remove((_key(2),))
    residency.confirm(((2, _key(2)),))
    assert residency.snapshot("guard").complete_native_ids == (1, 2)
    residency.confirm(((3, _key(3)),))
    assert set(residency._hash_by_key) == {_key(2), _key(3)}
    assert residency.snapshot("guard").complete_native_ids == (2, 3)


def test_snapshot_publisher_resumes_after_transient_write_failure(
    monkeypatch, tmp_path
):
    residency = GuardResidency("guard", compatibility_digest=_DIGEST)
    write = residency_module._write_residency_snapshot
    recovered = Event()
    writes = 0

    def flaky_write(snapshot, path):
        nonlocal writes
        writes += 1
        if writes == 2:
            raise OSError("transient write failure")
        write(snapshot, path)
        if writes > 2:
            recovered.set()

    monkeypatch.setattr(residency_module, "_write_residency_snapshot", flaky_write)
    path = tmp_path / "cut.json"
    with _publish_residency(residency, path, guard_endpoint="guard"):
        assert recovered.wait(5)


def test_copy_feed_publishes_only_complete_confirmed_ids(monkeypatch, tmp_path):
    pair = _Pair()
    worker, guard = pair.source, pair.target
    native_id = 10944118617442981928  # An unsigned native ID from the r24 capture.
    # The test adapter encodes the first eight bytes, unlike vLLM, so repeat
    # the ID there to drive the real hint path while preserving the vLLM suffix.
    native_bytes = native_id.to_bytes(8, "big")
    key = BlockKey(native_bytes + bytes(16) + native_bytes + bytes(4))
    _producer(worker, key)
    residency = _configure_guard(pair)
    reports = _record_hint_results(monkeypatch, guard.kvcr)
    _copy(pair, reports, native_id)

    path = tmp_path / "feed.json"
    endpoint = guard.control.endpoint
    with _publish_residency(residency, path, guard_endpoint=endpoint):
        cut = json.loads(path.read_bytes())
    assert cut == {
        "guard_endpoint": endpoint,
        "guard_incarnation": guard.kvcr.peer_incarnation,
        "complete_native_ids": [native_id],
    }

    _invalidate(guard, native_id)
    assert not residency.snapshot(endpoint).complete_native_ids
    _copy(pair, reports, native_id)
    assert residency.snapshot(endpoint).complete_native_ids == (native_id,)
    residency.close()
    with pytest.raises(RuntimeError, match="closed"):
        residency.snapshot(endpoint)


@pytest.mark.parametrize(
    "group_count, group, native_id", [(None, 0, 1), (2, 0, 1), (1, 1, 1), (1, 0, 2)]
)
def test_copy_feed_withholds_unverified_or_partial_copy(group_count, group, native_id):
    pair = _Pair()
    residency = _configure_guard(pair, vllm_group_count=group_count)
    key = BlockKey((1).to_bytes(8, "big") + group.to_bytes(4, "big"))
    residency.confirm(((native_id, key),))
    assert not residency.snapshot(pair.target.control.endpoint).complete_native_ids
