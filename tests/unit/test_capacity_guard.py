# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""A capacity-only Guard: no claimant, layout pinned by the first writer."""

import ctypes
import os
import select
import socket
from contextlib import closing, contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest
import zmq
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    _record_hint_results,
    _recovered_record,
    _router_hint,
    _use_nixl_agent,
    _wait_until,
    free_port,
    listening_socket,
)
from test_guard import _TEST_DIGEST, _TEST_SPEC, _fake_attachment, _guard
from test_hints_fetch import _envelope, _independent
from test_kvcr_remote_target import _CopyingWriteAgent, _Pair, _Peer, _set_digest

from kvcr.backends.remote_ops import _FetchGroup, _KeysToFetch, _TargetMetadata
from kvcr.runtime.control_channels import KVCRServiceError, ZmqPeerControlChannel
from kvcr.service import guard as guard_module
from kvcr.service import residency as residency_module
from kvcr.service.residency import _ResidencyFeed
from kvcr.service.server import _KVCRService
from kvcr.types import BlockKey, CacheTier, QueryStatus

_LAYOUT = [("", 16)]


def _key(block_hash, group=0, prefix=b""):
    """A block key as vLLM builds it; its hash is the last eight bytes of a digest."""
    return BlockKey(prefix + block_hash.to_bytes(8, "big") + group.to_bytes(4, "big"))


_KEY, _KEY_2, _LATER_KEY = _key(1), _key(2), _key(3)
_HIT, _MISS = (QueryStatus.HIT, CacheTier.LOCAL_G2), (QueryStatus.MISS, None)


def _offer(layouts=_LAYOUT, digest=_TEST_DIGEST, endpoint="tcp://worker:1"):
    size = layouts[0][1] if layouts else 16
    return msgspec.msgpack.encode(
        _KeysToFetch(
            action_id="copy",
            message_id="m1",
            move=False,
            groups=(_FetchGroup((_KEY,), (1,), ("",), (size,)),),
            sender_control_endpoint=endpoint,
            sender_incarnation="worker-process",
            pool_layouts=layouts,
            compatibility_digest=digest,
        )
    )


class _GuardPeer:
    """The Guard in a `_Pair`, with each poll standing in for its actor thread."""

    def __init__(self, **kwargs):
        self.agent = _CopyingWriteAgent(metadata=b"guard")
        self.control = FakeBytesControl("tcp://guard:1", answers=False)
        self.control.close = lambda: None
        self.results = {}
        self.kvcr = self
        self.memory = ctypes.create_string_buffer(_TEST_SPEC.mapping_bytes)
        self.guard = _guard(capacity_control=self.control, **kwargs)
        self.guard._recovery.attachment = _fake_attachment()
        self.guard._recovery.attachment.address = ctypes.addressof(self.memory)

    def poll_completed(self):
        with _use_nixl_agent(self.agent):
            self.guard._poll()
        assert self.guard._failure is None
        return ()


@pytest.fixture
def holding():
    """A Guard whose two slots hold copied blocks 1 and 2, a reader, and its feed."""
    feed = _ResidencyFeed("127.0.0.1", free_port())
    feed.bind()
    pair = _Pair()
    guard = pair.target = _GuardPeer(residency_feed=feed)
    writer, reader = pair.source, _Peer("reader")
    for peer in (writer, reader):
        _set_digest(peer, _TEST_DIGEST)
    writer.deposit(_KEY)
    writer.deposit(_KEY_2, 1)
    writer.agent.state = guard.agent.state = "DONE"
    with closing(guard.guard):
        writer.kvcr.submit_hint(
            _envelope(_independent("copy", "tcp://guard:1", [1, 2], "kv.prefetch"))
        )

        def full():
            core = guard.guard._core
            return guard.guard._serving and core.query((_KEY, _KEY_2)) == [_HIT, _HIT]

        pair.until(full)
        pair.source = reader
        pair.offsets[0] = [0, 0]
        pair.delivered.clear()  # The reader counts its transfers from 1 again.
        yield pair, feed


def _read(reader):
    reader.kvcr.submit_hint(_router_hint("tcp://guard:1", (1,)), "read")
    return reader.kvcr.deliver({_KEY: [reader.ref(1)]}, request_id="read")


def _remove(guard, block_hash=1):
    """Drop a block, which the Guard must stop offering at once."""
    core = guard.guard._core
    core.submit_hint(_router_hint(None, (block_hash,), action_type="kv.invalidate"))
    assert core.query((_key(block_hash),)) == [_MISS]


def test_capacity_guard_pulls_an_offered_block_and_serves_it(holding):
    pair, feed = holding
    reader, guard = pair.source, pair.target
    assert feed._ids == {1, 2}

    handle = _read(reader)
    pair.until(lambda: handle in reader.results)
    assert reader.results[handle][_KEY].success
    assert reader.primary.raw[16:] == b"a" * 16

    _remove(guard)
    pair.until(lambda: feed._ids == {2})


def test_feed_lists_an_invalidated_block_until_the_guard_drops_it(holding, monkeypatch):
    monkeypatch.setattr(residency_module, "_SIGN_OF_LIFE_SECONDS", 0.01)
    pair, feed = holding
    reader, guard = pair.source, pair.target
    port = int(feed._bind_endpoint.rpartition(":")[2])
    guard.agent.state = "PROC"  # The pull holds the block until its write is done.
    writes = len(guard.agent.xfers)
    _read(reader)
    pair.until(lambda: len(guard.agent.xfers) > writes)

    with _subscriber(port) as router:
        _remove(guard)
        ids = _follow(router, guard.poll_completed)
        # As a move that failed does.
        guard.guard._core._invalidation_handler.reopen((_KEY,))
        with _subscriber(port) as later:
            assert _follow(later, guard.poll_completed) == {1, 2}
        ids = _follow(router, guard.poll_completed, ids)
        assert ids == {1, 2}

        _remove(guard)
        ids = _follow(router, guard.poll_completed, ids)
        assert ids == {1, 2}
        guard.agent.state = "DONE"
        pair.until(lambda: feed._ids == {2})
        assert _follow(router, guard.poll_completed, ids) == {2}


def test_guard_finishes_a_pull_of_a_block_invalidated_meanwhile(holding):
    pair, _ = holding
    reader, guard = pair.source, pair.target
    guard.agent.state = "PROC"  # The pull holds the block until its write is done.
    writes = len(guard.agent.xfers)
    handle = _read(reader)
    pair.until(lambda: len(guard.agent.xfers) > writes)

    _remove(guard)
    pair.pump()
    assert _KEY in guard.guard._core._block_record_map

    guard.agent.state = "DONE"
    pair.until(lambda: handle in reader.results)
    assert reader.results[handle][_KEY].success
    assert reader.primary.raw[16:] == b"a" * 16
    pair.until(lambda: _KEY not in guard.guard._core._block_record_map)


@pytest.mark.parametrize("digest", [None, "other"])
def test_serving_guard_refuses_a_pull_with_another_digest(holding, digest):
    pair, _ = holding
    reader, guard = pair.source, pair.target
    _set_digest(reader, digest)
    writes, before = len(guard.agent.xfers), reader.primary.raw

    handle = _read(reader)
    pair.until(lambda: handle in reader.results)
    assert reader.results[handle][_KEY].reason == "layout_mismatch"
    assert len(guard.agent.xfers) == writes
    assert reader.primary.raw == before


@pytest.mark.parametrize("digest", [None, "other"])
def test_prefetch_refused_by_a_full_guard_evicts_no_block(holding, digest, monkeypatch):
    """A pull would evict a block to make room before the worker refuses it."""
    pair, _ = holding
    reader, guard = pair.source, pair.target
    core = guard.guard._core
    assert not any(core._local_dram._pools._free_slots.values())
    worker = pair.source = _Peer("worker")
    _set_digest(worker, digest)
    worker.deposit(_LATER_KEY)
    reports = _record_hint_results(monkeypatch, guard.guard)
    offer = _independent("later", "tcp://guard:1", [3], "kv.prefetch")
    worker.kvcr.submit_hint(_envelope(offer))

    pair.until(lambda: reports)
    assert core.query((_KEY, _KEY_2, _LATER_KEY)) == [_HIT, _HIT, _MISS]
    assert [report.reason for report in reports] == ["layout_mismatch"]
    assert worker.control.endpoint not in [to for to, _ in guard.control.sent]

    # The reader gets both blocks from the Guard, each into the other's place.
    pair.source, pair.offsets[0] = reader, [0, 0]
    reader.kvcr.submit_hint(_router_hint("tcp://guard:1", (1, 2)), "read")
    refs = {_KEY: [reader.ref(1)], _KEY_2: [reader.ref(0)]}
    handle = reader.kvcr.deliver(refs, request_id="read")
    pair.until(lambda: handle in reader.results)
    assert all(reader.results[handle][key].success for key in refs)
    assert reader.primary.raw == b"b" * 16 + b"a" * 16


def test_guard_sees_that_two_cache_groups_share_an_id(holding):
    pair, feed = holding
    reader, core = pair.source, pair.target.guard._core
    _remove(pair.target, 2)  # Room for the other group's block, so none is evicted.
    pair.until(lambda: feed._ids == {1})
    reader.deposit(_key(1, group=1))
    reader.agent.state = "DONE"
    offer = _independent("group", "tcp://guard:1", [1], "kv.prefetch")
    reader.kvcr.submit_hint(_envelope(offer))
    both = {_KEY, _key(1, group=1)}
    pair.until(lambda: core._block_hash_map[1] == both)
    assert feed._ids == {1}

    # The Guard is full, so the next block takes the place of one of the two.
    reader.deposit(_LATER_KEY)
    reader.agent.state = "DONE"
    offer = _independent("later", "tcp://guard:1", [3], "kv.prefetch")
    reader.kvcr.submit_hint(_envelope(offer))
    pair.until(lambda: 3 in feed._ids)
    assert core._block_hash_map[1] in both
    assert feed._ids == {1, 3}

    _remove(pair.target)
    pair.until(lambda: feed._ids == {3})


def test_feed_reads_a_bounded_number_of_subscriptions_per_call():
    events = [b"\x01"] * (residency_module._MAX_EVENTS_PER_CALL + 1)
    sent = []

    def recv(flags):
        if not events:
            raise zmq.Again
        return events.pop()

    def send(message, flags):
        sent.append(msgspec.msgpack.decode(message))

    feed = _ResidencyFeed("127.0.0.1", 1)  # Not bound.
    feed._socket = SimpleNamespace(recv=recv, send=send)
    feed._endpoint, feed._incarnation = "tcp://guard:1", "0" * 32

    def lists():
        return sum("complete_native_ids" in message for message in sent)

    feed.publish()
    assert len(events) == 1 and lists() == 1
    feed.publish()
    assert not events and lists() == 2
    feed.publish()
    assert lists() == 2


def test_first_acceptable_offer_pins_the_layout(monkeypatch):
    core = Mock()
    monkeypatch.setattr(guard_module, "_KVCRCore", Mock(return_value=core))
    peer = _GuardPeer()
    guard = peer.guard
    with pytest.raises(KVCRServiceError, match="capacity-only"):
        guard.claim(Mock(), Mock(), ("127.0.0.1", 1))

    peer.control.incoming.extend(
        [
            b"junk",
            msgspec.msgpack.encode(_TargetMetadata()),
            _offer(digest=None),
            _offer(digest="other"),
            _offer(layouts=None),
            _offer(layouts=[("", 64)]),  # Larger than the pool.
            _offer(layouts=[("a", 16), ("b", 16)]),  # More pools than the Guard has.
        ]
    )
    peer.poll_completed()
    assert guard._configured is None and not guard._serving
    guard_module._KVCRCore.assert_not_called()

    # Once the layout is pinned, the core checks each offer instead.
    later = _offer(layouts=[("", 8)], digest="other")
    peer.control.incoming.extend([_offer(), later])
    peer.poll_completed()
    config, _, backends = guard_module._KVCRCore.call_args.args
    assert config.pool_layouts == _LAYOUT
    assert backends.remote_fw_dram.compatibility_digest == _TEST_DIGEST
    core.start.assert_called_once_with()
    assert guard._serving
    received = core._independent_hint_handler.receive.call_args_list
    assert [call.args[0].pool_layouts for call in received] == [_LAYOUT, [("", 8)]]


def _service(directory, control_port, feed_port):
    page_size = os.sysconf("SC_PAGE_SIZE")
    return _KVCRService(
        directory / "service.sock",
        directory,
        guard_count=1,
        pool_sizes_bytes=(page_size,),
        compatibility_digest=_TEST_DIGEST,
        journal_bytes=2 * page_size,
        capacity_control=ZmqPeerControlChannel("127.0.0.1", control_port, "127.0.0.1"),
        residency_feed=_ResidencyFeed("127.0.0.1", feed_port),
    )


@contextmanager
def _subscriber(port):
    with closing(zmq.Context.instance().socket(zmq.SUB)) as lists:
        lists.linger = 0
        lists.rcvhwm = 1
        lists.rcvtimeo = 5000
        lists.subscribe(b"")
        lists.connect(f"tcp://127.0.0.1:{port}")
        yield lists


def _receive(lists):
    [frame] = lists.recv_multipart()
    return msgspec.msgpack.decode(frame)


def _follow(lists, publish, ids=frozenset()):
    """Return the IDs a router holds once it has read what is sent to it."""
    _wait_until(lambda: publish() or lists.poll(1), timeout=5)
    while lists.poll(100):
        message = _receive(lists)
        ids = set(message.get("complete_native_ids", ids))
        ids |= set(message.get("added_native_ids", ()))
        ids -= set(message.get("removed_native_ids", ()))
    return ids


def _changes(added=(), removed=()):
    return {"added_native_ids": [*added], "removed_native_ids": [*removed]}


def _port_is_free(port):  # ZMQ releases it shortly after the close.
    try:
        socket.create_server(("127.0.0.1", port)).close()
    except OSError:
        return False
    return True


def test_service_hands_the_guard_channel_to_its_core(tmp_path):
    """The Guard reads the first offer and its core then uses the same socket."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    guard_port, feed_port, worker_port = free_port(), free_port(), free_port()
    worker_endpoint = f"tcp://127.0.0.1:{worker_port}"
    context = zmq.Context.instance()
    with (
        _use_nixl_agent(FakeNixlAgent()),
        closing(context.socket(zmq.PULL)) as replies,
        closing(context.socket(zmq.PUSH)) as offers,
        closing(_service(tmp_path, guard_port, feed_port)) as service,
        _subscriber(feed_port) as lists,
    ):
        offers.linger = replies.linger = 0
        replies.setsockopt(zmq.RCVTIMEO, 5000)
        replies.bind(worker_endpoint)
        offers.connect(f"tcp://127.0.0.1:{guard_port}")
        offers.send(_offer(layouts=[("", page_size)], endpoint=worker_endpoint))

        request = msgspec.msgpack.decode(replies.recv())
        assert request["type"] == "target_metadata"
        assert request["sender_control_endpoint"] == f"tcp://127.0.0.1:{guard_port}"
        assert request["compatibility_digest"] == _TEST_DIGEST
        assert request["pool_layouts"] == [["", page_size]]

        core = service._registry._guards[0]._core
        received = Mock(wraps=core._independent_hint_handler.receive)
        core._independent_hint_handler.receive = received
        offers.send(_offer(layouts=[("", page_size)], endpoint=worker_endpoint))
        _wait_until(lambda: received.called, timeout=5)
        assert _receive(lists) == {
            "guard_endpoint": request["sender_control_endpoint"],
            "guard_incarnation": request["sender_incarnation"],
            "complete_native_ids": [],
        }


def test_restarted_guard_publishes_a_new_incarnation_on_the_same_port(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(residency_module, "_SIGN_OF_LIFE_SECONDS", 0.01)
    control_port, feed_port = free_port(), free_port()
    offer = {
        "layouts": [("", os.sysconf("SC_PAGE_SIZE"))],
        "endpoint": f"tcp://127.0.0.1:{free_port()}",
    }
    incarnations = set()
    for _ in range(2):
        context = zmq.Context()
        monkeypatch.setattr(zmq.Context, "instance", lambda context=context: context)
        with (
            _use_nixl_agent(FakeNixlAgent()),
            closing(_service(tmp_path, control_port, feed_port)),
            _subscriber(feed_port) as lists,
            closing(context.socket(zmq.PUSH)) as offers,
        ):
            offers.linger = 0
            offers.connect(f"tcp://127.0.0.1:{control_port}")
            offers.send(_offer(**offer, digest="other"))
            for _ in range(20):  # Others come and go while the Guard is silent.
                with _subscriber(feed_port) as other:
                    assert not other.poll(10)
            assert not lists.poll(0)  # Silent until the Guard accepts an offer.
            offers.send(_offer(**offer))
            first, second = _receive(lists), _receive(lists)
            assert first.pop("complete_native_ids") == []  # It asked before the offer.
            assert second == first | _changes()  # A sign of life.
            incarnations.add(first["guard_incarnation"])
        context.term()  # Returns once every socket has released its port.
    assert len(incarnations) == 2


def test_guard_handles_subscriber_connections_before_the_first_offer():
    port = free_port()
    feed = _ResidencyFeed("127.0.0.1", port)
    feed.bind()
    guard = _GuardPeer(residency_feed=feed)
    with closing(guard.guard):
        # Readable while the socket has a command that no call has handled.
        fd = feed._socket.getsockopt(zmq.FD)

        def waiting():
            return bool(select.select([fd], [], [], 0)[0])

        def handled():
            guard.poll_completed()
            return not waiting()

        with _subscriber(port) as lists:
            _wait_until(waiting, timeout=5)
            _wait_until(handled, timeout=5)
            assert not lists.poll(100)
        _wait_until(waiting, timeout=5)  # It left.
        _wait_until(handled, timeout=5)
        assert not guard.guard._serving


def test_a_core_that_will_not_stop_does_not_keep_the_feed_port(tmp_path):
    port = free_port()
    feed = _ResidencyFeed("127.0.0.1", port)
    feed.bind()
    guard = _guard(capacity_control=Mock(), residency_feed=feed)
    guard._recovery.attachment = attachment = _fake_attachment()
    guard._core = core = Mock()
    core.close.side_effect = RuntimeError("still moving")
    core.is_quiescent.return_value = False

    with pytest.raises(RuntimeError, match="still moving"):
        guard.close()

    attachment.close.assert_not_called()  # The pool stays mapped.
    _wait_until(lambda: _port_is_free(port), timeout=5)
    with closing(_service(tmp_path, free_port(), port)):
        pass
    core.is_quiescent.return_value = True
    guard.close()
    attachment.close.assert_called_once()


def test_service_does_not_start_if_the_control_port_is_taken(tmp_path):
    port = free_port()
    with listening_socket(port), pytest.raises(OSError, match="in use"):
        _service(tmp_path, port, free_port())
    assert not list(tmp_path.iterdir())


def test_service_does_not_start_if_the_feed_port_is_taken(tmp_path):
    port = free_port()
    with (
        socket.create_server(("127.0.0.1", port)),
        pytest.raises(zmq.ZMQError, match=f"in use.*{port}"),
    ):
        _service(tmp_path, free_port(), port)
    assert not list(tmp_path.iterdir())


def _attach(feed):
    core = Mock(_block_hash_map={})
    core._remote_fw_dram._dangling_ops.incarnation = "guard-process"
    feed.attach(core, "tcp://guard:1")
    return core._block_hash_map


def _feed(port=0):
    feed = _ResidencyFeed("127.0.0.1", port)
    return feed, _attach(feed)


def _record(block_hash):
    record = _recovered_record(g2=[("", 0)])
    record.block_hash = block_hash
    return record


def test_feed_lists_a_block_only_while_its_hash_resolves_to_it():
    feed, index = _feed()
    key, record = _key(1), _record(1)
    feed._observe(key, record)  # A cache hit records the hash before the index does.
    assert not feed._ids
    index[1] = key
    record.local_dram.pending_labels = {""}
    feed._observe(key, record)
    assert not feed._ids
    record.local_dram.pending_labels = set()
    feed._observe(key, record)
    assert feed._ids == {1}
    record.local_dram = None
    feed._observe(key, record)  # A removal is reported before the index drops it.
    assert index[1] == key and not feed._ids


def _store(feed, index, *block_hashes):
    for block_hash in block_hashes:
        index[block_hash] = _key(block_hash)
        feed._observe(_key(block_hash), _record(block_hash))


def _drop(feed, block_hash, group=0):
    record = _record(block_hash)
    record.local_dram = None
    feed._observe(_key(block_hash, group), record)


def _published(feed):
    """The IDs in each message that one poll sends."""
    feed._socket = Mock()
    feed._socket.recv.side_effect = zmq.Again
    feed.publish()
    sent = [msgspec.msgpack.decode(c.args[0]) for c in feed._socket.send.mock_calls]
    return [{k: sorted(v) for k, v in m.items() if "native" in k} for m in sent]


def test_feed_sends_changes_at_once_and_a_sign_of_life_every_second(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(
        residency_module, "time", SimpleNamespace(monotonic=lambda: clock.now)
    )
    feed, index = _feed()
    _store(feed, index, 1, 2)
    assert _published(feed) == [_changes(added=[1, 2]), _changes()]
    _drop(feed, 1)
    _drop(feed, 2)
    _store(feed, index, 2, 3)
    assert _published(feed) == [_changes(added=[3], removed=[1])]
    assert _published(feed) == []

    signs = []
    for step in range(1, 26):  # Changes in every poll do not hold it back.
        clock.now = step / 10
        _store(feed, index, 100 + step)
        change, *sign = _published(feed)
        assert change == _changes(added=[100 + step])
        if sign:
            assert sign == [_changes()]
            signs.append(clock.now)
    assert signs == [1.0, 2.0]

    clock.now = 3.0
    feed._socket.send.side_effect = zmq.ZMQError
    feed.publish()  # A failed send does not stop the Guard.


@pytest.mark.parametrize("first,last", [(0, 1), (1, 0)])
def test_feed_lists_a_shared_id_until_its_last_block_is_gone(monkeypatch, first, last):
    monkeypatch.setattr(residency_module, "_SIGN_OF_LIFE_SECONDS", 3600)
    feed, index = _feed()

    def full_list():
        feed._list_due = True  # As a new subscription does.
        return _published(feed)

    _store(feed, index, 1)
    assert _published(feed) == [_changes(added=[1]), _changes()]
    index[1] = {_key(1), _key(1, group=1)}
    feed._observe(_key(1, group=1), _record(1))
    assert _published(feed) == []
    assert full_list() == [{"complete_native_ids": [1]}]

    _drop(feed, 1, first)
    index[1] = _key(1, last)
    assert _published(feed) == []
    assert full_list() == [{"complete_native_ids": [1]}]

    _drop(feed, 1, last)
    del index[1]
    assert _published(feed) == [_changes(removed=[1])]
    assert full_list() == [{"complete_native_ids": []}]


def test_every_subscription_brings_all_routers_the_list(monkeypatch):
    monkeypatch.setattr(residency_module, "_SIGN_OF_LIFE_SECONDS", 3600)
    port, native_id = free_port(), (1 << 64) - 1
    feed, index = _feed(port)
    feed.bind()

    def assert_list(*routers):
        for lists in routers:
            _wait_until(lambda lists=lists: feed.publish() or lists.poll(1), timeout=5)
            assert _receive(lists) == {
                "guard_endpoint": "tcp://guard:1",
                "guard_incarnation": "guard-process",
                "complete_native_ids": [native_id],
            }

    def assert_silence(lists):
        for _ in range(20):
            feed.publish()
            assert not lists.poll(10)

    with closing(feed):
        _store(feed, index, native_id)
        feed.publish()  # Nobody gets this change, nor the only sign of life.
        with _subscriber(port) as first:
            assert_list(first)
            with _subscriber(port) as second:  # An equal subscription.
                assert_list(first, second)
                second.disconnect(f"tcp://127.0.0.1:{port}")
                assert_silence(first)
                second.connect(f"tcp://127.0.0.1:{port}")
                assert_list(first, second)
            assert_silence(first)


def test_routers_that_subscribe_during_changes_end_with_the_guards_ids():
    port = free_port()
    feed, index = _feed(port)
    feed.bind()
    hashes = iter(range(1, 1 << 20))

    def change():
        block_hash = next(hashes)
        _store(feed, index, block_hash)
        if block_hash % 3 == 0:
            _drop(feed, block_hash - 1)
        feed.publish()

    with closing(feed), _subscriber(port) as first:
        ids = _follow(first, change)
        with _subscriber(port) as second:
            second_ids = _follow(second, change)
            ids = _follow(first, change, ids)
            second_ids = _follow(second, lambda: None, second_ids)
        assert ids == second_ids == feed._ids


def test_router_drops_the_blocks_of_a_guard_that_restarted():
    port = free_port()
    feed, index = _feed(port)
    feed.bind()
    with _subscriber(port) as router:
        with closing(feed):
            _store(feed, index, 1, 2)
            ids = _follow(router, feed.publish)
            assert ids == {1, 2}
        _wait_until(lambda: _port_is_free(port), timeout=5)
        restarted = _ResidencyFeed("127.0.0.1", port)
        restarted.bind()
        with closing(restarted):
            # The router's socket comes back by itself while it is polled. The Guard
            # has no offer yet, so it can only note that.
            def resubscribed():
                assert not router.poll(1)
                restarted.handle_connections()
                return restarted._list_due

            _wait_until(resubscribed, timeout=2)
            _store(restarted, _attach(restarted), 3)
            assert _follow(router, restarted.publish, ids) == {3}


def test_burst_reaches_a_slow_subscriber_in_full():
    port, burst = free_port(), range(5000)
    feed, index = _feed(port)
    feed.bind()
    with closing(feed), _subscriber(port) as slow:
        _follow(slow, feed.publish)
        feed._endpoint = "x" * 10_000  # More than the buffers behind the queue hold.
        for block_hash in burst:
            _store(feed, index, block_hash)
            feed.publish()
        assert _follow(slow, feed.publish) == {*burst}


def test_stalled_subscriber_does_not_block_or_grow_the_guard(monkeypatch):
    monkeypatch.setattr(residency_module, "_MAX_QUEUED", 1)
    port, sends = free_port(), 200
    feed, _ = _feed(port)
    feed._ids = set(range(1 << 63, (1 << 63) + 16_384))
    feed.bind()

    def publish():
        feed._list_due = True
        feed.publish()

    with closing(feed), _subscriber(port) as stalled:
        _wait_until(lambda: publish() or stalled.poll(1), timeout=5)
        for _ in range(sends):
            publish()
        with _subscriber(port) as live:
            _wait_until(lambda: publish() or live.poll(1), timeout=5)
        received = 0
        while stalled.poll(200):
            stalled.recv()
            received += 1
        assert received < sends  # The rest were dropped, not kept for it.
