# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""One prefix from a Worker's full pool to a read from the KVCR Guard, without a GPU.

1. A Worker fills up, copies ahead to the Guard, and evicts.
2. The router learns that the Guard has the prefix.
3. A second Worker that has the head pulls the tail.
4. The first Worker goes away, and the prefix is read from the Guard.

Workers, Guard, NIXL and sockets are real, in host memory. Only the engine is a
stand-in: `_Worker` calls KVCR as vLLM's connector does.

`test_a_prefix_outlives_its_worker` is the whole story. The other tests run single
stages. Where one starts a copy or a fetch with a hint that the test writes itself, it
shows nothing about copying ahead or about the router's choice, and says so.
"""

import ctypes
import os
from contextlib import ExitStack, closing

import msgspec
import pytest
import zmq
from _kvcr_test_utils import (
    FakeTelemetryStats,
    _has_outstanding_operations,
    _PrefixAdapter,
    _router_hint,
    _wait_until,
    free_port,
)
from test_guard_integration import (
    _DIGEST,
    _REAL_NIXL_TIMEOUT_SECONDS,
    _real_nixl_available,
    _real_nixl_layout,
    _real_nixl_refs,
    _real_nixl_regions,
    _zmq_context,  # noqa: F401 - a fixture
)
from test_hints_fetch import _envelope, _independent
from test_kvcr_remote_target import _unserved_counts

from kvcr import KVCR, KVCRBindings
from kvcr.config import (
    KVCRBackendConfigs,
    KVCRConfig,
    LocalDramOptions,
    RemoteFWDramOptions,
)
from kvcr.policy import KVCachePolicy, LRUPolicy
from kvcr.runtime import progress as kvcr_progress
from kvcr.runtime.control_channels import ZmqPeerControlChannel
from kvcr.service.residency import _ResidencyFeed
from kvcr.service.server import _KVCRService
from kvcr.types import BlockKey, CacheTier, QueryStatus

_PAGE = os.sysconf("SC_PAGE_SIZE")
# Block IDs, first block first. They are opaque: no order, and all 64 bits are used.
_PREFIX = (
    0xC41D_09E2_7B55_A610,
    0x07F3_5A8C_11D9_4E2B,
    0xFFFF_FFFF_FFFF_FFFF,
    0x5E60_B7A4_C83F_0D92,
)
_HEAD, _TAIL = _PREFIX[:2], _PREFIX[2:]
_FILLER = tuple(0x51ED_0000_0000_0000 + 7 * n for n in range(12))
_OTHER = (0x9B2C_6D1E_F047_8835, 0x3A71_E4C9_0586_BD1F)
# `_PREFIX` and `_FILLER` fill a Worker, so `_OTHER` takes the place of `_TAIL`. A Guard
# may pin a quarter of a small pool at once: here, just the whole prefix.
_WORKER_SLOTS = len(_PREFIX) + len(_FILLER)
_GUARD_SLOTS = _WORKER_SLOTS + len(_OTHER)  # It never has to evict.

_HIT, _MISS = (QueryStatus.HIT, CacheTier.LOCAL_G2), (QueryStatus.MISS, None)
_FETCHABLE = (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2)


# ---- Interfaces that this branch does not have. Each is used in one place only, here.
# A test that needs a missing one is an expected failure that names it. If a part lands
# under another name, change it here, or its tests stay expected failures.


class _GuardEndpoint:
    """How a Worker is told its Guard: as on wip/kvcr-guard-endpoint, 75e563bc."""

    missing = "RemoteFWDramOptions.guard_endpoint (lane 4a)"

    @staticmethod
    def ready():
        return "guard_endpoint" in RemoteFWDramOptions.__struct_fields__

    @staticmethod
    def options(endpoint):
        return {"guard_endpoint": endpoint}


class _CopyAhead:
    """The Worker's offers ahead of eviction, on in the default policy.

    The names are those of an uncommitted draft on wip/kvcr-guard-copy-ahead.
    """

    missing = "KVCachePolicy.copy_ahead_blocks and the never-offered counter (lane 2)"

    @staticmethod
    def ready():
        return hasattr(KVCachePolicy, "copy_ahead_blocks")

    @staticmethod
    def policy_without_it():
        policy = LRUPolicy()
        policy.copy_ahead_blocks = 0
        return policy

    @staticmethod
    def never_offered(worker):
        counts = _unserved_counts(worker.kvcr.get_stats().records)
        return counts.get(("copy_ahead", "never_offered"), 0)


class _Router:
    """Dynamo's router, following the Guard's feed. NOT WRITTEN YET.

    To be a child process under a Python that has Dynamo's binding, because the reader
    is private to the router. The child sets DYN_ROUTER_KVCR_GUARD_ADDRESS to
    `feed_address`, then hosts a `KvStateAgentHost`, one engine-less Worker endpoint
    with a `KvStateAttachmentOwner` for each KVCR Worker, and a `KvRouter`.

    The router learns a block's place from its tokens and parent, which KVCR does not
    report. The child makes them up from `chains`, for events and requests alike. The
    Workers register without a hint source, so that a hint can only name the Guard.
    """

    missing = "a process with Dynamo's KvRouter and Guard reader (Dynamo b34cd565)"

    @staticmethod
    def ready():
        return False

    def __init__(self, feed_address, chains):
        raise NotImplementedError

    def add_worker(self, name):
        """Register a Worker; return once requests can reach it."""
        raise NotImplementedError

    def remove_worker(self, name):
        """Delete a Worker; return once the router has dropped it."""
        raise NotImplementedError

    def publish(self, name, event):
        """Publish an `InventoryEvent` as the KV event that the engine sends."""
        raise NotImplementedError

    def hint(self, name, ids):
        """Route a request for the chain `ids` to a Worker; return the hint envelope
        that arrives there with it, or None."""
        raise NotImplementedError


def _needs(*parts):
    missing = [part.missing for part in parts if not part.ready()]
    if missing:
        pytest.xfail("missing: " + "; ".join(missing))


# ---- The stand-in for the engine, and what the stages share.


def _keys(ids):
    return [BlockKey(block_id.to_bytes(8, "big")) for block_id in ids]


def _ids(keys):
    return [int.from_bytes(key, "big") for key in keys]


def _payload(block_id):
    """Bytes that only this block has."""
    return block_id.to_bytes(8, "big") * (_PAGE // 8)


class _RecordingControl(ZmqPeerControlChannel):
    """The real channel, noting which blocks its owner asks which peer for."""

    def __init__(self):
        super().__init__("127.0.0.1", free_port(), "127.0.0.1")
        self.pulls = []

    def send(self, endpoint, message):
        decoded = msgspec.msgpack.decode(message)
        if decoded["type"] == "start_write":
            self.pulls.extend((endpoint, key) for key in _ids(decoded["keys"]))
        return super().send(endpoint, message)


class _Worker:
    """A KVCR Worker with room for `_WORKER_SLOTS` blocks."""

    def __init__(self, name, policy=None, **remote_options):
        self.name = name
        self.results = {}
        self.events = []
        self.framework = ctypes.create_string_buffer(_WORKER_SLOTS * _PAGE)
        self.pool = ctypes.create_string_buffer(_WORKER_SLOTS * _PAGE)
        self.control = _RecordingControl()
        layout = _real_nixl_layout(False)
        self.kvcr = KVCR(
            KVCRConfig(
                nixl_agent_name=name,
                pool_layouts=layout,
                enable_telemetry=True,
                nixl_listen_port=0,
                operation_timeout_ms=_REAL_NIXL_TIMEOUT_SECONDS * 1000,
                abandon_timeout_ms=_REAL_NIXL_TIMEOUT_SECONDS * 2000,
            ),
            KVCRBindings(
                key_adapter=_PrefixAdapter(),
                framework_control=self.control,
                inventory_sink=self.events.append,
                stats_factory=FakeTelemetryStats,
                policy=policy,
            ),
            KVCRBackendConfigs(
                framework_regions=_real_nixl_regions(
                    ctypes.addressof(self.framework), layout, count=_WORKER_SLOTS
                ),
                local_dram=LocalDramOptions(
                    [("", ctypes.addressof(self.pool), len(self.pool))]
                ),
                remote_fw_dram=RemoteFWDramOptions(
                    eager_ctrl_connect=False,
                    compatibility_digest=_DIGEST,
                    **remote_options,
                ),
            ),
        )

    def close(self):
        """Go away, and leave no bytes that a later read could still find."""
        if self.kvcr is not None:
            self.kvcr.close()
            self.kvcr = None
            for memory in (self.framework, self.pool):
                ctypes.memset(memory, 0, len(memory))

    def poll(self):
        self.results.update(self.kvcr.poll_completed())

    def status(self, ids, request_id=None):
        return self.kvcr.query(_keys(ids), request_id)

    def evicted(self):
        return [
            block_id
            for event in self.events
            if event.removed
            for block_id in _ids(event.keys)
        ]

    def _finish(self, handle, ids):
        def done():
            self.poll()
            return handle in self.results

        _wait_until(done, timeout=_REAL_NIXL_TIMEOUT_SECONDS)
        results = self.results.pop(handle)
        assert all(results[key].success for key in _keys(ids)), results

    def _refs(self, ids):
        layout = _real_nixl_layout(False)
        return {
            key: _real_nixl_refs(self.name, layout, element_index=index)
            for index, key in enumerate(_keys(ids))
        }

    def store(self, ids):
        """Store a chain, then give KVCR its order, as vLLM does."""
        for index, block_id in enumerate(ids):
            address = ctypes.addressof(self.framework) + index * _PAGE
            ctypes.memmove(address, _payload(block_id), _PAGE)
        self._finish(self.kvcr.deposit(self._refs(ids)), ids)
        self.kvcr.align_sequence(_keys(ids))

    def drop(self, ids):
        self.kvcr.submit_hint(_router_hint(None, ids, action_type="kv.invalidate"))

        def dropped():
            self.poll()
            return self.status(ids) == [_MISS] * len(ids)

        _wait_until(dropped, timeout=_REAL_NIXL_TIMEOUT_SECONDS)

    def read(self, ids, request_id):
        """Load a chain into cleared memory, and check every byte of it."""
        ctypes.memset(self.framework, 0, len(self.framework))
        handle = self.kvcr.deliver(self._refs(ids), request_id=request_id)
        self._finish(handle, ids)
        self.kvcr.discard_hint(request_id)
        for index, block_id in enumerate(ids):
            loaded = self.framework.raw[index * _PAGE : (index + 1) * _PAGE]
            assert loaded == _payload(block_id), f"block {block_id:#x}"


class _Scene:
    """A capacity-only Guard with its feed, and the Workers around it."""

    def __init__(self, directory, stack):
        self._stack = stack
        self.workers = []
        self.guard_control = _RecordingControl()
        self.guard_endpoint = self.guard_control.endpoint
        feed_port = free_port()
        self.feed_address = f"tcp://127.0.0.1:{feed_port}"
        service = _KVCRService(
            directory / "service.sock",
            directory,
            guard_count=1,
            pool_sizes_bytes=(_GUARD_SLOTS * _PAGE,),
            journal_bytes=2 * _PAGE,
            compatibility_digest=_DIGEST,
            capacity_control=self.guard_control,
            residency_feed=_ResidencyFeed("127.0.0.1", feed_port),
        )
        stack.enter_context(closing(service))
        self.guard = service._registry._guards[0]

    def start_worker(self, name, **options):
        worker = _Worker(name, **options)
        self._stack.callback(worker.close)
        self.workers.append(worker)
        return worker

    def remove_worker(self, worker):
        self.workers.remove(worker)
        worker.close()

    def until(self, predicate):
        """Wait for `predicate`, while every Worker keeps polling as its engine does."""

        def ready():
            for worker in self.workers:
                worker.poll()
            return predicate()

        _wait_until(ready, timeout=_REAL_NIXL_TIMEOUT_SECONDS)

    def guard_has(self, ids):
        assert self.guard._failure is None
        return self.guard._serving and (
            self.guard._core.query(_keys(ids)) == [_HIT] * len(ids)
        )

    def until_copied(self, worker, ids=_PREFIX):
        """Wait until the Guard has the blocks, whether or not its first pull failed.

        Also until no transfer pins them in the Worker, which could not evict them.
        """
        self.until(
            lambda: self.guard_has(ids) and not _has_outstanding_operations(worker.kvcr)
        )


@pytest.fixture
def scene(tmp_path, monkeypatch, _zmq_context):  # noqa: F811
    monkeypatch.setattr(
        kvcr_progress, "_STARTUP_TIMEOUT_SECONDS", _REAL_NIXL_TIMEOUT_SECONDS
    )
    for name in ("KVCR_COMPATIBILITY_DIGEST", "KVCR_GUARD_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    if not _real_nixl_available():
        pytest.skip("no runnable NIXL agent on this machine")
    with ExitStack() as stack:
        yield _Scene(tmp_path, stack)


def _test_written_hint(scene):
    """The form of Dynamo's kv_fetch hint: every block from the first one on."""
    return _router_hint(scene.guard_endpoint, _PREFIX)


def _copy_by_a_test_written_hint(scene, worker, ids=_PREFIX):
    """Get a chain into the Guard WITHOUT the Worker's copy-ahead."""
    offer = _independent("copy", scene.guard_endpoint, ids, "kv.prefetch")
    worker.kvcr.submit_hint(_envelope(offer))
    scene.until_copied(worker, ids)


# ---- The stages.


def _evict_the_tail(scene, worker):
    """Stage 1, second half: a full Worker makes room, and the Guard is unaffected.

    The prefix goes first only while it is older than `_FILLER`. So when a copy ends
    after `_FILLER` is stored, this also shows that the pull was not a use.
    """
    assert worker.status(_PREFIX + _FILLER) == [_HIT] * _WORKER_SLOTS
    assert worker.evicted() == []  # The Guard got copies; nothing was moved.

    worker.store(_OTHER)

    assert worker.status(_HEAD + _TAIL) == [_HIT] * 2 + [_MISS] * 2
    assert sorted(worker.evicted()) == sorted(_TAIL)
    assert scene.guard_has(_PREFIX)


def _pull_the_tail(scene, worker, hint):
    """Stage 3: only the blocks that the Worker lacks come from the Guard."""
    worker.kvcr.submit_hint(hint, "tail")
    assert worker.status(_HEAD + _TAIL, "tail") == [_HIT] * 2 + [_FETCHABLE] * 2

    worker.read(_PREFIX, "tail")

    assert sorted(worker.control.pulls) == sorted(
        (scene.guard_endpoint, block_id) for block_id in _TAIL
    )
    assert scene.guard_has(_PREFIX)


def _read_all_from_the_guard(scene, worker, hint):
    """Stage 4: the reading Worker has no block of the prefix."""
    worker.control.pulls.clear()
    assert worker.status(_PREFIX) == [_MISS] * len(_PREFIX)
    worker.kvcr.submit_hint(hint, "all")
    assert worker.status(_PREFIX, "all") == [_FETCHABLE] * len(_PREFIX)

    worker.read(_PREFIX, "all")

    assert sorted(worker.control.pulls) == sorted(
        (scene.guard_endpoint, block_id) for block_id in _PREFIX
    )


def _names_the_guard(scene, hint, ids):
    """Whether the hint is one fetch from the Guard, of these blocks in this order."""
    if hint is None:
        return False
    [action] = hint.actions
    return action.action_type == "kv.fetch" and action.payload == {
        "source_control_endpoint": scene.guard_endpoint,
        "block_hashes": list(ids),
    }


# ---- The tests.


def test_a_prefix_outlives_its_worker(scene):
    """All four stages. The test writes no hint: the Worker's policy starts the copies
    and Dynamo's router starts the fetches."""
    _needs(_GuardEndpoint, _CopyAhead, _Router)
    router = _Router(scene.feed_address, chains=(_PREFIX, _FILLER, _OTHER))
    options = _GuardEndpoint.options(scene.guard_endpoint)
    first = scene.start_worker("life-first", **options)
    second = scene.start_worker("life-second", **options)
    for worker in scene.workers:
        router.add_worker(worker.name)
    published = {worker.name: 0 for worker in scene.workers}

    def routed_to_the_guard():
        """Pass on what the engines report, then ask for the second Worker's hint."""
        for worker in scene.workers:
            for event in worker.events[published[worker.name] :]:
                router.publish(worker.name, event)
            published[worker.name] = len(worker.events)
        return _names_the_guard(scene, router.hint(second.name, _PREFIX), _PREFIX)

    # 1. The first Worker fills up and copies ahead.
    first.store(_PREFIX)
    first.store(_FILLER)
    scene.until_copied(first)
    # 2. The router learns it while the first Worker still describes the blocks.
    scene.until(routed_to_the_guard)
    # 1. The Worker evicts, and had offered everything that it evicts.
    _evict_the_tail(scene, first)
    assert _CopyAhead.never_offered(first) == 0

    # 3. The second Worker has the head and pulls the tail.
    second.store(_HEAD)
    assert routed_to_the_guard()
    _pull_the_tail(scene, second, router.hint(second.name, _PREFIX))

    # 4. The first Worker goes away, and the second one drops its copy. Only the Guard's
    # own entries can still lead the router to the prefix.
    scene.remove_worker(first)
    router.remove_worker(first.name)
    second.drop(_HEAD)
    assert routed_to_the_guard()
    _read_all_from_the_guard(scene, second, router.hint(second.name, _PREFIX))


def test_worker_copies_ahead_of_eviction(scene):
    """Stage 1 alone. Only the Worker's setting names the Guard; the test writes just
    the hint for reading the blocks back."""
    _needs(_GuardEndpoint, _CopyAhead)
    options = _GuardEndpoint.options(scene.guard_endpoint)
    first = scene.start_worker("ahead-first", **options)

    first.store(_PREFIX)
    first.store(_FILLER)
    scene.until_copied(first)

    _evict_the_tail(scene, first)
    assert _CopyAhead.never_offered(first) == 0
    second = scene.start_worker("ahead-second")
    _read_all_from_the_guard(scene, second, _test_written_hint(scene))


def test_worker_counts_the_blocks_that_it_evicts_without_an_offer(scene):
    """The control for the zero counts above: a policy that offers nothing."""
    _needs(_GuardEndpoint, _CopyAhead)
    options = _GuardEndpoint.options(scene.guard_endpoint)
    policy = _CopyAhead.policy_without_it()
    worker = scene.start_worker("uncopied", policy=policy, **options)

    for chain in (_PREFIX, _FILLER, _OTHER):
        worker.store(chain)

    assert sorted(worker.evicted()) == sorted(_TAIL)
    assert _CopyAhead.never_offered(worker) == len(_TAIL)


def test_second_chain_copies_only_its_new_blocks(scene):
    """Two chains with the same start; the copies are started by test-written hints."""
    worker = scene.start_worker("shared-start")
    worker.store(_PREFIX)
    _copy_by_a_test_written_hint(scene, worker)
    pulls = scene.guard_control.pulls
    assert sorted(pulls) == sorted((worker.control.endpoint, i) for i in _PREFIX)
    pulls.clear()

    second_chain = _HEAD + _OTHER
    worker.store(second_chain)
    _copy_by_a_test_written_hint(scene, worker, second_chain)

    assert sorted(pulls) == sorted((worker.control.endpoint, i) for i in _OTHER)
    assert scene.guard_has(_PREFIX)


def test_block_that_the_feed_adds_can_be_read_from_the_guard(scene):
    """Stage 2, the Guard's half; Dynamo's reader is not in it.

    The copy and the fetch are started by hints that the test writes. The Guard stores
    a block before it announces it. This can miss a wrong order, as the Guard may store
    the block before the test has read the message.
    """
    listed, senders = set(), set()

    with closing(zmq.Context.instance().socket(zmq.SUB)) as feed:
        feed.linger = 0
        feed.subscribe(b"")
        feed.connect(scene.feed_address)

        def lists_the_prefix():
            nonlocal listed
            while feed.poll(0):
                message = msgspec.msgpack.decode(feed.recv())
                senders.add((message["guard_endpoint"], message["guard_incarnation"]))
                listed = set(message.get("complete_native_ids", listed))
                listed |= set(message.get("added_native_ids", ()))
                listed -= set(message.get("removed_native_ids", ()))
                assert scene.guard_has(tuple(listed))
            return listed == set(_PREFIX)

        first = scene.start_worker("feed-first")
        first.store(_PREFIX)
        _copy_by_a_test_written_hint(scene, first)
        scene.until(lists_the_prefix)

    [(endpoint, _)] = senders
    assert endpoint == scene.guard_endpoint
    second = scene.start_worker("feed-second")
    _read_all_from_the_guard(scene, second, _test_written_hint(scene))


def test_second_worker_with_the_head_pulls_the_tail(scene):
    """Stage 3 alone, with real eviction in the first Worker.

    The copy and the fetch are started by hints that the test writes.
    """
    first = scene.start_worker("tail-first")
    first.store(_PREFIX)
    _copy_by_a_test_written_hint(scene, first)
    first.store(_FILLER)
    _evict_the_tail(scene, first)

    second = scene.start_worker("tail-second")
    second.store(_HEAD)
    _pull_the_tail(scene, second, _test_written_hint(scene))


def test_guard_serves_the_prefix_after_its_worker_is_gone(scene):
    """Stage 4 alone: the only Worker that ever had the prefix is closed and wiped.

    The copy and the fetch are started by hints that the test writes.
    """
    first = scene.start_worker("gone-first")
    first.store(_PREFIX)
    _copy_by_a_test_written_hint(scene, first)
    first.store(_FILLER)
    _evict_the_tail(scene, first)
    scene.remove_worker(first)

    second = scene.start_worker("gone-second")
    _read_all_from_the_guard(scene, second, _test_written_hint(scene))
