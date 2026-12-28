# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""One prefix from a Worker's full pool to a read from the KVCR Guard, without a GPU.

Workers, Guard, NIXL and sockets are real, in host memory. `_Worker` stands in for the
engine: it calls KVCR as vLLM's connector does, and publishes KV events.

Dynamo's router is real too, in a process of its own (`_dynamo_router.py`). Its tests
need KVCR_TEST_DYNAMO_PYTHON: a Python that has Dynamo's binding, with the KVCR Guard
reader.
"""

import ctypes
import json
import os
import subprocess
from contextlib import ExitStack, closing
from pathlib import Path
from threading import Timer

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
from test_hints_fetch import _FETCHABLE, _HIT, _MISS, _envelope, _independent
from test_kvcr_remote_target import _unserved_counts

from kvcr import KVCR, KVCRBindings
from kvcr.config import (
    KVCRBackendConfigs,
    KVCRConfig,
    LocalDramOptions,
    RemoteFWDramOptions,
)
from kvcr.hints.hint_types import KvHintsEnvelope
from kvcr.policy import KVCachePolicy, LRUPolicy
from kvcr.runtime import progress as kvcr_progress
from kvcr.runtime.control_channels import ZmqPeerControlChannel
from kvcr.service.residency import _ResidencyFeed
from kvcr.service.server import _KVCRService
from kvcr.types import BlockKey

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
_TOKENS_PER_BLOCK = 16


def _keys(ids):
    return [BlockKey(block_id.to_bytes(8, "big")) for block_id in ids]


def _ids(keys):
    return [int.from_bytes(key, "big") for key in keys]


def _payload(block_id):
    """Bytes that only this block has."""
    return block_id.to_bytes(8, "big") * (_PAGE // 8)


def _tokens(ids):
    """Tokens that only these blocks have."""
    starts = [(_PREFIX + _FILLER + _OTHER).index(i) * _TOKENS_PER_BLOCK for i in ids]
    return [start + n for start in starts for n in range(_TOKENS_PER_BLOCK)]


def _copy_ahead_options(scene):
    """The options of a Worker that copies ahead of eviction, with the default policy.

    An expected failure as long as KVCR lacks a part.
    """
    missing = []
    if "guard_endpoint" not in RemoteFWDramOptions.__struct_fields__:
        missing.append("RemoteFWDramOptions.guard_endpoint (wip/kvcr-guard-endpoint)")
    if not hasattr(KVCachePolicy, "copy_ahead_blocks"):
        missing.append("KVCachePolicy.copy_ahead_blocks (wip/kvcr-guard-copy-ahead)")
    if missing:
        pytest.xfail("missing: " + "; ".join(missing))
    return {"guard_endpoint": scene.guard_endpoint}


def _never_offered(worker):
    counts = _unserved_counts(worker.kvcr.get_stats().records)
    return counts.get(("copy_ahead", "never_offered"), 0)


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

    def pulled_from(self, endpoint):
        """The blocks asked for since the last call, all from the peer at `endpoint`."""
        pulls, self.pulls = self.pulls, []
        assert {peer for peer, _ in pulls} == {endpoint}
        return sorted(block_id for _, block_id in pulls)


class _Router:
    """Dynamo's router, following the Guard's feed."""

    def __init__(self, directory, stack, feed_address):
        python = os.environ.get("KVCR_TEST_DYNAMO_PYTHON")
        if not python:
            pytest.skip("KVCR_TEST_DYNAMO_PYTHON names no Python with Dynamo's binding")
        policy = directory / "policy.yaml"
        policy.write_text("worker_selection: {aggregated: {type: kvcr}}")
        script = Path(__file__).with_name("_dynamo_router.py")
        self._log = directory / "dynamo.log"
        with self._log.open("w") as log:
            self._process = subprocess.Popen(
                [python, script, str(_TOKENS_PER_BLOCK), policy],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                env={
                    **os.environ,
                    "DYN_ROUTER_KVCR_GUARD_ADDRESS": feed_address,
                    "DYN_FILE_KV": str(directory / "discovery"),
                    "DYN_TCP_RPC_HOST": "127.0.0.1",
                    "DYN_TCP_RESPONSE_STREAM_HOST": "127.0.0.1",
                },
            )
        stack.enter_context(self._process)
        stack.callback(self._process.kill)

    def call(self, method, *arguments):
        """Call a method of the process's `_Dynamo`."""
        watchdog = Timer(_REAL_NIXL_TIMEOUT_SECONDS, self._process.kill)
        watchdog.start()
        try:
            print(json.dumps([method, arguments]), file=self._process.stdin, flush=True)
            answer = json.loads(self._process.stdout.readline() or "{}")
        finally:
            watchdog.cancel()
        assert "result" in answer, (method, answer, self._log.read_text()[-4000:])
        return answer["result"]


class _Worker:
    """A KVCR Worker with room for `_WORKER_SLOTS` blocks."""

    def __init__(self, name, policy=None, **remote_options):
        self.name = name
        self.results = {}
        self.events = []
        self.parents = {}
        self.kv_events = None  # Where the engine publishes, if a router listens.
        self.published = 0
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
        while self.kv_events is not None and self.published < len(self.events):
            event = self.events[self.published]
            batch = [0.0, [self._kv_event(event, i) for i in _ids(event.keys)], 0]
            sequence = self.published.to_bytes(8, "big")
            self.kv_events.send_multipart(
                [b"", sequence, msgspec.msgpack.encode(batch)]
            )
            self.published += 1

    def _kv_event(self, event, block_id):
        """What an engine publishes for a block that KVCR has stored or evicted."""
        common = {"block_hashes": [block_id], "medium": "CPU", "ownership": "kvcr"}
        if event.removed:
            return {"type": "BlockRemoved", **common}
        return {
            "type": "BlockStored",
            "parent_block_hash": self.parents.get(block_id),
            "token_ids": _tokens([block_id]),
            "block_size": _TOKENS_PER_BLOCK,
            **common,
        }

    def status(self, ids, request_id=None):
        return self.kvcr.query(_keys(ids), request_id)

    def evicted(self):
        return [i for event in self.events if event.removed for i in _ids(event.keys)]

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
        self.parents.update(zip(ids[1:], ids))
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
        self._directory, self._stack = directory, stack
        self.router = None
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

    def start_router(self):
        self.router = _Router(self._directory, self._stack, self.feed_address)

    def start_worker(self, name, **options):
        worker = _Worker(name, **options)
        self._stack.callback(worker.close)
        self.workers.append(worker)
        if self.router is not None:
            # XPUB also tells when Dynamo has subscribed, so that no event is lost.
            socket = zmq.Context.instance().socket(zmq.XPUB)
            worker.kv_events = self._stack.enter_context(closing(socket))
            socket.linger = 0
            port = socket.bind_to_random_port("tcp://127.0.0.1")
            self.router.call("add_worker", name, f"tcp://127.0.0.1:{port}")
            assert socket.poll(_REAL_NIXL_TIMEOUT_SECONDS * 1000)
            assert socket.recv() == b"\x01"
        return worker

    def remove_worker(self, worker):
        self.workers.remove(worker)
        if self.router is not None:
            self.router.call("remove_worker", worker.name)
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

    def goes_to(self):
        """The name of the Worker to which the router sends a prompt with `_PREFIX`."""
        return self.router.call("choose", _tokens(_PREFIX) + [0])

    def fetch_hint(self, worker):
        """A hint to fetch `_PREFIX` from the Guard: the router's, or else the test's.

        Waits until the router has learned that the Guard has all of it.
        """
        written = _router_hint(self.guard_endpoint, _PREFIX)
        if self.router is None:
            return written
        wanted = written.actions[0].payload
        hint = None

        def names_the_guard():
            nonlocal hint
            answer = self.router.call("hint", worker.name, _tokens(_PREFIX) + [0])
            if answer is None:
                return False
            hint = msgspec.convert(answer, KvHintsEnvelope)
            [action] = hint.actions
            return (action.action_type, action.payload) == ("kv.fetch", wanted)

        self.until(names_the_guard)
        return hint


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


def _copy_by_a_test_written_hint(scene, worker, ids=_PREFIX):
    """Get a chain into the Guard WITHOUT the Worker's copy-ahead."""
    offer = _independent("copy", scene.guard_endpoint, ids, "kv.prefetch")
    worker.kvcr.submit_hint(_envelope(offer))
    scene.until_copied(worker, ids)


@pytest.mark.parametrize("hints", ["test", "dynamo"])
@pytest.mark.parametrize("copies", ["hinted", "ahead"])
def test_a_prefix_outlives_its_worker(scene, copies, hints):
    """The whole story. In `ahead-dynamo`, the test starts no copy and no fetch itself.

    With `hinted` copies the test tells the Guard what to pull, which shows nothing
    about copying ahead. With `test` hints it tells the second Worker where to fetch,
    which shows nothing about the router.
    """
    if hints == "dynamo":
        scene.start_router()
    options = _copy_ahead_options(scene) if copies == "ahead" else {}
    first = scene.start_worker(f"first-{copies}-{hints}", **options)
    second = scene.start_worker(f"second-{copies}-{hints}", **options)

    # 1. The first Worker fills up, and the Guard gets a copy of the prefix.
    first.store(_PREFIX)
    if copies == "hinted":
        _copy_by_a_test_written_hint(scene, first)
    first.store(_FILLER)
    scene.until_copied(first)

    # 2. The router learns it. Prompts still go to the Worker that has the prefix. It
    # would choose at random if neither had it.
    scene.fetch_hint(second)
    if scene.router is not None:
        assert {scene.goes_to() for _ in range(10)} == {first.name}

    # The first Worker evicts the end of the prefix. With `ahead` copies this also shows
    # that the Guard's pull was not a use: that would have made `_FILLER` the older one.
    assert first.status(_PREFIX + _FILLER) == [_HIT] * _WORKER_SLOTS
    assert first.evicted() == []  # The Guard got copies; nothing was moved.
    first.store(_OTHER)
    assert first.status(_HEAD + _TAIL) == [_HIT] * 2 + [_MISS] * 2
    assert sorted(first.evicted()) == sorted(_TAIL)
    if copies == "ahead":
        assert _never_offered(first) == 0

    # 3. The second Worker has the head, and pulls only the tail from the Guard.
    second.store(_HEAD)
    second.kvcr.submit_hint(scene.fetch_hint(second), "tail")
    assert second.status(_HEAD + _TAIL, "tail") == [_HIT] * 2 + [_FETCHABLE] * 2
    second.read(_PREFIX, "tail")
    assert second.control.pulled_from(scene.guard_endpoint) == sorted(_TAIL)

    # 4. The first Worker goes away, and the second one drops the head. Now only the
    # Guard has the prefix, and the router still knows.
    scene.remove_worker(first)
    second.drop(_HEAD)
    if scene.router is not None:
        scene.until(lambda: scene.goes_to() == second.name)
    second.kvcr.submit_hint(scene.fetch_hint(second), "all")
    assert second.status(_PREFIX, "all") == [_FETCHABLE] * len(_PREFIX)
    second.read(_PREFIX, "all")
    assert second.control.pulled_from(scene.guard_endpoint) == sorted(_PREFIX)


def test_worker_counts_the_blocks_that_it_evicts_without_an_offer(scene):
    """The control for the zero count above: a policy that offers nothing."""
    options = _copy_ahead_options(scene)
    policy = LRUPolicy()
    policy.copy_ahead_blocks = 0
    worker = scene.start_worker("uncopied", policy=policy, **options)

    for chain in (_PREFIX, _FILLER, _OTHER):
        worker.store(chain)

    assert sorted(worker.evicted()) == sorted(_TAIL)
    assert _never_offered(worker) == len(_TAIL)


def test_second_chain_copies_only_its_new_blocks(scene):
    """Two chains with the same start; the copies are started by test-written hints."""
    worker = scene.start_worker("shared-start")
    source = worker.control.endpoint
    worker.store(_PREFIX)
    _copy_by_a_test_written_hint(scene, worker)
    assert scene.guard_control.pulled_from(source) == sorted(_PREFIX)

    second_chain = _HEAD + _OTHER
    worker.store(second_chain)
    _copy_by_a_test_written_hint(scene, worker, second_chain)

    assert scene.guard_control.pulled_from(source) == sorted(_OTHER)
    assert scene.guard_has(_PREFIX)


def test_guard_has_every_block_that_its_feed_lists(scene):
    """The Guard stores a block before it announces it.

    This can miss a wrong order: the Guard may store the block before the test has read
    the message. The copy is started by a hint that the test writes.
    """
    listed = set()

    with closing(zmq.Context.instance().socket(zmq.SUB)) as feed:
        feed.linger = 0
        feed.subscribe(b"")
        feed.connect(scene.feed_address)

        def lists_the_prefix():
            nonlocal listed
            while feed.poll(0):
                message = msgspec.msgpack.decode(feed.recv())
                assert message["guard_endpoint"] == scene.guard_endpoint
                listed = set(message.get("complete_native_ids", listed))
                listed |= set(message.get("added_native_ids", ()))
                listed -= set(message.get("removed_native_ids", ()))
                assert scene.guard_has(tuple(listed))
            return listed == set(_PREFIX)

        worker = scene.start_worker("feed")
        worker.store(_PREFIX)
        _copy_by_a_test_written_hint(scene, worker)
        scene.until(lists_the_prefix)
