# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DRAM-only Guard proof (dram-guard Phase 1): a promoted Guard as a pull destination.

Linux only, no GPU, no cluster, real NIXL. From the repo root:

    PYTHONPATH=src python tests/e2e/dram_guard_proof.py \\
        --workdir /dev/shm/<new> --logdir <new>

Each NIXL UCX agent takes about 21 MB of /dev/shm, and up to four are live at once
(Guard, source, a consumer, the next consumer). Docker's default 64 MB /dev/shm
fits two: the third segfaults in nixl create_backend. Run docker with --shm-size=1g.

Structure, helpers and the stood-in pod API are copied from tests/e2e/restart_proof.py
(wip/guard-no-budget-proof-b); the supervisor argv follows this base's
tests/unit/test_gaas_s4_claim_e2e.py (--guard-count, --pool-sizes-gb, --slot-cap-bytes).

Steps (rows of research/dram-guard/phase1-outcome-table.md):
  1  supervisor + storage claimant (``kvcr.service.claimant --mode hold``, total = min
     = max, a small non-sparse pool); the claimant exits and the Guard promotes:
     ``KVCR_EVENT guard_promoted ... recovered_blocks=0``.
  2  a source KVCR deposits N blocks with a per-block pattern; sha256 per block.
  3  the source gets a kv.move hint naming the Guard as destination; the Guard
     pulls (it sends start_write to the source). Seen in the source's DEBUG log
     (``source_transfer_requested``) and the Guard's (``target_transfer_started``,
     ``KV hint result``).
  4  a consumer KVCR pulls the N blocks from the Guard (kv.fetch hint + deliver into
     its own buffer); sha256 compared with step 2.
  5  SIGKILL the supervisor, start it again with the same argv, re-claim (hold);
     SLOT_HELD replies are retried for up to 60 s (5a). recovered_blocks parsed from
     guard_promoted; a second consumer, started before the kill, pulls again (5b:
     kill -9 to its successful fetch).

The driver measures. A refusal, a missing start_write or recovered_blocks != N is
recorded in its row and is not worked around (no change under src/).

Real: kvcr.service.server.main in its own process (slot server, toucher holders,
Guard with a real NIXL agent); holders (kvcr.service.holder, one process per pod);
the claimant (kvcr.service.claimant); source and consumers (public KVCR API, real
NIXL, ZMQ control). Stood in: the Kubernetes pod API (a file-backed dict that runs
the holder process, so it outlives the supervisor) and the local-only flags
--namespace/--node-name/--advertise-host 127.0.0.1/--no-require-pod-identity.
Test-only glue: the source's key adapter (a dict between BlockKey and router hash).
"""

import argparse
import contextlib
import copy
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

SCRIPT = Path(__file__).resolve()
SRC = SCRIPT.parents[2] / "src"

BLOCK = 1 << 20  # bytes per block: small, so the pool is populated, not sparse
POOL_BYTES = 256 << 20  # the hold claim: total = minimum = maximum
SLOT_CAP = 4 << 30  # covers the service's 2 GiB headroom plus the pool
DIGEST = "01" * 32
NAME = "dram-guard-proof"  # tenant = lineage
GUARD_INDEX = 0
KEY_SIZE = 36  # the hold claimant's default key size (claimant.py _HOLD_KEY_SIZE)
IMAGE = (
    "nvcr.io/0980761089281446/kapila-dev@sha256:"
    "03b4bf94e4b224715986bc80265b9c5820ad16e4fcfb5f334c5ab37b6defa3eb"
)
RECLAIM_WINDOW_S = 60.0  # retry SLOT_HELD this long (lease TTL is 10 s)
MOVE_ACTION = "dgp-move"

PROMOTED = re.compile(
    r"KVCR_EVENT guard_promoted .*recovered_blocks=(\d+) .*control=(\S+)"
)
HINT_RESULT = re.compile(
    r"KV hint result; action_id=(\S+) action_type=(\S+) status=(\S+) reason=(\S+) "
    r"failures=(.*)$"
)
SOURCE_WRITE = re.compile(r"KVCR_EVENT source_transfer_requested .*blocks=(\d+)")
TARGET_PULL = re.compile(r"KVCR_EVENT target_transfer_started .*blocks=(\d+)")

ROWS = {  # step -> (name, pass check), as in phase1-outcome-table.md
    "1": (
        "supervisor + storage claimant (hold)",
        "log KVCR_EVENT guard_promoted ... recovered_blocks=0",
    ),
    "2": (
        "source KVCR deposits N patterned blocks",
        "N blocks written, per-block sha256 recorded",
    ),
    "3": (
        "kv.move via a test key adapter",
        "Guard start_write observed for N blocks",
    ),
    "4": (
        "consumer KVCR fetches from Guard",
        "N blocks fetched, sha256 equal to step 2",
    ),
    "5": (
        "kill -9 supervisor, restart, re-claim",
        "recovered_blocks == N; consumer bytes equal again",
    ),
    "5a": (
        "SLOT_HELD wait on re-claim",
        "record whether SLOT_HELD occurred and wait time (lease TTL 10 s)",
    ),
    "5b": (
        "kill-to-serve time",
        "seconds from kill -9 to first successful consumer fetch",
    ),
}


def _stamp() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _say(log: Path, text: str) -> None:
    line = f"{_stamp()} {text}"
    with log.open("a") as out:
        out.write(line + "\n")
    print(line, flush=True)


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return False
    return state != "Z"


def _key(index: int) -> bytes:
    """A 36 B key: the Guard's pool headers index only keys of their key size."""
    digest = hashlib.sha256(f"dram guard proof key {index}".encode()).digest()
    return b"DGP1" + digest


def _router_hash(index: int) -> int:
    return int.from_bytes(hashlib.sha256(_key(index)).digest()[:8], "little") >> 1


def _pattern(index: int) -> bytes:
    return hashlib.shake_256(f"dram guard proof block {index}".encode()).digest(BLOCK)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _logging() -> None:
    import logging

    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stdout,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )


def _emit(tag: str, value) -> None:
    print(f"{tag} {json.dumps(value)}", flush=True)


# -- service process ----------------------------------------------------------


class _Pods:
    """The pod API, kept in a file (holders outlive the supervisor). A pod is
    Failed once its holder process is gone; creating one starts the holder.
    Modeled on tests/unit/test_node_service.py FakeAPI without its pytest import."""

    def __init__(self, state: Path, logdir: Path) -> None:
        self.state, self.logdir = state, logdir
        self.pods: dict = {}
        self.pids: dict[str, int] = {}
        if state.exists():
            saved = json.loads(state.read_text())
            self.pods, self.pids = saved["pods"], saved["pids"]
        print(f"DGP pod API at start: pids {self.pids}", file=sys.stderr, flush=True)

    def _save(self) -> None:
        temporary = self.state.with_suffix(".tmp")
        temporary.write_text(json.dumps({"pods": self.pods, "pids": self.pids}))
        os.replace(temporary, self.state)

    def get(self, name):
        pod = copy.deepcopy(self.pods.get(name))
        if pod is not None and not _alive(self.pids.get(name)):
            pod["status"] = {"phase": "Failed"}
        return pod

    def list(self, manager):
        from kvcr.service import node_service

        return [
            self.get(name)
            for name, pod in self.pods.items()
            if pod["metadata"]["labels"].get(node_service._LABEL) == manager
        ]

    def create(self, pod):
        from kvcr.service import node_service

        name = pod["metadata"]["name"]
        if name in self.pods:
            raise node_service.PodAPIError(409, "POST")
        actual = copy.deepcopy(pod)
        actual["metadata"]["uid"] = str(uuid.uuid4())
        actual["status"] = {"phase": "Running", "podIP": "127.0.0.1"}
        actual["spec"]["nodeName"] = "node-a"
        container = actual["spec"]["containers"][0]
        command = [*container["command"], *container["args"]]
        print(f"DGP pod create {name} command {command}", file=sys.stderr, flush=True)
        assert command[:3] == ["python", "-m", "kvcr.service.holder"], command
        with (self.logdir / f"holder-{name}.log").open("ab") as out:
            process = subprocess.Popen(
                [sys.executable, *command[1:]], stdout=out, stderr=subprocess.STDOUT
            )
        self.pods[name] = actual
        self.pids[name] = process.pid
        self._save()
        return copy.deepcopy(actual)

    def delete(self, name, uid):
        self.pods.pop(name, None)
        pid = self.pids.pop(name, None)
        if _alive(pid):
            os.kill(pid, signal.SIGTERM)
        self._save()


def _serve(work: Path, logdir: Path, argv: list[str]) -> None:
    """kvcr-service's main() with the pod API stood in."""
    import kvcr
    from kvcr.service import server

    print(f"DGP kvcr from {kvcr.__file__}", file=sys.stderr, flush=True)
    pods = _Pods(work / "pod-api.json", logdir)
    server.InClusterPodAPI = lambda namespace: pods
    sys.argv = ["kvcr-service", *argv]
    server.main()


def _service_argv(work: Path) -> list[str]:
    return [
        "--socket-path", str(work / "service.sock"),
        "--pool-dir", str(work / "pools"),
        "--guard-count", "1",
        "--pool-sizes-gb", repr(BLOCK / (1 << 30)),  # the stub pool: one block
        "--compatibility-digest", DIGEST,
        "--slot-cap-bytes", str(SLOT_CAP),
        "--holder-image", IMAGE,
        "--slot-root", str(work / "slots"),
        "--manager-id", NAME,
        "--disable-hugepages",
        "--startup-timeout-seconds", "120",
        "--log-level", "DEBUG",  # start_write and hint results are DEBUG
        # Local only: pod env on the cluster, and no pods to identify here.
        "--namespace", "bench",
        "--node-name", "node-a",
        "--advertise-host", "127.0.0.1",
        "--no-require-pod-identity",
    ]  # fmt: skip


# -- source and consumer processes --------------------------------------------


class _KeyAdapter:
    """Test key adapter: BlockKey <-> router hash for the proof's N keys."""

    def __init__(self, count: int) -> None:
        self._hashes = {_key(i): _router_hash(i) for i in range(count)}
        self._keys = {h: k for k, h in self._hashes.items()}

    def encode_to_router(self, key):
        return self._hashes[bytes(key)]

    def decode_from_router(self, router_key):
        return self._keys[router_key]  # KeyError: not_found


def _kvcr(name: str, port: int, framework, count: int, **extra):
    import ctypes

    from kvcr import KVCR, KVCRBindings
    from kvcr.config import KVCRBackendConfigs, KVCRConfig, RemoteFWDramOptions
    from kvcr.runtime.control_channels import ZmqPeerControlChannel
    from kvcr.types import RegionDescriptor

    local = extra.pop("local_dram", None)
    return KVCR(
        KVCRConfig(
            nixl_agent_name=name,
            pool_layouts=[("", BLOCK)],
            nixl_listen_port=0,
            operation_timeout_ms=60000,
            abandon_timeout_ms=120000,
            startup_timeout_seconds=120,
        ),
        KVCRBindings(
            framework_control=ZmqPeerControlChannel("127.0.0.1", port, "127.0.0.1"),
            **extra,
        ),
        KVCRBackendConfigs(
            framework_regions=[
                RegionDescriptor(
                    addr=ctypes.addressof(framework), size=BLOCK, label="", count=count
                )
            ],
            local_dram=local,
            remote_fw_dram=RemoteFWDramOptions(eager_ctrl_connect=False),
        ),
    )


def _refs(name: str, count: int) -> dict:
    from kvcr.types import BlockKey, MemoryRef

    return {
        BlockKey(_key(i)): [MemoryRef(end_point_name=name, label="", element_index=i)]
        for i in range(count)
    }


def _envelope(message: str, action: str, kind: str, payload: dict):
    from kvcr.hints.hint_types import KvHintsEnvelope, _HintAction

    return KvHintsEnvelope("0.1", message, [_HintAction(action, kind, "1.0", payload)])


def _wait_op(kvcr, handle, timeout_s: float) -> dict | None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for done, entries in kvcr.poll_completed():
            if done == handle:
                return dict(entries)
        time.sleep(0.001)
    return None


def _source(port: int, count: int, work: Path) -> int:
    """Deposit ``count`` patterned blocks; on the trigger, send kv.move to the Guard;
    keep polling (a move source is admitted on this thread) until told to stop."""
    import ctypes

    from kvcr.config import LocalDramOptions

    _logging()
    name = "dgp-source"
    staging = ctypes.create_string_buffer(count * BLOCK)
    local = ctypes.create_string_buffer(2 * count * BLOCK)
    for i in range(count):
        ctypes.memmove(ctypes.addressof(staging) + i * BLOCK, _pattern(i), BLOCK)
    kvcr = _kvcr(
        name,
        port,
        staging,
        count,
        key_adapter=_KeyAdapter(count),
        local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))], "UCX"),
    )
    refs = _refs(name, count)
    keys = list(refs)
    started = time.time()
    results = _wait_op(kvcr, kvcr.deposit(refs), 120)
    staged = [
        _sha(ctypes.string_at(ctypes.addressof(staging) + i * BLOCK, BLOCK))
        for i in range(count)
    ]
    statuses = kvcr.query(keys)
    _emit(
        "DEPOSITED",
        {
            "completed": results is not None,
            "success": sum(r.success for r in (results or {}).values()),
            "reasons": sorted({str(r.reason) for r in (results or {}).values()}),
            "resident": sum(s[0].name == "HIT" for s in statuses),
            "sha256": staged,
            "seconds": round(time.time() - started, 3),
        },
    )
    resident = None
    while not (work / "source-stop").exists():
        kvcr.poll_completed()
        trigger = work / "source-move"
        if trigger.exists() and not (work / "source-moved").exists():
            guard = trigger.read_text().strip()
            # kv.move through the public hint API: the source's own control path
            # stamps sender_incarnation and sender_control_endpoint, which the
            # destination's requested() needs; an injected _KeysToFetch would have
            # to forge both. Only the key adapter is test glue.
            kvcr.submit_hint(
                _envelope(
                    "dgp-move-msg",
                    MOVE_ACTION,
                    "kv.move",
                    {
                        "block_hashes": [_router_hash(i) for i in range(count)],
                        "destination_control_endpoint": guard,
                    },
                )
            )
            (work / "source-moved").touch()
            _emit("MOVE_SUBMITTED", {"destination": guard, "wall": time.time()})
        now = sum(s[0].name == "HIT" for s in kvcr.query(keys))
        if now != resident:
            resident = now
            _emit("SOURCE_RESIDENT", {"blocks": now, "wall": time.time()})
        time.sleep(0.002)
    kvcr.close()
    return 0


def _consumer(name: str, port: int, count: int, work: Path, tag: str) -> int:
    """Start, report READY, and on the trigger pull ``count`` blocks from the Guard
    the trigger names into a zeroed buffer of its own (no local DRAM)."""
    import ctypes

    _logging()
    target = ctypes.create_string_buffer(count * BLOCK)
    kvcr = _kvcr(name, port, target, count)
    _emit("READY", {"wall": time.time()})
    trigger = work / f"fetch-{tag}"
    while not trigger.exists():
        kvcr.poll_completed()
        time.sleep(0.01)
    guard = trigger.read_text().strip()
    ctypes.memset(target, 0, len(target))
    request = f"dgp-fetch-{tag}"
    started = time.time()
    kvcr.submit_hint(
        _envelope(
            f"dgp-fetch-msg-{tag}",
            f"dgp-fetch-{tag}",
            "kv.fetch",
            {
                "block_hashes": [_router_hash(i) for i in range(count)],
                "source_control_endpoint": guard,
            },
        ),
        request_id=request,
    )
    refs = _refs(name, count)
    results = _wait_op(kvcr, kvcr.deliver(refs, request_id=request), 120)
    done = time.time()
    entries = [results.get(key) if results else None for key in refs]
    _emit(
        "RESULT",
        {
            "source": guard,
            "completed": results is not None,
            "success": sum(bool(e and e.success) for e in entries),
            "statuses": [
                None if e is None else f"{e.status.name}:{e.reason}" for e in entries
            ],
            "sha256": [
                _sha(ctypes.string_at(ctypes.addressof(target) + i * BLOCK, BLOCK))
                for i in range(count)
            ],
            "started_wall": started,
            "done_wall": done,
        },
    )
    kvcr.close()
    return 0


# -- driver -------------------------------------------------------------------


def _read(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except FileNotFoundError:
        return ""


def _line(path: Path, needle: str) -> str | None:
    return next((x for x in _read(path).splitlines() if needle in x), None)


def _tagged(path: Path, tag: str) -> dict | None:
    found = _line(path, tag + " ")
    return json.loads(found.split(tag + " ", 1)[1]) if found else None


def _wait(what: str, predicate, timeout_s: float, *processes):
    deadline = time.monotonic() + timeout_s
    while True:
        value = predicate()
        if value:
            return value
        for process in processes:
            if process.poll() is not None:
                value = predicate()
                if value:
                    return value
                raise RuntimeError(f"process exited {process.returncode} ({what})")
        if time.monotonic() > deadline:
            raise RuntimeError(f"timed out after {timeout_s} s waiting for {what}")
        time.sleep(0.05)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class _Run:
    """One workdir: the service, its claimants, source and consumers, their logs."""

    def __init__(self, log: Path, work: Path, logdir: Path, timeout_s: float, n: int):
        self.log, self.work, self.logdir = log, work, logdir
        self.timeout_s, self.n = timeout_s, n
        (work / "pools").mkdir(parents=True)
        (work / "slots").mkdir(mode=0o700)
        path = [str(SRC), os.environ.get("PYTHONPATH", "")]
        self.env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(filter(None, path)),
            PYTHONFAULTHANDLER="1",  # a native crash leaves its Python stack
        )
        self.peer_env = dict(self.env, KVCR_LOG_LEVEL="DEBUG")
        self.argv = _service_argv(work)
        self.guard_port = _free_port()
        self.services: list[subprocess.Popen] = []
        self.peers: list[subprocess.Popen] = []
        self.times: dict[str, float] = {}

    def say(self, text: str) -> None:
        _say(self.log, text)

    def mark(self, name: str) -> float:
        self.times[name] = now = time.time()
        return now

    def start_service(self, log_name: str) -> tuple[subprocess.Popen, Path]:
        service_log = self.logdir / log_name
        with service_log.open("wb") as out:
            service = subprocess.Popen(
                [sys.executable, str(SCRIPT), "_serve", str(self.work)]
                + [str(self.logdir), *self.argv],
                stdout=out,
                stderr=subprocess.STDOUT,
                env=self.env,
                start_new_session=True,  # holders join its process group
            )
        self.services.append(service)
        ready = _wait(
            "service ready",
            lambda: _line(service_log, "KVCR service ready"),
            self.timeout_s,
            service,
        )
        self.say(f"service pid {service.pid} ({log_name}): {ready.strip()}")
        return service, service_log

    def claim(self, log_name: str) -> dict:
        """One hold claim by the real claimant CLI; its last JSON step and exit."""
        command = [
            sys.executable, "-m", "kvcr.service.claimant",
            "--socket", str(self.work / "service.sock"),
            "--tenant", NAME, "--lineage", NAME,
            "--guard-index", str(GUARD_INDEX),
            "--total-bytes", str(POOL_BYTES),
            "--minimum-bytes", str(POOL_BYTES),
            "--maximum-bytes", str(POOL_BYTES),
            "--tier-config", f":{BLOCK}",
            "--compatibility-digest", DIGEST,
            "--control-host", "127.0.0.1",
            "--control-port", str(self.guard_port),
            "--mode", "hold",
        ]  # fmt: skip
        started = time.time()
        with (self.logdir / log_name).open("ab") as out:
            out.write(f"--- {_stamp()} {' '.join(command)}\n".encode())
            out.flush()
            try:
                completed = subprocess.run(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=out,
                    env=self.env,
                    timeout=self.timeout_s,
                )
                stdout, code = completed.stdout, completed.returncode
            except subprocess.TimeoutExpired as error:
                stdout, code = error.stdout or b"", "timeout"
            out.write(stdout)
        steps = []
        for text in stdout.decode(errors="replace").splitlines():
            with contextlib.suppress(ValueError):
                steps.append(json.loads(text))
        last = steps[-1] if steps else {}
        return {
            "exit": code,
            "step": last.get("step"),
            "reason": last.get("reason"),
            "message": last.get("message"),
            "slot_name": last.get("slot_name"),
            "started_wall": started,
            "ended_wall": time.time(),
        }

    def promoted(self, service_log: Path, service) -> tuple[int, str, str]:
        found = _wait(
            "guard_promoted",
            lambda: _line(service_log, "KVCR_EVENT guard_promoted"),
            self.timeout_s,
            service,
        )
        match = PROMOTED.search(found)
        if match is None:
            raise RuntimeError(f"unparsed guard_promoted line: {found}")
        return int(match.group(1)), f"tcp://{match.group(2)}", found.strip()

    def peer(self, role: str, *args: str) -> tuple[subprocess.Popen, Path]:
        peer_log = self.logdir / f"{role}.log"
        with peer_log.open("wb") as out:
            process = subprocess.Popen(
                [sys.executable, str(SCRIPT), f"_{role.split('-')[0]}", *args],
                stdout=out,
                stderr=subprocess.STDOUT,
                env=self.peer_env,
            )
        self.peers.append(process)
        return process, peer_log

    def holders(self) -> dict:
        state = self.work / "pod-api.json"
        return json.loads(state.read_text())["pids"] if state.exists() else {}

    def close(self) -> None:
        (self.work / "source-stop").touch()
        time.sleep(0.5)
        for process in self.peers:
            if process.poll() is None:
                process.kill()
            process.wait()
        holders = self.holders()
        for service in self.services:
            if service.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(service.pid, signal.SIGTERM)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    service.wait(15)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(service.pid, signal.SIGKILL)  # holders left in its group
            service.wait()
        for pid in holders.values():
            if _alive(pid):
                os.kill(pid, signal.SIGKILL)
        time.sleep(0.5)
        left = {name: pid for name, pid in holders.items() if _alive(pid)}
        self.say(
            f"teardown: services exited {[s.returncode for s in self.services]}; "
            f"peers killed; holders {holders} killed; still alive: {left or 'none'}"
        )


def _row(step: str, passed: bool, observed, evidence) -> dict:
    name, check = ROWS[step]
    return {
        "step": step,
        "name": name,
        "pass_check": check,
        "pass": bool(passed),
        "observed": observed,
        "evidence": [str(p) for p in evidence]
        if isinstance(evidence, list)
        else str(evidence),
    }


def _hint_results(path: Path, action: str) -> list[dict]:
    found = []
    for text in _read(path).splitlines():
        match = HINT_RESULT.search(text)
        if match and match.group(1) == action:
            found.append(
                {
                    "action_type": match.group(2),
                    "status": match.group(3).lower(),  # HintStatus logs upper case
                    "reason": match.group(4),
                    "failures": match.group(5),
                }
            )
    return found


def _blocks(path: Path, pattern: re.Pattern) -> tuple[int, int]:
    lines = [pattern.search(t) for t in _read(path).splitlines()]
    hits = [int(m.group(1)) for m in lines if m]
    return len(hits), sum(hits)


def _served(path: Path, consumer: str) -> int:
    """Blocks the Guard's log shows it writing to ``consumer`` as a pull source."""
    pattern = re.compile(
        rf"KVCR_EVENT source_transfer_requested .*target={consumer} blocks=(\d+)"
    )
    return _blocks(path, pattern)[1]


def _proof(run: _Run, rows: dict, out: dict) -> None:
    n, work = run.n, run.work
    expected = [_sha(_pattern(i)) for i in range(n)]

    # 1: supervisor + storage claimant; the claimant exits, the Guard promotes.
    run.say(f"service argv: kvcr-service {' '.join(run.argv)}")
    service, service_log = run.start_service("service-before.log")
    run.mark("service_ready_1")
    first = run.claim("claim-1.log")
    run.say(f"[1] hold claim: {first}")
    recovered, guard, line = 0, "", ""
    try:
        recovered, guard, line = run.promoted(service_log, service)
        run.mark("promoted_1")
    except RuntimeError as error:
        line = f"{type(error).__name__}: {error}"
    run.say(f"[1] {line}")
    rows["1"] = _row(
        "1",
        first["step"] == "granted" and bool(guard) and recovered == 0,
        {
            "claim": first,
            "guard_promoted": line,
            "recovered_blocks": recovered if guard else None,
        },
        [service_log, run.logdir / "claim-1.log"],
    )
    if not guard:
        raise RuntimeError("step 1 failed: no promoted Guard; later steps not run")
    out["guard_endpoint"] = guard

    # 2: the source deposits N patterned blocks.
    source_port = _free_port()
    source, source_log = run.peer("source", str(source_port), str(n), str(work))
    deposited = _wait(
        "source deposit",
        lambda: _tagged(source_log, "DEPOSITED"),
        run.timeout_s,
        source,
    )
    run.say(
        f"[2] source deposit: completed {deposited['completed']}, success "
        f"{deposited['success']}/{n}, resident {deposited['resident']}, "
        f"reasons {deposited['reasons']}"
    )
    rows["2"] = _row(
        "2",
        deposited["success"] == n
        and deposited["resident"] == n
        and deposited["sha256"] == expected,
        {
            "success": deposited["success"],
            "resident": deposited["resident"],
            "reasons": deposited["reasons"],
            "sha256_equal_pattern": deposited["sha256"] == expected,
            "sha256": deposited["sha256"],
        },
        source_log,
    )

    # 3: kv.move at the source naming the Guard; the Guard pulls.
    (work / "source-move").write_text(guard)
    run.mark("move_submitted")
    outcome = None
    try:
        outcome = _wait(
            "the Guard's kv.move result",
            lambda: (
                _hint_results(service_log, MOVE_ACTION)
                or [
                    r
                    for r in _hint_results(source_log, MOVE_ACTION)
                    if r["status"] not in ("accepted", "completed")
                ]
            ),
            run.timeout_s,
            source,
        )[0]
    except RuntimeError as error:
        run.say(f"[3] no kv.move outcome: {error}")
    time.sleep(2)  # let the source apply _WriteAccepted before reading residency
    run.mark("move_outcome")
    writes, write_blocks = _blocks(source_log, SOURCE_WRITE)
    pulls, pull_blocks = _blocks(service_log, TARGET_PULL)
    resident = [
        json.loads(t.split("SOURCE_RESIDENT ", 1)[1])["blocks"]
        for t in _read(source_log).splitlines()
        if "SOURCE_RESIDENT " in t
    ]
    guard_results = _hint_results(service_log, MOVE_ACTION)
    if outcome is None:
        branch = "no kv.move outcome at the Guard or the source"
    elif not guard_results:
        branch = f"source refused the hint: {outcome['reason']}"
    elif outcome["status"] != "completed" and not write_blocks:
        branch = f"Guard refused or failed before start_write: {outcome['reason']}"
    elif outcome["status"] != "completed":
        branch = "start_write sent but the pull failed"
    elif write_blocks < n:
        branch = f"fewer than N blocks: {write_blocks}"
    else:
        branch = None
    observed = {
        "guard_hint_result": guard_results,
        "source_hint_result": _hint_results(source_log, MOVE_ACTION),
        "source_start_write_events": writes,
        "source_start_write_blocks": write_blocks,
        "guard_target_pull_events": pulls,
        "guard_target_pull_blocks": pull_blocks,
        "source_resident_history": resident,
        "outcome_branch": branch,
    }
    run.say(f"[3] {observed}")
    rows["3"] = _row("3", branch is None, observed, [service_log, source_log])

    # 4: a consumer pulls the N blocks from the Guard.
    consumer, consumer_log = run.peer(
        "consumer-1", "dgp-consumer-1", str(_free_port()), str(n), str(work), "1"
    )
    _wait(
        "consumer-1 ready",
        lambda: _tagged(consumer_log, "READY"),
        run.timeout_s,
        consumer,
    )
    (work / "fetch-1").write_text(guard)
    fetched = _wait(
        "consumer-1 result",
        lambda: _tagged(consumer_log, "RESULT"),
        run.timeout_s,
        consumer,
    )
    equal = [a == b for a, b in zip(fetched["sha256"], expected, strict=True)]
    run.say(
        f"[4] consumer-1: success {fetched['success']}/{n}, sha256 equal "
        f"{sum(equal)}/{n}, statuses {sorted(set(map(str, fetched['statuses'])))}"
    )
    rows["4"] = _row(
        "4",
        fetched["success"] == n and all(equal),
        {
            "success": fetched["success"],
            "sha256_equal": sum(equal),
            "statuses": sorted(set(map(str, fetched["statuses"]))),
            "guard_log_served_blocks": _served(service_log, "dgp-consumer-1"),
            "after_step3_pass": rows["3"]["pass"],
        },
        [consumer_log, service_log],
    )

    # 5: SIGKILL the supervisor, restart it, re-claim, recover, pull again.
    consumer2, consumer2_log = run.peer(
        "consumer-2", "dgp-consumer-2", str(_free_port()), str(n), str(work), "2"
    )
    _wait(
        "consumer-2 ready",
        lambda: _tagged(consumer2_log, "READY"),
        run.timeout_s,
        consumer2,
    )
    holders = run.holders()
    run.say(f"[5] before kill: holder pids {holders}")
    killed = run.mark("kill")
    os.kill(service.pid, signal.SIGKILL)
    service.wait()
    run.say(
        f"[5] SIGKILL supervisor pid {service.pid}: exited {service.returncode}; "
        f"holders alive {[_alive(p) for p in holders.values()]}"
    )
    service2, service2_log = run.start_service("service-after.log")
    run.mark("service_ready_2")
    attempts = []
    window = time.time()
    while True:
        attempt = run.claim("claim-2.log")
        attempts.append(attempt)
        run.say(f"[5a] re-claim attempt {len(attempts)}: {attempt}")
        if attempt["step"] == "granted":
            break
        if attempt["reason"] != "slot_held" or time.time() - window > RECLAIM_WINDOW_S:
            break
        time.sleep(0.5)
    held = [a for a in attempts if a["reason"] == "slot_held"]
    granted = attempts[-1]["step"] == "granted"
    if granted:
        run.mark("reclaim_granted")
    slot_held_wait_s = (
        round(attempts[-1]["ended_wall"] - attempts[0]["started_wall"], 3)
        if held
        else 0.0
    )
    out["slot_held_wait_s"] = slot_held_wait_s
    rows["5a"] = _row(
        "5a",
        granted,
        {
            "slot_held_replies": len(held),
            "slot_held_wait_s": slot_held_wait_s,
            "granted": granted,
            "attempts": len(attempts),
            "last": attempts[-1],
            "outcome_branch": None if granted else "re-claim refused",
        },
        run.logdir / "claim-2.log",
    )
    recovered2, guard2, line2 = None, "", ""
    if granted:
        try:
            recovered2, guard2, line2 = run.promoted(service2_log, service2)
            run.mark("promoted_2")
        except RuntimeError as error:
            line2 = f"{type(error).__name__}: {error}"
    run.say(f"[5] after restart: {line2 or 'not promoted (no re-claim)'}")
    fetched2 = None
    if guard2:
        (work / "fetch-2").write_text(guard2)
        fetched2 = _wait(
            "consumer-2 result",
            lambda: _tagged(consumer2_log, "RESULT"),
            run.timeout_s,
            consumer2,
        )
    equal2 = (
        [a == b for a, b in zip(fetched2["sha256"], expected, strict=True)]
        if fetched2
        else []
    )
    served = bool(fetched2) and fetched2["success"] == n and all(equal2)
    kill_to_serve_s = round(fetched2["done_wall"] - killed, 3) if served else None
    out["kill_to_serve_s"] = kill_to_serve_s
    branch5 = None
    if not granted:
        branch5 = "re-claim refused"
    elif recovered2 is not None and recovered2 != n:
        branch5 = f"recovered_blocks={recovered2} != N={n}"
    rows["5"] = _row(
        "5",
        recovered2 == n and served,
        {
            "guard_promoted": line2,
            "recovered_blocks": recovered2,
            "consumer_success": fetched2["success"] if fetched2 else None,
            "consumer_sha256_equal": sum(equal2) if fetched2 else None,
            "guard_log_served_blocks": _served(service2_log, "dgp-consumer-2"),
            "consumer_statuses": sorted(set(map(str, fetched2["statuses"])))
            if fetched2
            else None,
            "outcome_branch": branch5,
        },
        [service2_log, run.logdir / "claim-2.log", consumer2_log],
    )
    rows["5b"] = _row(
        "5b",
        served,
        {
            "kill_to_serve_s": kill_to_serve_s,
            "kill_to_service_ready_s": round(run.times["service_ready_2"] - killed, 3),
            "kill_to_reclaim_granted_s": round(run.times["reclaim_granted"] - killed, 3)
            if granted
            else None,
            "kill_to_promoted_s": round(run.times["promoted_2"] - killed, 3)
            if "promoted_2" in run.times
            else None,
        },
        consumer2_log,
    )


def main() -> int:
    if sys.argv[1:2] == ["_serve"]:
        _serve(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
        return 0
    if sys.argv[1:2] == ["_source"]:
        port, count, work = sys.argv[2:5]
        return _source(int(port), int(count), Path(work))
    if sys.argv[1:2] == ["_consumer"]:
        name, port, count, work, tag = sys.argv[2:7]
        return _consumer(name, int(port), int(count), Path(work), tag)
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--workdir", type=Path, required=True, help="must not exist")
    parser.add_argument("--logdir", type=Path, required=True, help="logs, created")
    parser.add_argument("--blocks", type=int, default=16, help="N")
    parser.add_argument("--timeout-s", type=float, default=180, help="per wait")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Linux only: memfd, pidfd and /proc")
    if not 0 < args.blocks * BLOCK <= POOL_BYTES // 2:
        parser.error("--blocks must fit in half the hold pool")
    args.workdir.mkdir(parents=True)
    args.logdir.mkdir(parents=True, exist_ok=True)
    log = args.logdir / "driver.log"
    sys.path.insert(0, str(SRC))
    _say(
        log,
        f"dram guard proof: N={args.blocks} block={BLOCK} pool={POOL_BYTES} "
        f"workdir {args.workdir}, python {sys.executable}, "
        f"UCX_TLS={os.environ.get('UCX_TLS')!r}",
    )
    run = _Run(log, args.workdir, args.logdir, args.timeout_s, args.blocks)
    rows: dict[str, dict] = {}
    out: dict = {"kill_to_serve_s": None, "slot_held_wait_s": None}
    error = None
    try:
        _proof(run, rows, out)
    except Exception as failure:  # noqa: BLE001 - recorded, then cleaned up
        error = f"{type(failure).__name__}: {failure}"
        run.say(f"driver stopped: {error}")
    finally:
        run.close()
        for step in ROWS:
            rows.setdefault(
                step, _row(step, False, f"not run ({error or 'skipped'})", "")
            )
        report = {
            "n_blocks": args.blocks,
            "block_bytes": BLOCK,
            "pool_bytes": POOL_BYTES,
            "rows": [rows[step] for step in ROWS],
            "kill_to_serve_s": out["kill_to_serve_s"],
            "slot_held_wait_s": out["slot_held_wait_s"],
            "guard_endpoint": out.get("guard_endpoint"),
            "times_wall": run.times,
            "driver_error": error,
            "image": IMAGE,
        }
        result = args.logdir / "dram-guard-proof.json"
        result.write_text(json.dumps(report, indent=2) + "\n")
    summary = " ".join(
        f"{step}={'PASS' if rows[step]['pass'] else 'FAIL'}" for step in ROWS
    )
    _say(
        log,
        f"DRAM_GUARD_PROOF {summary} kill_to_serve_s={out['kill_to_serve_s']} "
        f"slot_held_wait_s={out['slot_held_wait_s']} json={result}",
    )
    return 0 if all(r["pass"] for r in rows.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
