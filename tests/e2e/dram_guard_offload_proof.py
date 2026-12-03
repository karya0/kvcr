# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Option C proof: a worker offloads local DRAM to a promoted DRAM Guard.

Linux only, no GPU, no cluster, real NIXL. From the repo root:

    PYTHONPATH=src python tests/e2e/dram_guard_offload_proof.py \\
        --workdir /dev/shm/<new> --logdir <new>

Reuses dram_guard_proof.py (same directory) for the service, the claim stub,
promotion and the consumer; run docker with --shm-size=1g as that file says.

Rows:
  S1  Guard up. A worker with offload on deposits 2x its pool, one block at a
      time. Pass: every deposit completes; the worker moved >= 1 block; the
      worker's moved count equals the blocks the Guard pulled; a consumer
      fetching every hash from the Guard gets exactly the moved blocks, each
      with sha256 equal to the staged pattern; every moved block is gone from
      the worker and published as removed (the source drops after
      write_accepted); the worker's resident count falls at least once.
  S2  Guard unreachable (an endpoint nothing listens on), same load, against an
      offload-off control. Pass: all deposits complete in both; deposit P90 at
      most max(1.2x control P90, control P90 + 5 ms); removed (DROP) counts
      equal; nothing moved; >= 1 expired batch and consecutive expiries at
      least the backoff apart.
  S3  Slow Guard: the service is SIGSTOPped while the worker fills, then
      continued. Pass: offload_in_flight sampled at every poll never exceeds N
      and reaches >= 1; every offload batch and every Guard pull is <= N
      blocks; the Guard pulled at least the blocks the worker counts moved.

Test-only glue: the key adapter, and a wrapper on the offload target's poll that
records which keys moved (the offloader keeps only a count).
"""

import argparse
import ctypes
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import dram_guard_proof as base

SCRIPT = Path(__file__).resolve()
BLOCK = base.BLOCK
SLOTS = 16  # the worker's local DRAM pool, in blocks
COUNT = 2 * SLOTS  # deposits per worker: 2x its pool
WATERMARK = 50  # percent
MAX_IN_FLIGHT = 4
BACKOFF_MS = 2000
PACE_S = 0.05  # polling between deposits, so offload can run
STALL_S = 3.0  # S3: how long the Guard is stopped

ROWS = {
    "S1": "Guard up: moved blocks land intact and leave the worker",
    "S2": "Guard unreachable: no deposit stall, same drops, bounded expiry",
    "S3": "slow Guard: in-flight never exceeds offload_max_in_flight",
}
STARTED = re.compile(r"KVCR_EVENT offload_started .*blocks=(\d+)")
SETTLED = re.compile(r"^(\S+ \S+) .*KVCR_EVENT offload_settled .*expired=(\d+)")


class _Stats:
    """Keeps the last gauge values; KVCR's other telemetry is ignored."""

    def __init__(self) -> None:
        self.gauges: dict[str, float] = {}

    def increase_counter(self, name, value, labelvalues=()) -> None:
        pass

    def set_gauge(self, name, value, labelvalues=()) -> None:
        if labelvalues:
            self.gauges[labelvalues[0]] = value

    def observe_histogram(self, name, value, labelvalues=()) -> None:
        pass

    def reduce(self) -> dict:
        return {}

    def is_empty(self) -> bool:
        return True


class _Adapter:
    def __init__(self, indices) -> None:
        self._hashes = {base._key(i): base._router_hash(i) for i in indices}
        self._keys = {h: k for k, h in self._hashes.items()}

    def encode_to_router(self, key):
        return self._hashes[bytes(key)]

    def decode_from_router(self, router_key):
        return self._keys[router_key]


def _worker(argv: list[str]) -> int:
    """Deposit COUNT patterned blocks one at a time, then settle and report."""
    port, guard, mode, offset, work, tag, settle_s, timeouts = argv
    from kvcr import KVCR, KVCRBindings
    from kvcr.config import (
        KVCRBackendConfigs,
        KVCRConfig,
        LocalDramOptions,
        RemoteFWDramOptions,
        RemoteOffloadOptions,
    )
    from kvcr.runtime.control_channels import ZmqPeerControlChannel
    from kvcr.types import BlockKey, MemoryRef, RegionDescriptor

    base._logging()
    name = f"dgo-{tag}"
    indices = range(int(offset), int(offset) + COUNT)
    staging = ctypes.create_string_buffer(COUNT * BLOCK)
    for j, i in enumerate(indices):
        ctypes.memmove(ctypes.addressof(staging) + j * BLOCK, base._pattern(i), BLOCK)
    local = ctypes.create_string_buffer(SLOTS * BLOCK)
    stats, removed = _Stats(), set()

    def sink(event) -> None:
        if event.removed:
            removed.update(bytes(key) for key in event.keys)

    offload = mode != "off"
    operation_ms, abandon_ms = map(int, timeouts.split(":"))
    kvcr = KVCR(
        KVCRConfig(
            nixl_agent_name=name,
            pool_layouts=[("", BLOCK)],
            nixl_listen_port=0,
            operation_timeout_ms=operation_ms,
            abandon_timeout_ms=abandon_ms,
            startup_timeout_seconds=120,
            enable_telemetry=True,
            offload_low_watermark_percent=WATERMARK if offload else 0,
            offload_max_in_flight=MAX_IN_FLIGHT,
            offload_backoff_ms=BACKOFF_MS,
        ),
        KVCRBindings(
            framework_control=ZmqPeerControlChannel(
                "127.0.0.1", int(port), "127.0.0.1"
            ),
            key_adapter=_Adapter(indices),
            inventory_sink=sink,
            stats_factory=lambda: stats,
        ),
        KVCRBackendConfigs(
            framework_regions=[
                RegionDescriptor(
                    addr=ctypes.addressof(staging), size=BLOCK, label="", count=COUNT
                )
            ],
            local_dram=LocalDramOptions(
                [("", ctypes.addressof(local), len(local))], "UCX"
            ),
            remote_fw_dram=RemoteFWDramOptions(eager_ctrl_connect=False),
            remote_offload=RemoteOffloadOptions(guard) if offload else None,
        ),
    )
    moved: list[bytes] = []
    offloader = kvcr._core._offloader
    if offloader is not None:  # test glue: record which keys moved
        target = offloader._target
        real_poll = target.poll

        def poll():
            outcomes = list(real_poll())
            moved.extend(bytes(key) for key, success in outcomes if success)
            return outcomes

        target.poll = poll
    keys = [BlockKey(base._key(i)) for i in indices]
    peak, samples = 0, 0

    def poll_once() -> list:
        nonlocal peak, samples
        done = list(kvcr.poll_completed())
        kvcr.get_stats()
        peak = max(peak, stats.gauges.get("offload_in_flight", 0))
        samples += 1
        return done

    def resident() -> list[bool]:
        return [status[0].name == "HIT" for status in kvcr.query(keys)]

    base._emit("READY", {"wall": time.time()})
    while not (Path(work) / f"go-{tag}").exists():
        poll_once()
        time.sleep(0.01)
    latencies, succeeded, history = [], 0, []
    for j, key in enumerate(keys):
        started = time.monotonic()
        handle = kvcr.deposit(
            {key: [MemoryRef(end_point_name=name, label="", element_index=j)]}
        )
        result = None
        while result is None and time.monotonic() - started < 60:
            for done, entries in poll_once():
                if done == handle:
                    result = entries[key]
            time.sleep(0.0005)
        latencies.append(time.monotonic() - started)
        succeeded += bool(result is not None and result.success)
        pace = time.monotonic() + PACE_S
        while time.monotonic() < pace:
            poll_once()
            time.sleep(0.001)
        history.append(sum(resident()))
    settle = time.monotonic() + float(settle_s)
    while time.monotonic() < settle:
        poll_once()
        # "on" stops once nothing is in flight; "down" waits out settle_s.
        if mode == "on" and not offloader.in_flight:
            break
        time.sleep(0.002)
    position = {bytes(key): i for key, i in zip(keys, indices, strict=True)}
    final = resident()
    base._emit(
        "RESULT",
        {
            "deposited": succeeded,
            "latencies_s": latencies,
            "peak_in_flight": peak,
            "samples": samples,
            "moved_gauge": stats.gauges.get("offload_moved", 0),
            "moved": sorted(position[key] for key in moved),
            "removed": sorted(position[key] for key in removed),
            "resident_end": [i for i, held in zip(indices, final) if held],
            "resident_history": history,
            "in_flight_end": offloader.in_flight if offloader is not None else 0,
        },
    )
    kvcr.close()
    return 0


# -- driver -------------------------------------------------------------------


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[round(fraction * (len(ordered) - 1))]


def _run_worker(run, tag, guard, mode, offset, settle_s, timeouts, during=None):
    log = run.logdir / f"worker-{tag}.log"
    args = [str(base._free_port()), guard, mode, str(offset), str(run.work), tag]
    with log.open("wb") as out:
        process = subprocess.Popen(
            [sys.executable, str(SCRIPT), "_worker", *args, str(settle_s), timeouts],
            stdout=out,
            stderr=subprocess.STDOUT,
            env=run.peer_env,
        )
    run.peers.append(process)
    base._wait(
        f"{tag} ready", lambda: base._tagged(log, "READY"), run.timeout_s, process
    )
    if during is not None:
        during()
    (run.work / f"go-{tag}").touch()
    result = base._wait(
        f"{tag} result", lambda: base._tagged(log, "RESULT"), run.timeout_s, process
    )
    process.wait(run.timeout_s)
    return result, log


def _expiries(log: Path) -> list[float]:
    times = []
    for text in base._read(log).splitlines():
        match = SETTLED.search(text)
        if match and int(match.group(2)):
            stamp = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S,%f")
            times.append(stamp.timestamp())
    return times


def _row(step, passed, observed, evidence) -> dict:
    return {
        "step": step,
        "name": ROWS[step],
        "pass": bool(passed),
        "observed": observed,
        "evidence": [str(path) for path in evidence],
    }


def _proof(run, rows: dict, out: dict) -> None:
    service, service_log = run.start_service("service.log")
    claim = run.claim("claim.log")
    recovered, guard, line = run.promoted(service_log, service)
    run.say(f"claim {claim}; {line}")
    if recovered:
        raise RuntimeError(f"Guard recovered {recovered} blocks; expected 0")
    out["guard_endpoint"] = guard
    expected = [base._sha(base._pattern(i)) for i in range(COUNT)]

    # S1: Guard up.
    s1, s1_log = _run_worker(run, "s1", guard, "on", 0, 30, "2000:8000")
    _, pulled = base._blocks(service_log, base.TARGET_PULL)
    consumer, consumer_log = run.peer(
        "consumer-1", "dgo-consumer-1", str(base._free_port()), str(COUNT),
        str(run.work), "1",
    )  # fmt: skip
    base._wait(
        "consumer ready",
        lambda: base._tagged(consumer_log, "READY"),
        run.timeout_s,
        consumer,
    )
    (run.work / "fetch-1").write_text(guard)
    fetched = base._wait(
        "consumer result",
        lambda: base._tagged(consumer_log, "RESULT"),
        run.timeout_s,
        consumer,
    )
    held = [
        i
        for i, status in enumerate(fetched["statuses"])
        if str(status).startswith("SUCCESS")
    ]
    intact = all(fetched["sha256"][i] == expected[i] for i in held)
    moved = s1["moved"]
    history = s1["resident_history"]
    observed = {
        "deposited": s1["deposited"],
        "moved": len(moved),
        "moved_gauge": s1["moved_gauge"],
        "guard_pulled_blocks": pulled,
        "guard_held": len(held),
        "held_equals_moved": sorted(held) == moved,
        "held_sha256_equal_pattern": intact,
        "moved_removed": set(moved) <= set(s1["removed"]),
        "moved_still_resident": sorted(set(moved) & set(s1["resident_end"])),
        "resident_history": history,
    }
    rows["S1"] = _row(
        "S1",
        s1["deposited"] == COUNT
        and moved
        and len(moved) == s1["moved_gauge"] == pulled
        and observed["held_equals_moved"]
        and intact
        and observed["moved_removed"]
        and not observed["moved_still_resident"]
        and any(after < before for before, after in zip(history, history[1:])),
        observed,
        [s1_log, consumer_log, service_log],
    )
    run.say(f"[S1] {observed}")

    # S3: slow Guard (before S2, while the Guard is the only remote).
    pulls_before = len(base._read(service_log).splitlines())
    holder: dict = {}

    def stop_guard() -> None:
        os.killpg(service.pid, signal.SIGSTOP)
        holder["stopped"] = time.monotonic()

    def run_s3() -> None:
        holder["s3"] = _run_worker(
            run, "s3", guard, "on", 1000, 30, "2000:8000", during=stop_guard
        )

    thread = threading.Thread(target=run_s3)
    thread.start()
    try:
        base._wait(
            "guard stopped",
            lambda: "stopped" in holder or not thread.is_alive(),
            run.timeout_s,
        )
        time.sleep(STALL_S)
    finally:
        os.killpg(service.pid, signal.SIGCONT)  # harmless if never stopped
    thread.join()
    if "s3" not in holder:
        raise RuntimeError("S3 worker did not report")
    s3, s3_log = holder["s3"]
    batches = [
        int(m.group(1))
        for m in map(STARTED.search, base._read(s3_log).splitlines())
        if m
    ]
    guard_lines = base._read(service_log).splitlines()[pulls_before:]
    pulls = [int(m.group(1)) for m in map(base.TARGET_PULL.search, guard_lines) if m]
    observed = {
        "peak_in_flight": s3["peak_in_flight"],
        "samples": s3["samples"],
        "offload_batches": batches,
        "guard_pulls": pulls,
        "moved": len(s3["moved"]),
        "deposited": s3["deposited"],
    }
    rows["S3"] = _row(
        "S3",
        s3["samples"] > 0
        and 1 <= s3["peak_in_flight"] <= MAX_IN_FLIGHT
        and batches
        and max(batches) <= MAX_IN_FLIGHT
        and all(blocks <= MAX_IN_FLIGHT for blocks in pulls)
        and sum(pulls) >= len(s3["moved"]),
        observed,
        [s3_log, service_log],
    )
    run.say(f"[S3] {observed}")

    # S2: unreachable Guard against an offload-off control.
    dead = f"tcp://127.0.0.1:{base._free_port()}"
    off, off_log = _run_worker(run, "s2-off", dead, "off", 2000, 0, "1000:2000")
    down, down_log = _run_worker(run, "s2-down", dead, "down", 3000, 20, "1000:2000")
    expiries = _expiries(down_log)
    gaps = [b - a for a, b in zip(expiries, expiries[1:])]
    p90_off = _percentile(off["latencies_s"], 0.9)
    observed = {
        "deposited": [off["deposited"], down["deposited"]],
        "p50_s": [_percentile(r["latencies_s"], 0.5) for r in (off, down)],
        "p90_s": [p90_off, _percentile(down["latencies_s"], 0.9)],
        "removed": [len(off["removed"]), len(down["removed"])],
        "moved": len(down["moved"]),
        "expiries": len(expiries),
        "expiry_gaps_s": gaps,
    }
    rows["S2"] = _row(
        "S2",
        off["deposited"] == down["deposited"] == COUNT
        and observed["p90_s"][1] <= max(1.2 * p90_off, p90_off + 0.005)
        and observed["removed"][0] == observed["removed"][1]
        and not down["moved"]
        and expiries
        and all(gap >= BACKOFF_MS / 1000 for gap in gaps),
        observed,
        [off_log, down_log],
    )
    run.say(f"[S2] {observed}")


def main() -> int:
    if sys.argv[1:2] == ["_worker"]:
        return _worker(sys.argv[2:])
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--workdir", type=Path, required=True, help="must not exist")
    parser.add_argument("--logdir", type=Path, required=True, help="logs, created")
    parser.add_argument("--timeout-s", type=float, default=180, help="per wait")
    parser.add_argument("--source-commit", help="source HEAD if git is unavailable")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Linux only: memfd, pidfd and /proc")
    args.workdir.mkdir(parents=True)
    args.logdir.mkdir(parents=True, exist_ok=True)
    log = args.logdir / "driver.log"
    sys.path.insert(0, str(base.SRC))
    commit = base._source_commit(args.source_commit)
    base._say(log, f"dram guard offload proof: source {commit}, workdir {args.workdir}")
    run = base._Run(log, args.workdir, args.logdir, args.timeout_s, COUNT)
    rows: dict[str, dict] = {}
    out: dict = {}
    error = None

    def _terminate(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, _terminate)
    signal.signal(signal.SIGINT, _terminate)
    try:
        _proof(run, rows, out)
    except (Exception, KeyboardInterrupt) as failure:  # noqa: BLE001 - recorded
        error = f"{type(failure).__name__}: {failure}"
        run.say(f"driver stopped: {error}")
    finally:
        run.close()
        for step in ROWS:
            rows.setdefault(step, _row(step, False, f"not run ({error})", []))
        statuses = {step: "PASS" if rows[step]["pass"] else "FAIL" for step in ROWS}
        result = args.logdir / "dram-guard-offload-proof.json"
        result.write_text(
            json.dumps(
                {
                    "source_commit": commit,
                    "slots": SLOTS,
                    "count": COUNT,
                    "watermark_percent": WATERMARK,
                    "max_in_flight": MAX_IN_FLIGHT,
                    "backoff_ms": BACKOFF_MS,
                    "rows": [rows[step] for step in ROWS],
                    "statuses": statuses,
                    "guard_endpoint": out.get("guard_endpoint"),
                    "driver_error": error,
                },
                indent=2,
            )
            + "\n"
        )
    summary = " ".join(f"{step}={status}" for step, status in statuses.items())
    base._say(log, f"DRAM_GUARD_OFFLOAD_PROOF {summary} json={result}")
    return 0 if all(status == "PASS" for status in statuses.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
