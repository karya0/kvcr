# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Dynamo's router and its Workers in one process, for test_guard_prefix_life.py.

Runs under a Python that has Dynamo's binding, and needs nothing else, KVCR included.
Reads one JSON command per line from stdin: the name of a `_Dynamo` method and its
arguments. Answers each with one JSON line on stdout: a result or an error.

The router reads the KVCR Guard's address from DYN_ROUTER_KVCR_GUARD_ADDRESS. The
Workers only take requests: the test itself publishes their engines' KV events.
"""

import asyncio
import json
import os
import sys

from dynamo.llm import (
    KvRouter,
    KvRouterConfig,
    KvStateAgentHost,
    KvStateAttachmentOwner,
    ModelInput,
    ModelRuntimeConfig,
    ModelType,
    WorkerType,
    register_model,
)
from dynamo.runtime import DistributedRuntime

MODEL = "model"
WORKERS = "test.workers.generate"
DOMAIN = f"{'01' * 16}:{'02' * 16}"


def _runtime():
    # Each has its own connection ID, which is what tells Workers apart.
    loop = asyncio.get_running_loop()
    return DistributedRuntime(
        loop, "file", "tcp", event_plane="zmq", response_plane="tcp"
    )


class _Dynamo:
    def __init__(self, block_size, policy):
        self.block_size, self.policy = block_size, policy
        self.workers = {}
        self.hints = []
        self.router = None

    async def start(self):
        endpoint = _runtime().endpoint("test.kv_state_agent.control")
        self.agent = KvStateAgentHost(endpoint)
        await self.agent.start()

    async def _serve(self, request, context):
        self.hints.append(request.get("kv_hint"))
        yield {"token_ids": [0], "finish_reason": "stop"}

    async def add_worker(self, name, events):
        """Start a Worker whose engine publishes KV events at the address `events`."""
        runtime = _runtime()
        endpoint = runtime.endpoint(WORKERS)
        worker_id = endpoint.connection_id()
        # It offers no hint source, so a hint can only name the Guard.
        attachment = KvStateAttachmentOwner(
            endpoint,
            worker_id,
            [
                {
                    "cache_owner_id": f"{DOMAIN}/{0:016x}/{worker_id:032x}",
                    "global_dp_rank": 0,
                    "kv_state_endpoint": WORKERS.replace(".", "/"),
                    "indexer_domain_id": DOMAIN,
                    "kv_block_size": self.block_size,
                    "raw_zmq_endpoint": events,
                    "process_local_inventory": True,
                }
            ],
        )
        await attachment.start()
        config = ModelRuntimeConfig()
        config.kv_state_endpoint = WORKERS.replace(".", "/")
        config.kv_event_source_mode = "state_agent_v2"
        config.set_engine_specific("router_hint", json.dumps(True))
        config.set_engine_specific("router_hint_worker_type", json.dumps("aggregated"))
        await register_model(
            ModelInput.Tokens,
            ModelType.Chat,
            endpoint,
            MODEL,
            kv_cache_block_size=self.block_size,
            runtime_config=config,
            worker_type=WorkerType.Aggregated,
            skip_model_assets=True,
        )
        serving = asyncio.ensure_future(endpoint.serve_endpoint(self._serve))
        self.workers[name] = (worker_id, runtime, attachment, serving)
        if self.router is None:
            # Blocks until it has found a Worker.
            self.router = await asyncio.to_thread(
                KvRouter,
                _runtime().endpoint(WORKERS),
                self.block_size,
                KvRouterConfig(router_policy_config=self.policy),
            )
        while True:  # Until prompts can reach it. The test limits the time.
            try:
                await self.hint(name, [0])
                return
            except Exception:  # noqa: BLE001
                await asyncio.sleep(0.02)

    async def remove_worker(self, name):
        _, runtime, attachment, serving = self.workers.pop(name)
        await attachment.close()
        runtime.shutdown()
        await serving

    async def choose(self, tokens):
        """The Worker that a prompt goes to; None if that one has been removed."""
        chosen, _, _ = await self.router.best_worker(tokens)
        names = {worker[0]: name for name, worker in self.workers.items()}
        return names.get(chosen)

    async def hint(self, name, tokens):
        """The hint that a Worker gets with a prompt, or None."""
        self.hints.clear()
        worker_id = self.workers[name][0]
        async for _ in await self.router.generate(tokens, MODEL, worker_id=worker_id):
            pass
        [hint] = self.hints
        return hint


async def main():
    # Native code may write to stdout.
    answers = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    dynamo = _Dynamo(int(sys.argv[1]), sys.argv[2])
    await dynamo.start()
    while line := await asyncio.to_thread(sys.stdin.readline):
        method, arguments = json.loads(line)
        try:
            answer = {"result": await getattr(dynamo, method)(*arguments)}
        except Exception as error:  # noqa: BLE001 - the test raises it
            answer = {"error": f"{type(error).__name__}: {error}"}
        print(json.dumps(answer), file=answers)
    os._exit(0)  # Its runtimes have nothing left to save.


if __name__ == "__main__":
    asyncio.run(main())
