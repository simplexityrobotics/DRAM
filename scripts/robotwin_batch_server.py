"""Optional microbatch transport for RoboTwin; reuses XPolicyLab wire/retry code."""

import asyncio
import logging
import math
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path


@dataclass
class BatchOptions:
    enabled: bool = False
    max_size: int = 4
    wait_ms: float = 5.0
    max_sessions: int = 64

    def validate(self):
        if self.max_size < 1 or self.max_sessions < self.max_size:
            raise ValueError("Require 1 <= batch.max_size <= batch.max_sessions")
        if not math.isfinite(self.wait_ms) or not 0 <= self.wait_ms <= 1000:
            raise ValueError("batch.wait_ms must be between 0 and 1000")


@dataclass
class Request:
    method: str
    session_id: str
    trial_id: str | None
    payload: object = None
    future: object = None


class Microbatcher:
    """One GPU executor, independent session queues, bounded batching delay."""

    def __init__(self, adapter, options):
        options.validate()
        self.adapter, self.options = adapter, options
        self.queue = asyncio.Queue()
        self.backlog = deque()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="robotwin-inference")
        self.task = None

    async def submit(self, request):
        if self.task is None:
            self.task = asyncio.create_task(self._run())
        request.future = asyncio.get_running_loop().create_future()
        await self.queue.put(request)
        return await asyncio.shield(request.future)

    async def _run(self):
        loop = asyncio.get_running_loop()
        while True:
            first = self.backlog.popleft() if self.backlog else await self.queue.get()
            if first is None:
                return
            batch = [first]
            if first.method in {"update_obs", "get_action"}:
                # Requests from one session are serialized before entering this
                # queue; picking peers by method cannot reorder that session.
                remaining = deque()
                while self.backlog:
                    item = self.backlog.popleft()
                    if (
                        item is not None
                        and item.method == first.method
                        and len(batch) < self.options.max_size
                    ):
                        batch.append(item)
                    else:
                        remaining.append(item)
                self.backlog = remaining
                deadline = loop.time() + self.options.wait_ms / 1000
                while len(batch) < self.options.max_size:
                    try:
                        item = self.queue.get_nowait()
                    except asyncio.QueueEmpty:
                        delay = deadline - loop.time()
                        if delay <= 0:
                            break
                        try:
                            item = await asyncio.wait_for(self.queue.get(), delay)
                        except TimeoutError:
                            break
                    if item is None:
                        self.backlog.append(item)
                        break
                    if item.method == first.method:
                        batch.append(item)
                    else:
                        self.backlog.append(item)
            try:
                results = await loop.run_in_executor(self.executor, self.adapter.execute, first.method, batch)
                if len(results) != len(batch):
                    raise RuntimeError("Batch adapter returned wrong result count")
            except Exception as exc:
                logging.exception("[batch] %s failed for %d environments", first.method, len(batch))
                for request in batch:
                    if not request.future.done():
                        request.future.set_exception(exc)
            else:
                for request, result in zip(batch, results, strict=True):
                    if not request.future.done():
                        request.future.set_result(result)

    async def close(self):
        if self.task is not None:
            await self.queue.put(None)
            await self.task
        self.executor.shutdown(wait=True)


def create_server(adapter, network_config, options):
    # XPolicyLab paths are configured by serve() before this import. Its
    # exactly-once replay cache remains authoritative for reconnect retries.
    from client_server.ws.model_server import PolicyServer
    from client_server.ws.protocol.messages import MessageType
    from XPolicyLab.utils.process_data import decode_obs_images

    class BatchedPolicyServer(PolicyServer):
        def __init__(self):
            super().__init__(adapter, network_config)
            self.batcher = Microbatcher(adapter, options)
            self.session_locks = {}

        async def _dispatch_frame(self, frame):
            if frame.message_type == MessageType.CLOSE:
                lock = self.session_locks.setdefault(frame.evaluation_id, asyncio.Lock())
                async with lock:
                    await self.batcher.submit(Request("release", frame.evaluation_id, frame.trial_id))
                return None
            if frame.message_type in {MessageType.HELLO, MessageType.HEARTBEAT}:
                response = await super()._dispatch_frame(frame)
                if frame.message_type == MessageType.HELLO:
                    response.payload["recurrent_batch"] = True
                return response
            handlers = {
                MessageType.PREPARE_CASE: ("prepare_case", MessageType.PREPARE_CASE_ACK),
                MessageType.RESET: ("reset", MessageType.RESET_RESULT),
                MessageType.TRIAL_END: ("trial_end", MessageType.TRIAL_END_ACK),
            }
            if frame.message_type == MessageType.CALL:
                method, reply = frame.payload.get("func_name"), MessageType.CALL_RESULT
                if method == "batch_info":
                    return self._reply(
                        frame,
                        reply,
                        {
                            "ok": True,
                            "result": {
                                "recurrent_state_isolation": True,
                                "environment_state_isolation": True,
                                "memory_tick": adapter.model.memory_tick,
                                "observation_stride": getattr(adapter.model, "observation_stride", 1),
                                "n_action_steps": adapter.model.n_action_steps,
                                "batch_histogram": adapter.batch_histogram,
                                "max_batch_size": options.max_size,
                                "max_sessions": options.max_sessions,
                            },
                        },
                    )
                if method not in {"update_obs", "get_action"}:
                    raise ValueError(f"Unsupported batched RPC: {method}")
                payload = frame.payload.get("obs")
            elif frame.message_type in handlers:
                method, reply = handlers[frame.message_type]
                payload = frame.payload
            else:
                raise ValueError(f"Unsupported batched message: {frame.message_type}")
            if not frame.evaluation_id:
                raise ValueError("Every environment needs a unique evaluation_id")
            lock = self.session_locks.setdefault(frame.evaluation_id, asyncio.Lock())
            async with lock:
                if method == "update_obs":
                    if not isinstance(payload, dict):
                        raise ValueError("update_obs requires an observation")
                    payload = await asyncio.to_thread(decode_obs_images, payload)
                result = await self.batcher.submit(
                    Request(method, frame.evaluation_id, frame.trial_id, payload)
                )
            body = {"ok": True}
            if result is not None:
                body["result"] = result
            return self._reply(frame, reply, body)

        async def stop(self):
            await super().stop()
            await self.batcher.close()

    return BatchedPolicyServer()


def serve(cfg, *, benchmark="RoboTwin"):
    import recurrent_pi05_xpolicylab_server as shared
    from robotwin_batch_adapter import (
        BatchedDefaultPolicy,
        BatchedInferenceRecurrentPolicy,
        BatchedRecurrentPolicy,
        BatchedStridedRecurrentPolicy,
    )

    cfg.batch.validate()
    if benchmark == "RMBench":
        if cfg.memory_tick != "none":
            if cfg.memory_tick not in {"inference", "stride"} or cfg.observation_stride < 2:
                raise ValueError("RMBench requires memory_tick=inference/stride and observation_stride>=2")
            action_steps = shared.resolve_n_action_steps(cfg)
            if cfg.memory_tick == "inference" and action_steps != cfg.observation_stride:
                raise ValueError("Use memory_tick=stride to decouple action and observation strides")
    elif benchmark != "RoboTwin":
        raise ValueError(f"Unsupported benchmark: {benchmark}")
    elif cfg.observation_stride != 1 or cfg.memory_tick not in {"observation", "none"}:
        raise ValueError(
            "RoboTwin batching requires observation_stride=1 and memory_tick=observation or none"
        )
    # A nested CLI override (e.g. server.port) can rebuild ServerOptions using
    # its base defaults, so keep the RoboTwin fallback explicit here as well.
    root = (
        Path(cfg.server.xpolicylab_root)
        if cfg.server.xpolicylab_root
        else Path(__file__).resolve().parents[2] / benchmark / "XPolicyLab"
    )
    if not (root / "client_server/ws/model_server.py").is_file():
        raise FileNotFoundError(f"XPolicyLab checkout not found: {root}")
    sys.path[:0] = [str(root.parent), str(root)]
    from client_server.ws.model_server import PolicyServerConfig

    model = shared.build_model(cfg)
    if model.policy.config.rtc_config is not None:
        raise ValueError("RTC is unsupported by the RoboTwin batch server")
    adapter_cls = {
        "none": BatchedDefaultPolicy,
        "observation": BatchedRecurrentPolicy,
        "inference": BatchedInferenceRecurrentPolicy,
        "stride": BatchedStridedRecurrentPolicy,
    }[cfg.memory_tick]
    adapter = adapter_cls(model, seed=cfg.seed, max_sessions=cfg.batch.max_sessions)
    network = PolicyServerConfig(
        host=cfg.server.host,
        port=cfg.server.port,
        ws_ping_interval_s=cfg.server.ws_ping_interval_s,
        ws_ping_timeout_s=cfg.server.ws_ping_timeout_s,
    )
    server = create_server(adapter, network, cfg.batch)
    logging.info(
        "[batch] enabled max_size=%d wait_ms=%s max_sessions=%d",
        cfg.batch.max_size,
        cfg.batch.wait_ms,
        cfg.batch.max_sessions,
    )
    try:
        asyncio.run(server.serve_forever())
    except KeyboardInterrupt:
        logging.info("[batch] server interrupted")
