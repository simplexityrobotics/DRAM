"""State ownership, batch parity and protocol retry tests without checkpoints."""

import asyncio
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
import torch
from transformers.cache_utils import DynamicCache

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from robotwin_batch_adapter import BatchedInferenceRecurrentPolicy, BatchedRecurrentPolicy  # noqa: E402
from robotwin_batch_server import BatchOptions, Microbatcher, Request, create_server  # noqa: E402


@dataclass(frozen=True)
class Context:
    prefix_pad_masks: object
    prefix_past_key_values: object
    memory_readouts: object
    num_memory_tokens: int
    episode_token: object


class FakePolicy(torch.nn.Module):
    def __init__(self, layered):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        bank = SimpleNamespace(
            init_states=lambda n, device: [torch.zeros(n, 1, 1, 1, device=device) for _ in range(2)]
        )
        self.model = SimpleNamespace(external_memory=SimpleNamespace(bank=bank, inference_states=None))
        self.config = SimpleNamespace(chunk_size=3, max_action_dim=14)
        self.token, self.layered = object(), layered
        self.calls = 0

    def reset(self):
        raise AssertionError("A local reset must never reset the shared policy")

    def update_observation(self, batch):
        self.calls += 1
        x = batch["value"].reshape(-1, 1, 1, 1)
        memory = self.model.external_memory
        old = memory.inference_states
        memory.inference_states = [state + x * (i + 1) for i, state in enumerate(old)]
        cache = DynamicCache(((x.clone(), (x * 2).clone(), None),))
        readouts = [state.clone() for state in old] if self.layered else old[0].clone()
        return Context(torch.ones(x.shape[0], 1, dtype=torch.bool), cache, readouts, 1, self.token)

    def predict_action_chunk(self, *, context, noise):
        readouts = context.memory_readouts
        if isinstance(readouts, list):
            readouts = sum(readouts)
        value = next(iter(context.prefix_past_key_values))[0] + readouts
        return value.reshape(-1, 1, 1).expand(-1, 3, 14) + noise * 0.01


def adapter(layered=False, memory_tick="observation"):
    model = SimpleNamespace(
        policy=FakePolicy(layered),
        memory_tick=memory_tick,
        n_action_steps=2,
        pre=lambda x: x,
        post=lambda x: x,
        _to_policy_batch=lambda obs: {
            "value": torch.tensor([[obs["value"]]], dtype=torch.float32),
            "task": [obs["instruction"]],
        },
    )
    cls = BatchedInferenceRecurrentPolicy if memory_tick == "inference" else BatchedRecurrentPolicy
    return cls(model, seed=17, max_sessions=4)


def request(method, env="a", trial="episode-1", payload=None):
    return Request(method, env, trial, payload)


def reset(model, env="a", trial="episode-1", seed=0):
    model.execute("prepare_case", [request("prepare_case", env, trial, {"seed": seed, "task_name": "test"})])
    model.execute("reset", [request("reset", env, trial)])


@pytest.mark.parametrize("layered", [False, True])
@pytest.mark.parametrize("memory_tick", ["observation", "inference"])
def test_batch_matches_independent_and_partial_reset(layered, memory_tick):
    batched = adapter(layered, memory_tick)
    refs = {env: adapter(layered, memory_tick) for env in ["a", "b"]}
    for i, env in enumerate(refs):
        reset(batched, env, seed=i)
        reset(refs[env], env, seed=i)
    for step, order in enumerate([["a", "b"], ["b"], ["b", "a"]]):
        if step == 2:
            previous = [state.clone() for state in batched.sessions["b"].memory]
            reset(batched, "a", "episode-2", seed=11)
            reset(refs["a"], "a", "episode-2", seed=11)
            assert batched.sessions["a"].context is None
            for before, after in zip(previous, batched.sessions["b"].memory, strict=True):
                torch.testing.assert_close(before, after, rtol=0, atol=0)
        updates = [
            request("update_obs", env, batched.sessions[env].trial_id, {"value": 10 * (1 + i) + step})
            for i, env in enumerate(order)
        ]
        batched.execute("update_obs", updates)
        gets = [request("get_action", env, batched.sessions[env].trial_id) for env in order]
        actual = batched.execute("get_action", gets)
        for item, get, output in zip(updates, gets, actual, strict=True):
            reference = refs[item.session_id]
            reference.execute("update_obs", [item])
            expected = reference.execute("get_action", [get])[0]
            np.testing.assert_array_equal(output, expected)
            for a, b in zip(
                batched.sessions[item.session_id].memory,
                reference.sessions[item.session_id].memory,
                strict=True,
            ):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert batched.policy.model.external_memory.inference_states is None
    # Row copies must not share backing storage across independently owned envs.
    assert batched.sessions["a"].memory[0].data_ptr() != batched.sessions["b"].memory[0].data_ptr()


def test_reset_stale_episode_and_context():
    model = adapter()
    reset(model)
    model.execute("update_obs", [request("update_obs", payload={"value": 5})])
    reset(model, trial="episode-2")
    with pytest.raises(ValueError, match="stale"):
        model.execute("update_obs", [request("update_obs", payload={"value": 100})])
    assert model.sessions["a"].memory is None
    with pytest.raises(ValueError, match="new observation"):
        model.execute("get_action", [request("get_action", trial="episode-2")])


def test_get_action_does_not_advance_memory_and_releases_on_trial_end():
    model = adapter()
    reset(model)
    model.execute("update_obs", [request("update_obs", payload={"value": 5})])
    saved = [s.clone() for s in model.sessions["a"].memory]
    model.execute("get_action", [request("get_action")])
    model.execute("get_action", [request("get_action")])
    for before, after in zip(saved, model.sessions["a"].memory, strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    model.execute("trial_end", [request("trial_end")])
    assert model.sessions["a"].memory is model.sessions["a"].context is None


def test_microbatch_result_routing_and_size_limit():
    async def run():
        calls = []

        def execute(method, items):
            calls.append((method, len(items)))
            return [item.session_id for item in items]

        batcher = Microbatcher(SimpleNamespace(execute=execute), BatchOptions(max_size=2, wait_ms=5))
        try:
            results = await asyncio.gather(*(batcher.submit(request("update_obs", str(i))) for i in range(5)))
            assert results == [str(i) for i in range(5)]
            assert calls == [("update_obs", 2), ("update_obs", 2), ("update_obs", 1)]
        finally:
            await batcher.close()

    asyncio.run(run())


def test_live_session_limit_does_not_evict_memory():
    model = adapter()
    model.max_sessions = 1
    reset(model)
    model.execute("update_obs", [request("update_obs", payload={"value": 5})])
    with pytest.raises(ValueError, match="Maximum live"):
        reset(model, "b")
    assert model.sessions["a"].memory[0].item() == 5
    model.execute("trial_end", [request("trial_end")])
    reset(model, "b")
    assert set(model.sessions) == {"b"}


def test_microbatch_error_is_delivered_and_executor_survives():
    async def run():
        def execute(method, items):
            if method == "update_obs":
                raise ValueError("bad observation")
            return ["ok"] * len(items)

        batcher = Microbatcher(SimpleNamespace(execute=execute), BatchOptions(max_size=2))
        try:
            results = await asyncio.gather(
                batcher.submit(request("update_obs", "a")),
                batcher.submit(request("update_obs", "b")),
                return_exceptions=True,
            )
            assert all(isinstance(result, ValueError) for result in results)
            assert await batcher.submit(request("reset")) == "ok"
        finally:
            await batcher.close()

    asyncio.run(run())


def test_protocol_duplicate_retry_updates_memory_once():
    # Integration with the installed XPolicyLab protocol, without opening a port.
    xpl = ROOT.parent / "RoboTwin" / "XPolicyLab"
    if not xpl.is_dir():
        pytest.skip("RoboTwin XPolicyLab checkout required")
    sys.path[:0] = [str(xpl), str(xpl.parent)]
    from client_server.ws.model_server import PolicyServerConfig
    from client_server.ws.protocol.messages import MessageType
    from client_server.ws.protocol.schemas import Frame

    async def run():
        model = adapter()
        server = create_server(model, PolicyServerConfig(), BatchOptions(max_size=2, wait_ms=5))

        def frame(kind, env, payload=None, trial="episode-1"):
            return Frame(
                message_type=kind,
                request_id=uuid4().hex,
                evaluation_id=env,
                trial_id=trial,
                payload=payload or {},
            )

        try:
            await asyncio.gather(*(server.process_frame(frame(MessageType.RESET, env)) for env in ["a", "b"]))
            a = frame(MessageType.CALL, "a", {"func_name": "update_obs", "obs": {"value": 2}})
            b = frame(MessageType.CALL, "b", {"func_name": "update_obs", "obs": {"value": 9}})
            replies = await asyncio.gather(
                server.process_frame(a), server.process_frame(a), server.process_frame(b)
            )
            assert all(r.payload["ok"] for r in replies)
            assert model.policy.calls == 1
            assert model.sessions["a"].observations == model.sessions["b"].observations == 1
            await server.process_frame(a)  # response-cache retry after completion
            assert model.policy.calls == 1
            await server.process_frame(frame(MessageType.RESET, "a", trial="episode-2"))
            stale = await server.process_frame(
                frame(MessageType.CALL, "a", {"func_name": "update_obs", "obs": {"value": 99}})
            )
            assert stale.message_type == MessageType.ERROR
            assert model.sessions["a"].memory is None
            assert model.sessions["b"].memory[0].item() == 9
            await server.process_frame(frame(MessageType.CLOSE, "b"))
            assert "b" not in model.sessions
        finally:
            await server.batcher.close()

    asyncio.run(run())


class FakeDefaultPolicy(FakePolicy):
    def __init__(self):
        super().__init__(False)
        self.seen_tasks = []

    def predict_action_chunk(self, *, batch, noise):
        self.calls += 1
        self.seen_tasks.append(batch["task"])
        return batch["value"].reshape(-1, 1, 1).expand(-1, 3, 14) + noise * 0.01


def default_adapter():
    from robotwin_batch_adapter import BatchedDefaultPolicy

    model = adapter().model
    model.policy = FakeDefaultPolicy()
    model.memory_tick = "none"
    # Verify the original processors are applied once to the entire batch.
    model.pre = lambda b: {**b, "value": b["value"] * 2}
    model.post = lambda a: a + 7
    return BatchedDefaultPolicy(model, seed=17, max_sessions=4)


def test_default_batch_order_rng_instruction_reset_and_processors():
    batched = default_adapter()
    refs = {env: default_adapter() for env in ["a", "b"]}
    for i, env in enumerate(refs):
        reset(batched, env, seed=i)
        reset(refs[env], env, seed=i)
        for model in [batched, refs[env]]:
            model.sessions[env].metadata["instruction"] = "task " + env
    for step, order in enumerate([["b", "a"], ["a"], ["a", "b"]]):
        updates = [
            request("update_obs", env, payload={"value": 10 * (i + 1) + step}) for i, env in enumerate(order)
        ]
        gets = [request("get_action", env) for env in order]
        calls = batched.policy.calls
        batched.execute("update_obs", updates)
        assert batched.policy.calls == calls
        actual = batched.execute("get_action", gets)
        assert batched.policy.calls == calls + 1
        assert batched.policy.seen_tasks[-1] == ["task " + env for env in order]
        for update, get, output in zip(updates, gets, actual, strict=True):
            ref = refs[update.session_id]
            ref.execute("update_obs", [update])
            np.testing.assert_array_equal(output, ref.execute("get_action", [get])[0])
    saved = batched.sessions["b"].context
    reset(batched, "a", "episode-2")
    assert batched.sessions["a"].context is None
    assert batched.sessions["b"].context is saved
    with pytest.raises(ValueError, match="stale"):
        batched.execute("get_action", [request("get_action", "a")])
    batched.execute("trial_end", [request("trial_end", "b")])
    assert batched.sessions["b"].context is None
