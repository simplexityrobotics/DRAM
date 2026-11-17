"""RMBench chunk-tick semantics, reset isolation, and exactly-once inference."""

import ast
import asyncio
import sys
from pathlib import Path
from uuid import uuid4

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from robotwin_batch_server import BatchOptions, create_server
from test_robotwin_batch_inference import ROOT, adapter, request, reset


def test_rmbench_client_uses_a_fresh_trial_id_for_every_episode():
    client_file = ROOT.parent / "RMBench/scripts/eval_policy_xpolicylab.py"
    if not client_file.exists():
        pytest.skip("RMBench checkout required")
    tree = ast.parse(client_file.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "reset_policy")
    namespace = {"uuid4": uuid4}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(client_file), "exec"), namespace)
    calls = []

    class Client:
        _robotwin_protocol = "ws"
        trial_id = "old"

        def call(self, *, func_name):
            calls.append((func_name, self.trial_id))

    client = Client()
    namespace["reset_policy"](client)
    namespace["reset_policy"](client)
    assert calls[0][0] == calls[1][0] == "reset"
    assert calls[0][1] != calls[1][1] != "old"


@pytest.mark.parametrize("layered", [False, True])
def test_only_latest_observation_advances_once_per_chunk(layered):
    model = adapter(layered, "inference")
    reset(model)
    reset(model, "b", seed=1)
    for value in range(1, 6):
        model.execute("update_obs", [request("update_obs", payload={"value": value})])
    assert model.policy.calls == 0
    assert model.sessions["a"].memory is None
    model.execute("update_obs", [request("update_obs", "b", payload={"value": 20})])
    model.execute("get_action", [request("get_action", "b"), request("get_action")])
    assert model.policy.calls == 1
    assert model.sessions["a"].memory[0].item() == 5
    assert model.sessions["b"].memory[0].item() == 20
    assert model.sessions["a"].observations == 5
    assert model.sessions["a"].inferences == 1
    # Intermediate observations cannot enter memory before the next inference.
    for value in range(6, 11):
        model.execute("update_obs", [request("update_obs", payload={"value": value})])
    assert model.sessions["a"].memory[0].item() == 5
    model.execute("get_action", [request("get_action")])
    assert model.sessions["a"].memory[0].item() == 15
    assert model.sessions["b"].memory[0].item() == 20
    reset(model, trial="episode-2")
    assert model.sessions["a"].observation_batch is None
    assert model.sessions["b"].observation_batch["value"].item() == 20
    model.execute("trial_end", [request("trial_end", "b")])
    assert model.sessions["b"].observation_batch is None
    with pytest.raises(ValueError, match="new observation"):
        model.execute("get_action", [request("get_action", trial="episode-2")])


def test_failed_inference_clears_only_involved_sessions():
    model = adapter(memory_tick="inference")
    for env in ["a", "b"]:
        reset(model, env)
        model.execute("update_obs", [request("update_obs", env, payload={"value": 2})])
        model.execute("get_action", [request("get_action", env)])
    saved = model.sessions["b"].memory[0].clone()

    def fail(*args, **kwargs):
        raise RuntimeError("inference failed")

    model.policy.predict_action_chunk = fail
    with pytest.raises(RuntimeError, match="inference failed"):
        model.execute("get_action", [request("get_action")])
    assert model.sessions["a"].memory is model.sessions["a"].observation_batch is None
    assert not model.sessions["a"].active
    torch.testing.assert_close(model.sessions["b"].memory[0], saved)
    assert model.sessions["b"].active
    assert model.policy.model.external_memory.inference_states is None


def test_rmbench_protocol_retry_does_not_advance_memory_twice():
    xpl = ROOT.parent / "RMBench" / "XPolicyLab"
    if not xpl.is_dir():
        pytest.skip("RMBench checkout required")
    sys.path[:0] = [str(xpl), str(xpl.parent)]
    from client_server.ws.model_server import PolicyServerConfig
    from client_server.ws.protocol.messages import MessageType
    from client_server.ws.protocol.schemas import Frame

    async def run():
        model = adapter(memory_tick="inference")
        server = create_server(model, PolicyServerConfig(), BatchOptions(max_size=2, wait_ms=20))

        def frame(kind, env="a", payload=None, trial="first"):
            return Frame(
                message_type=kind,
                request_id=uuid4().hex,
                evaluation_id=env,
                trial_id=trial,
                payload=payload or {},
            )

        try:
            for env in ["a", "b"]:
                await server.process_frame(frame(MessageType.RESET, env))
                await server.process_frame(
                    frame(MessageType.CALL, env, {"func_name": "update_obs", "obs": {"value": 3}})
                )
            a = frame(MessageType.CALL, payload={"func_name": "get_action"})
            b = frame(MessageType.CALL, "b", {"func_name": "get_action"})
            replies = await asyncio.gather(
                server.process_frame(a), server.process_frame(a), server.process_frame(b)
            )
            assert all(r.payload["ok"] for r in replies)
            assert model.policy.calls == 1
            assert model.sessions["a"].inferences == model.sessions["b"].inferences == 1
            await server.process_frame(a)
            assert model.policy.calls == 1
            await server.process_frame(frame(MessageType.RESET, trial="second"))
            assert model.sessions["a"].observation_batch is None
            assert model.sessions["b"].memory[0].item() == 3
            stale = await server.process_frame(frame(MessageType.CALL, payload={"func_name": "get_action"}))
            assert stale.message_type == MessageType.ERROR
        finally:
            await server.batcher.close()

    asyncio.run(run())
