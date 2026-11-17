"""Cadence, mixed-session isolation and retry coverage for stride inference."""

import ast
import asyncio
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from robotwin_batch_adapter import BatchedInferenceRecurrentPolicy, BatchedStridedRecurrentPolicy
from robotwin_batch_server import BatchOptions, create_server
from test_robotwin_batch_inference import ROOT, FakePolicy, adapter, request


class CadencePolicy(FakePolicy):
    def __init__(self):
        super().__init__(True)
        self.config.chunk_size = 50
        self.action_calls = 0
        self.observed_values = []
        self.observed_tasks = []

    def update_observation(self, batch):
        self.observed_values.extend(batch["value"].flatten().tolist())
        self.observed_tasks.extend(batch["task"])
        return super().update_observation(batch)

    def predict_action_chunk(self, *, context, noise):
        self.action_calls += 1
        value = next(iter(context.prefix_past_key_values))[0] + sum(context.memory_readouts)
        return value.reshape(-1, 1, 1).expand(-1, 50, 14) + noise * 0.01


def make_adapter(actions=10, mode="stride"):
    model = adapter().model
    model.policy = CadencePolicy()
    model.memory_tick = mode
    model.observation_stride = 5
    model.n_action_steps = actions
    cls = BatchedStridedRecurrentPolicy if mode == "stride" else BatchedInferenceRecurrentPolicy
    return cls(model, seed=17, max_sessions=64)


def begin(model, env="a", trial="episode-1", index=0):
    metadata = {
        "task_name": f"task_{index % 9}",
        "seed": 100000 + index,
        "instruction": f"instruction for environment {index}",
    }
    model.execute("prepare_case", [request("prepare_case", env, trial, metadata)])
    model.execute("reset", [request("reset", env, trial)])


@pytest.mark.parametrize("actions", [5, 10])
def test_memory_cadence_and_action_sampling_are_independent(actions):
    model = make_adapter(actions)
    begin(model)
    action_steps = []
    for t in range(26):
        before_rng = model.sessions["a"].generator.get_state().clone()
        model.execute("update_obs", [request("update_obs", payload={"value": t})])
        torch.testing.assert_close(model.sessions["a"].generator.get_state(), before_rng)
        assert model.policy.action_calls == len(action_steps)
        if t % actions == 0:
            result = model.execute("get_action", [request("get_action")])[0]
            assert result.shape == (actions, 14)
            action_steps.append(t)
        assert model.sessions["a"].memory_updates == t // 5 + 1
    assert model.policy.observed_values == [0, 5, 10, 15, 20, 25]
    assert action_steps == list(range(0, 26, actions))
    assert model.sessions["a"].inferences == len(action_steps)


def test_five_step_stride_matches_original_inference_mode():
    models = [make_adapter(5, mode) for mode in ["stride", "inference"]]
    for model in models:
        begin(model)
    for t in range(31):
        update = request("update_obs", payload={"value": t + 1})
        for model in models:
            model.execute("update_obs", [update])
        if t % 5 == 0:
            outputs = [m.execute("get_action", [request("get_action")])[0] for m in models]
            np.testing.assert_array_equal(*outputs)
            for a, b in zip(*(m.sessions["a"].memory for m in models), strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("actions", [5, 10])
def test_32_mixed_task_environments_match_independent_runs_with_async_steps_and_reset(actions):
    model = make_adapter(actions)
    references = {str(i): make_adapter(actions) for i in range(32)}
    steps = dict.fromkeys(references, 0)
    trials = dict.fromkeys(references, "episode-1")
    for env, reference in references.items():
        begin(model, env, index=int(env))
        begin(reference, env, index=int(env))
    rng = random.Random(12)
    for turn in range(50):
        if turn == 20:
            # Restart one environment while all other memories remain live.
            env = "3"
            trials[env] = "episode-2"
            steps[env] = 0
            begin(model, env, trials[env], 1003)
            begin(references[env], env, trials[env], 1003)
        order = rng.sample(list(references), rng.randint(8, 32))
        updates = [
            request("update_obs", env, trials[env], {"value": 100 * int(env) + steps[env]}) for env in order
        ]
        model.execute("update_obs", updates)
        for update in updates:
            references[update.session_id].execute("update_obs", [update])
        gets = [request("get_action", env, trials[env]) for env in order if steps[env] % actions == 0]
        if gets:
            actual = model.execute("get_action", gets)
            for get, result in zip(gets, actual, strict=True):
                expected = references[get.session_id].execute("get_action", [get])[0]
                np.testing.assert_array_equal(result, expected)
        for env in order:
            current, reference = model.sessions[env], references[env].sessions[env]
            assert current.memory_updates == reference.memory_updates
            for a, b in zip(current.memory, reference.memory, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            steps[env] += 1
        assert model.policy.model.external_memory.inference_states is None
    expected = sorted(task for ref in references.values() for task in ref.policy.observed_tasks)
    assert sorted(model.policy.observed_tasks) == expected
    assert len({s.memory[0].data_ptr() for s in model.sessions.values()}) == 32


def test_stride_protocol_retries_and_stale_trials_are_isolated():
    xpl = ROOT.parent / "RMBench/XPolicyLab"
    sys.path[:0] = [str(xpl), str(xpl.parent)]
    from client_server.ws.model_server import PolicyServerConfig
    from client_server.ws.protocol.messages import MessageType
    from client_server.ws.protocol.schemas import Frame

    async def run():
        model = make_adapter()
        server = create_server(model, PolicyServerConfig(), BatchOptions(max_size=16, wait_ms=5))

        def frame(kind, env="a", payload=None, trial="first"):
            return Frame(
                message_type=kind,
                request_id=uuid4().hex,
                evaluation_id=env,
                trial_id=trial,
                payload=payload or {},
            )

        try:
            await server.process_frame(frame(MessageType.RESET))
            for step in range(11):
                update = frame(MessageType.CALL, payload={"func_name": "update_obs", "obs": {"value": step}})
                replies = await asyncio.gather(server.process_frame(update), server.process_frame(update))
                assert all(r.payload["ok"] for r in replies)
                await server.process_frame(update)
                if step % 10 == 0:
                    get = frame(MessageType.CALL, payload={"func_name": "get_action"})
                    replies = await asyncio.gather(server.process_frame(get), server.process_frame(get))
                    assert all(r.payload["ok"] for r in replies)
            assert model.sessions["a"].observations == 11
            assert model.sessions["a"].memory_updates == 3
            assert model.sessions["a"].inferences == 2
            await server.process_frame(frame(MessageType.RESET, trial="second"))
            stale = await server.process_frame(
                frame(MessageType.CALL, payload={"func_name": "update_obs", "obs": {"value": 99}})
            )
            assert stale.message_type == MessageType.ERROR
            assert model.sessions["a"].observations == model.sessions["a"].memory_updates == 0
        finally:
            await server.batcher.close()

    asyncio.run(run())


def test_stride_rejects_action_chunks_not_aligned_with_memory_clock():
    source = ROOT / "scripts/recurrent_pi05_xpolicylab_server.py"
    node = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "resolve_n_action_steps"
    )
    node.args.args[0].annotation = None
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    cfg = SimpleNamespace(
        memory_tick="stride",
        observation_stride=5,
        n_action_steps=7,
        policy=SimpleNamespace(chunk_size=50, n_action_steps=5),
    )
    with pytest.raises(ValueError, match="multiple"):
        namespace["resolve_n_action_steps"](cfg)


@pytest.mark.parametrize("actions", [5, 10])
def test_actual_simulator_loop_keeps_old_actions_during_midchunk_memory_update(actions):
    import traceback

    source = ROOT.parent / "RMBench/scripts/eval_policy_xpolicylab.py"
    node = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "run_one_batch_episode"
    )
    for arg in node.args.args + node.args.kwonlyargs:
        arg.annotation = None
    node.returns = None
    model = make_adapter(actions)
    generated = []

    class Env:
        render_freq = 0
        eval_video_path = None
        eval_success = False

        def setup_demo(self, **kwargs):
            self.steps, self.executed = 0, []

        def get_obs(self):
            return {"value": self.steps}

        def get_instruction(self):
            return "test instruction"

        def set_instruction(self, instruction):
            pass

        def take_action(self, action, action_type):
            self.executed.append(action.copy())
            self.steps += 1
            self.eval_success = self.steps >= 26

        def close_env(self):
            pass

    class Client:
        def call(self, *, func_name, **kwargs):
            output = model.execute(func_name, [request(func_name, payload=kwargs.get("obs"))])[0]
            if func_name == "get_action":
                generated.append(output.copy())
            return output

    namespace = {
        "UnStableError": type("UnStableError", (Exception,), {}),
        "traceback": traceback,
        "allocate_batch_episode_id": lambda counter, total: 0,
        "build_instruction": lambda *args: "test instruction",
        "prepare_policy_case": lambda *args: None,
        "reset_policy": lambda client: begin(model),
        "is_episode_end": lambda env: env.steps >= 26,
        "robotwin_obs_to_xpolicylab": lambda obs, **kwargs: obs,
        "normalize_action_chunk": lambda x: x,
        "xpolicylab_action_to_robotwin": lambda action, **kwargs: (action, "qpos"),
        "notify_trial_end": lambda *args: None,
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    env = Env()
    result = namespace["run_one_batch_episode"](
        0,
        0,
        100000,
        "cover_blocks",
        env,
        {"render_freq": 0},
        Client(),
        action_type="joint",
        frequency=50,
        expert_check=False,
        video_size=None,
        instruction_type="seen",
        test_num=1,
        episode_counter=None,
    )
    assert result["error"] is None and result["success"]
    assert model.policy.observed_values == [0, 5, 10, 15, 20, 25]
    assert model.sessions["a"].observations == 26
    assert len(generated) == math.ceil(26 / actions)
    np.testing.assert_array_equal(np.stack(env.executed), np.concatenate(generated)[:26])


@pytest.mark.parametrize("kind", ["complete", "partial", "worker_error", "rollout_error"])
def test_actual_result_collector_rejects_incomplete_or_errored_runs(kind):
    import queue

    source = ROOT.parent / "RMBench/scripts/eval_policy_xpolicylab.py"
    original = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "main_batch"
    )
    start = next(
        i
        for i, n in enumerate(original.body)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "completed" for t in n.targets)
    )
    end = next(
        i
        for i, n in enumerate(original.body)
        if isinstance(n, ast.If) and "completed != test_num" in ast.unparse(n.test)
    )
    function = ast.parse("def collect():\n    pass").body[0]
    function.body = original.body[start : end + 1]
    q = queue.Queue()
    if kind == "worker_error":
        q.put({"type": "worker_error", "worker_id": 0, "traceback": "injected worker failure"})
    q.put({"type": "worker_done", "worker_id": 0})
    for i in range(49 if kind == "partial" else 50):
        q.put(
            {
                "type": "episode_done",
                "episode_id": i,
                "worker_id": 1,
                "seed": 100000 + i,
                "success": True,
                "error": "injected rollout failure" if kind == "rollout_error" and i == 2 else None,
            }
        )
    q.put({"type": "worker_done", "worker_id": 1})
    q.close = q.cancel_join_thread = lambda: None
    worker = SimpleNamespace(is_alive=lambda: False, join=lambda **kwargs: None)
    stop = SimpleNamespace(set=lambda: None)
    namespace = {
        "queue": queue,
        "result_queue": q,
        "seed_queue": q,
        "stop_event": stop,
        "worker_num": 2,
        "workers": [worker, worker],
        "test_num": 50,
        "task_name": "test",
    }
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), str(source), "exec"),
        namespace,
    )
    if kind == "complete":
        namespace["collect"]()
    else:
        with pytest.raises(RuntimeError, match="Invalid batch evaluation"):
            namespace["collect"]()


def test_memory_updates_and_projections_do_not_inherit_host_autocast():
    model = make_adapter()
    begin(model)
    observed = []
    update = model.policy.update_observation
    predict = model.policy.predict_action_chunk

    def checked_update(batch):
        observed.append(torch.is_autocast_enabled("cpu"))
        return update(batch)

    def checked_predict(**kwargs):
        observed.append(torch.is_autocast_enabled("cpu"))
        return predict(**kwargs)

    model.policy.update_observation = checked_update
    model.policy.predict_action_chunk = checked_predict
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        model.execute("update_obs", [request("update_obs", payload={"value": 1})])
        model.execute("get_action", [request("get_action")])
    assert observed == [False, False]
    assert all(state.dtype == torch.float32 for state in model.sessions["a"].memory)
