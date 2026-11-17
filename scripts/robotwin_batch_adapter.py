"""Environment-owned recurrent inference state; PI05 itself remains unchanged.

Only the batch server's single inference executor may call this adapter. The
policy's memory attribute is scratch space for one transaction, never the owner
of a live environment's history. Session contexts are immutable snapshots.
"""

import hashlib
import logging
from dataclasses import dataclass, replace

import numpy as np
import torch
from transformers.cache_utils import DynamicCache


def map_readouts(value, fn):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return fn(value)
    return type(value)(fn(tensor) for tensor in value)


def split_context(context, index):
    """Copy one row so a slow environment cannot retain a whole batch's cache."""

    def row(tensor):
        return tensor[index : index + 1].clone()

    cache = DynamicCache(tuple((row(k), row(v), sliding) for k, v, sliding in context.prefix_past_key_values))
    return replace(
        context,
        prefix_pad_masks=row(context.prefix_pad_masks),
        prefix_past_key_values=cache,
        memory_readouts=map_readouts(context.memory_readouts, row),
    )


def join_contexts(contexts):
    first = contexts[0]
    if any(
        c.num_memory_tokens != first.num_memory_tokens or c.episode_token is not first.episode_token
        for c in contexts
    ):
        raise ValueError("Cannot batch contexts from different policy instances")
    layers = [list(c.prefix_past_key_values) for c in contexts]
    if any(len(layer) != len(layers[0]) for layer in layers):
        raise ValueError("Inconsistent prefix cache depth")
    joined = []
    for index in range(len(layers[0])):
        entries = [layer[index] for layer in layers]
        # Current PI05 uses a full-attention prefix cache. Refuse other cache
        # semantics rather than silently lose sliding-window metadata.
        if any(entry[2] is not None for entry in entries):
            raise ValueError("Sliding-window prefix caches are unsupported")
        joined.append((torch.cat([e[0] for e in entries]), torch.cat([e[1] for e in entries]), None))
    if isinstance(first.memory_readouts, torch.Tensor):
        readouts = torch.cat([c.memory_readouts for c in contexts])
    elif first.memory_readouts is None:
        readouts = None
    else:
        readouts = type(first.memory_readouts)(
            torch.cat([c.memory_readouts[i] for c in contexts]) for i in range(len(first.memory_readouts))
        )
    return replace(
        first,
        prefix_pad_masks=torch.cat([c.prefix_pad_masks for c in contexts]),
        prefix_past_key_values=DynamicCache(tuple(joined)),
        memory_readouts=readouts,
    )


@dataclass
class EnvironmentState:
    trial_id: str | None = None
    metadata: dict | None = None
    memory: list | None = None
    context: object | None = None
    observation_batch: dict | None = None
    generator: object | None = None
    observations: int = 0
    inferences: int = 0
    memory_updates: int = 0
    active: bool = False


class BatchedRecurrentPolicy:
    memory_tick = "observation"

    def __init__(self, model, *, seed=1000, max_sessions=64):
        if model.memory_tick != self.memory_tick:
            raise ValueError(f"This adapter requires memory_tick={self.memory_tick!r}")
        self.model = model
        self.policy = model.policy
        self.seed = seed
        self.max_sessions = max_sessions
        self.sessions = {}
        self.batch_histogram = {"update_obs": {}, "get_action": {}}

    def _session(self, request):
        session = self.sessions.get(request.session_id)
        if session is None:
            if request.method not in {"prepare_case", "reset"}:
                raise ValueError("Unknown environment; prepare/reset it first")
            # Finished trials hold no GPU state and can be evicted when admitting
            # another evaluation. Live or prepared environments are never evicted.
            if len(self.sessions) >= self.max_sessions:
                expired = next(
                    (key for key, s in self.sessions.items() if not s.active and s.metadata is None), None
                )
                if expired is None:
                    raise ValueError("Maximum live sessions reached; raise batch.max_sessions")
                del self.sessions[expired]
            session = self.sessions[request.session_id] = EnvironmentState()
        if request.method in {"update_obs", "get_action", "trial_end"} and (
            not session.active or request.trial_id != session.trial_id
        ):
            raise ValueError("Inactive/stale episode; reset and submit its first observation")
        return session

    @torch.no_grad()
    def execute(self, method, requests):
        if method == "release":
            self.sessions.pop(requests[0].session_id, None)
            return [None]
        sessions = [self._session(request) for request in requests]
        try:
            if method == "update_obs":
                result = self._update(requests, sessions)
            elif method == "get_action":
                result = self._actions(sessions)
            else:
                return [self._control(requests[0], sessions[0])]
        except Exception:
            # Never continue from a partially completed GPU transaction.
            for session in sessions:
                session.memory = session.context = session.observation_batch = None
                session.active = False
            raise
        counts = self.batch_histogram[method]
        size = len(requests)
        counts[size] = counts.get(size, 0) + 1
        if counts[size] == 1 or counts[size] % 100 == 0:
            logging.info("[batch] %s size=%d calls=%d", method, size, counts[size])
        return result

    def _control(self, request, session):
        if request.method == "prepare_case":
            session.metadata = dict(request.payload or {})
        elif request.method == "reset":
            if not request.trial_id:
                raise ValueError("reset requires a unique trial_id")
            if request.trial_id == session.trial_id:
                raise ValueError("Each episode reset requires a new trial_id")
            session.trial_id = request.trial_id
            session.memory = session.context = session.observation_batch = None
            session.observations = session.inferences = session.memory_updates = 0
            session.active = True
            meta = session.metadata or {}
            # Independent noise streams: other environments' progress/batching
            # must not change this episode's action sampling noise.
            digest = hashlib.sha256(
                f"{self.seed}:{meta.get('task_name')}:{meta.get('seed')}".encode()
            ).digest()
            seed = int.from_bytes(digest[:8], "little") % (2**63 - 1)
            device = next(self.policy.parameters()).device
            session.generator = torch.Generator(device=device).manual_seed(seed)
            logging.info("[batch] reset env=%s trial=%s", request.session_id, request.trial_id)
        elif request.method == "trial_end":
            logging.info(
                "[batch] trial end env=%s success=%s obs=%d inferences=%d memory_updates=%d batches=%s",
                request.session_id,
                (request.payload or {}).get("success"),
                session.observations,
                session.inferences,
                session.memory_updates,
                self.batch_histogram,
            )
            session.memory = session.context = session.observation_batch = session.generator = (
                session.metadata
            ) = None
            session.active = False
        else:
            raise ValueError(f"Unsupported method: {request.method}")
        return None

    def _update(self, requests, sessions):
        converted = []
        for request, session in zip(requests, sessions, strict=True):
            observation = dict(request.payload)
            observation["instruction"] = observation.get("instruction") or (session.metadata or {}).get(
                "instruction", ""
            )
            converted.append(self.model._to_policy_batch(observation))
        self._advance(converted, sessions)
        for session in sessions:
            session.observations += 1
        return [None] * len(sessions)

    def _advance(self, converted, sessions):
        """Advance each supplied environment once, independent of RPC tick mode."""
        batch = {
            key: (
                torch.cat([b[key] for b in converted])
                if isinstance(converted[0][key], torch.Tensor)
                else [value for b in converted for value in b[key]]
            )
            for key in converted[0]
        }
        memory = self.policy.model.external_memory
        device = next(self.policy.parameters()).device
        initial_states = getattr(memory, "initial_states", None) or memory.bank.init_states
        states = [s.memory if s.memory is not None else initial_states(1, device=device) for s in sessions]
        memory.inference_states = [torch.cat([state[i] for state in states]) for i in range(len(states[0]))]
        try:
            with torch.autocast(device_type=device.type, enabled=False):
                context = self.policy.update_observation(self.model.pre(batch))
            new_states = memory.inference_states
            if any(state.dtype != torch.float32 for state in new_states):
                raise RuntimeError("Recurrent memory state must remain FP32")
            # Stage all outputs before committing any environment.
            memories = [[tensor[i : i + 1].clone() for tensor in new_states] for i in range(len(sessions))]
            contexts = [split_context(context, i) for i in range(len(sessions))]
            for session, new_memory, new_context in zip(sessions, memories, contexts, strict=True):
                session.memory, session.context = new_memory, new_context
                session.memory_updates += 1
        finally:
            memory.inference_states = None
            self.policy._latest_inference_context = None

    def _actions(self, sessions):
        if any(s.context is None for s in sessions):
            raise ValueError("get_action requires a new observation after reset")
        context = join_contexts([s.context for s in sessions])
        cfg = self.policy.config
        noise = torch.cat(
            [
                torch.randn(
                    (1, cfg.chunk_size, cfg.max_action_dim),
                    dtype=torch.float32,
                    device=context.prefix_pad_masks.device,
                    generator=s.generator,
                )
                for s in sessions
            ]
        )
        # BF16 VLM/expert weights keep their configured dtype; memory-owned
        # projections must not inherit a surrounding mixed-precision context.
        with torch.autocast(device_type=context.prefix_pad_masks.device.type, enabled=False):
            chunks = self.model.post(self.policy.predict_action_chunk(context=context, noise=noise))
        actions = chunks[:, : self.model.n_action_steps].detach().float().cpu().numpy()
        if actions.shape != (len(sessions), self.model.n_action_steps, 14) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid batched action shape/values: {actions.shape}")
        for session in sessions:
            session.inferences += 1
        return [row.copy() for row in actions]


class BatchedInferenceRecurrentPolicy(BatchedRecurrentPolicy):
    """RMBench: buffer observations; advance VLM/memory once per action chunk."""

    memory_tick = "inference"

    def _update(self, requests, sessions):
        batches = []
        for request, session in zip(requests, sessions, strict=True):
            observation = dict(request.payload)
            observation["instruction"] = observation.get("instruction") or (session.metadata or {}).get(
                "instruction", ""
            )
            batches.append(self.model._to_policy_batch(observation))
        for session, batch in zip(sessions, batches, strict=True):
            session.observation_batch = batch
            session.observations += 1
        return [None] * len(sessions)

    def _actions(self, sessions):
        if any(s.observation_batch is None for s in sessions):
            raise ValueError("get_action requires a new observation after reset")
        self._advance([s.observation_batch for s in sessions], sessions)
        return super()._actions(sessions)


class BatchedStridedRecurrentPolicy(BatchedRecurrentPolicy):
    """Advance at per-session observation steps 0, s, 2s; sample only on get_action.

    The client sends exactly one update_obs before each executed action. Mid-chunk
    updates never sample new actions or consume the per-episode action-noise RNG.
    """

    memory_tick = "stride"

    def _update(self, requests, sessions):
        due_requests, due_sessions, converted = [], [], []
        for request, session in zip(requests, sessions, strict=True):
            if session.observations % self.model.observation_stride:
                continue
            observation = dict(request.payload)
            observation["instruction"] = observation.get("instruction") or (session.metadata or {}).get(
                "instruction", ""
            )
            converted.append(self.model._to_policy_batch(observation))
            due_requests.append(request)
            due_sessions.append(session)
        if due_sessions:
            self._advance(converted, due_sessions)
            for request, session in zip(due_requests, due_sessions, strict=True):
                if session.memory_updates <= 3:
                    logging.info(
                        "[stride] memory env=%s obs_step=%d updates=%d",
                        request.session_id,
                        session.observations,
                        session.memory_updates,
                    )
        for session in sessions:
            session.observations += 1
        return [None] * len(sessions)


class BatchedDefaultPolicy(BatchedRecurrentPolicy):
    """No-memory PI05: each session owns its observation and diffusion RNG.

    update_obs only converts/copies CPU inputs. A single get_action transaction
    preprocesses the batch and runs both the VLM and action expert together.
    """

    memory_tick = "none"

    def _update(self, requests, sessions):
        batches = []
        for request, session in zip(requests, sessions, strict=True):
            observation = dict(request.payload)
            observation["instruction"] = observation.get("instruction") or (session.metadata or {}).get(
                "instruction", ""
            )
            batches.append(self.model._to_policy_batch(observation))
        for session, batch in zip(sessions, batches, strict=True):
            session.context = batch
            session.observations += 1
        return [None] * len(sessions)

    def _actions(self, sessions):
        if any(s.context is None for s in sessions):
            raise ValueError("get_action requires a new observation after reset")
        converted = [s.context for s in sessions]
        batch = {
            key: (
                torch.cat([b[key] for b in converted])
                if isinstance(converted[0][key], torch.Tensor)
                else [value for b in converted for value in b[key]]
            )
            for key in converted[0]
        }
        cfg = self.policy.config
        device = next(self.policy.parameters()).device
        noise = torch.cat(
            [
                torch.randn(
                    (1, cfg.chunk_size, cfg.max_action_dim),
                    dtype=torch.float32,
                    device=device,
                    generator=s.generator,
                )
                for s in sessions
            ]
        )
        chunks = self.model.post(self.policy.predict_action_chunk(batch=self.model.pre(batch), noise=noise))
        actions = chunks[:, : self.model.n_action_steps].detach().float().cpu().numpy()
        if actions.shape != (len(sessions), self.model.n_action_steps, 14) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid batched action shape/values: {actions.shape}")
        for session in sessions:
            session.inferences += 1
        return [row.copy() for row in actions]
