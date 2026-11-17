#!/usr/bin/env python
"""XPolicyLab websocket policy server for recurrent-memory PI05 (shared implementation).

Runs in the dram conda env (policy side). The simulator (RMBench or
RoboTwin) runs in its own conda env and connects over the XPolicyLab ws protocol:

    client per control step : CALL update_obs(obs)
    client per inference    : CALL get_action() -> (n_action_steps, 14) array
    client per episode      : PREPARE_CASE -> RESET -> ... -> TRIAL_END

Memory-tick modes, mirroring how the checkpoints were trained:

- "observation" (RoboTwin 15 Hz, observation_stride=1): every update_obs advances
  VLM + memory once, exactly like the LIBERO online evaluator. get_action only
  re-reads the latest context (never advances memory) and returns a fresh chunk.
- "inference" (RMBench 50 Hz, observation_stride=5): update_obs only buffers the
  latest observation; get_action advances VLM + memory exactly once with it and
  returns the first `observation_stride` actions of the 50-step chunk. VLM + memory
  therefore tick at 50/5 = 10 Hz while actions execute at the raw 50 Hz.
- "stride": update_obs advances VLM + memory at steps 0, stride, 2*stride, ...;
  get_action samples from the latest context without another memory write.
  n_action_steps can be a multiple of stride (e.g. memory every 5, actions every 10).
"""

import asyncio
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from lerobot.configs import parser  # noqa: E402
from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.policies import make_pre_post_processors  # noqa: E402
from lerobot.policies.factory import get_policy_class  # noqa: E402

# XPolicyLab wire name -> policy input feature name (dataset/training naming).
CAMERA_KEY_MAP = {
    "cam_head": "observation.images.cam_high",
    "cam_left_wrist": "observation.images.cam_left_wrist",
    "cam_right_wrist": "observation.images.cam_right_wrist",
}
# Dual-arm joint layout, identical to the training datasets' observation.state order.
STATE_KEYS = (
    "left_arm_joint_state",
    "left_ee_joint_state",
    "right_arm_joint_state",
    "right_ee_joint_state",
)
ACTION_DIM = 14


def default_xpolicylab_root() -> Path:
    """Sibling checkout of this repo: <workspace>/RMBench/XPolicyLab."""
    return _ROOT.parent / "RMBench" / "XPolicyLab"


@dataclass
class ServerOptions:
    host: str = "0.0.0.0"
    port: int = 19000
    xpolicylab_root: str | None = None  # defaults to ../RMBench/XPolicyLab
    ws_ping_interval_s: float = 20.0
    ws_ping_timeout_s: float = 20.0


@dataclass
class RecurrentServerConfig:
    policy: PreTrainedConfig | None = None
    server: ServerOptions = field(default_factory=ServerOptions)
    # Control steps per VLM+memory tick. 5 for RMBench (50 Hz -> 10 Hz).
    observation_stride: int = 1
    # "observation": tick memory on every update_obs; "inference": tick inside get_action.
    memory_tick: str = "observation"
    # Actions returned per get_action. None -> observation_stride for memory_tick=
    # "inference", else the policy config's n_action_steps.
    n_action_steps: int | None = None
    seed: int = 1000
    strict_weights: bool = True
    tokenizer_path: str | None = None

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        """This enables the parser to load config from the policy using `--policy.path=local/dir`"""
        return ["policy"]

    def __post_init__(self) -> None:
        # HACK: re-read the cli args to get the pretrained path if there was one
        # (mirrors EvalPipelineConfig.__post_init__).
        policy_path = parser.get_path_arg("policy")
        if policy_path:
            overrides = parser.get_cli_overrides("policy") or []
            self.policy = PreTrainedConfig.from_pretrained(policy_path, cli_overrides=overrides)
            self.policy.pretrained_path = Path(policy_path)


def validate_config(cfg: RecurrentServerConfig) -> None:
    if cfg.policy is None or cfg.policy.type != "pi05" or cfg.policy.pretrained_path is None:
        raise ValueError("A pretrained PI05 --policy.path is required")
    if cfg.memory_tick not in ("observation", "inference", "stride", "none"):
        raise ValueError("memory_tick must be observation, inference, stride or none")
    storage = cfg.policy.external_storage
    storage_type = getattr(storage, "type", "dram") if storage is not None else None
    if cfg.memory_tick == "none":
        if storage_type is not None:
            raise ValueError(
                "memory_tick='none' supports plain PI05; use the recurrent server for DRAM checkpoints"
            )
    elif storage_type != "dram":
        raise ValueError(
            "Recurrent evaluation requires DRAM external_storage; "
            "use the default server (memory_tick='none') for plain PI05"
        )
    if cfg.observation_stride < 1:
        raise ValueError("observation_stride must be a positive integer")
    if cfg.memory_tick == "inference" and cfg.observation_stride < 2:
        raise ValueError("memory_tick='inference' only makes sense with observation_stride >= 2")


def resolve_n_action_steps(cfg: RecurrentServerConfig) -> int:
    if cfg.n_action_steps is not None:
        n = cfg.n_action_steps
    elif cfg.memory_tick in {"inference", "stride"}:
        n = cfg.observation_stride
    else:
        n = cfg.policy.n_action_steps
    chunk = cfg.policy.chunk_size
    if not 1 <= n <= chunk:
        raise ValueError(f"n_action_steps={n} out of chunk range [1, {chunk}]")
    if cfg.memory_tick == "stride" and n % cfg.observation_stride:
        raise ValueError("stride mode requires n_action_steps to be a multiple of observation_stride")
    return n


def checkpoint_has_memory(cfg: RecurrentServerConfig) -> bool:
    from safetensors import safe_open

    weights = Path(cfg.policy.pretrained_path) / "model.safetensors"
    with safe_open(str(weights), framework="pt", device="cpu") as saved:
        keys = saved.keys()
        return any(k.removeprefix("model.").startswith("external_memory.") for k in keys)


class RecurrentPi05Model:
    """Duck-typed XPolicyLab model: update_obs / get_action / reset (+ optional hooks)."""

    def __init__(
        self, policy, pre, post, *, memory_tick: str, n_action_steps: int, observation_stride: int = 1
    ):
        self.policy = policy
        self.pre = pre
        self.post = post
        self.memory_tick = memory_tick
        self.n_action_steps = n_action_steps
        self.observation_stride = observation_stride
        self._latest_batch = None
        self._latest_context = None
        self._instruction = None
        self._episode_index = -1
        self._obs_count = 0
        self._inference_count = 0

    # ------------------------------------------------------------------ #
    # Observation conversion (XPolicyLab wire -> lerobot policy batch)
    # ------------------------------------------------------------------ #
    def _to_policy_batch(self, obs: dict) -> dict[str, torch.Tensor | list[str]]:
        vision = obs.get("vision") or {}
        batch: dict[str, torch.Tensor | list[str]] = {}
        for wire_name, policy_name in CAMERA_KEY_MAP.items():
            entry = vision.get(wire_name)
            if entry is None:
                raise KeyError(f"observation is missing vision['{wire_name}']")
            color = entry["color"] if isinstance(entry, dict) else entry
            frame = np.asarray(color)
            if frame.ndim != 3 or frame.shape[-1] != 3:
                raise ValueError(f"{wire_name}: expected (H, W, 3), got {frame.shape}")
            if frame.dtype != np.uint8:
                frame = np.clip(frame, 0.0, 1.0 if np.issubdtype(frame.dtype, np.floating) else 255.0)
                if np.issubdtype(frame.dtype, np.floating):
                    frame = frame * 255.0
                frame = frame.astype(np.uint8)
            image = torch.from_numpy(np.array(frame, dtype=np.uint8, copy=True)).permute(2, 0, 1).unsqueeze(0)
            batch[policy_name] = image.float() / 255.0

        state = obs.get("state") or {}
        parts = []
        for key in STATE_KEYS:
            if key not in state:
                raise KeyError(f"observation is missing state['{key}']")
            parts.append(np.asarray(state[key], dtype=np.float32).reshape(-1))
        vector = np.concatenate(parts)
        if vector.shape != (ACTION_DIM,):
            raise ValueError(f"expected a {ACTION_DIM}-dim state, got {vector.shape}")
        batch["observation.state"] = torch.from_numpy(vector).unsqueeze(0)

        instruction = obs.get("instruction") or self._instruction or ""
        batch["task"] = [instruction]
        return batch

    # ------------------------------------------------------------------ #
    # XPolicyLab protocol surface
    # ------------------------------------------------------------------ #
    def prepare_case(self, case_meta=None):
        meta = case_meta or {}
        self._instruction = meta.get("instruction") or self._instruction
        logging.info(
            "[server] prepare_case: task=%s seed=%s action_type=%s",
            meta.get("task_name"),
            meta.get("seed"),
            meta.get("action_type"),
        )

    def reset(self):
        self.policy.reset()
        memory = getattr(self.policy.model, "external_memory", None)
        if memory is not None and memory.inference_states is not None:
            raise RuntimeError("policy.reset() failed to clear memory")
        self._latest_batch = None
        self._latest_context = None
        self._episode_index += 1
        self._obs_count = 0
        self._inference_count = 0
        logging.info("[server] reset: episode %d", self._episode_index)

    def update_obs(self, obs):
        batch = self._to_policy_batch(obs)
        if self.memory_tick == "observation" or (
            self.memory_tick == "stride" and self._obs_count % self.observation_stride == 0
        ):
            self._latest_context = self.policy.update_observation(self.pre(batch))
        elif self.memory_tick != "stride":
            self._latest_batch = batch
        self._obs_count += 1

    def get_action(self):
        if self._latest_batch is None and self._latest_context is None:
            raise RuntimeError("get_action called before any update_obs")
        if self.memory_tick == "none":
            chunk = self.policy.predict_action_chunk(batch=self.pre(self._latest_batch))
        else:
            if self.memory_tick == "inference":
                context = self.policy.update_observation(self.pre(self._latest_batch))
            else:
                context = self._latest_context
                if context is None:
                    raise RuntimeError("get_action called before any update_obs")
            chunk = self.policy.predict_action_chunk(context=context)
        actions = self.post(chunk)  # (1, chunk_size, 14), denormalized
        actions = actions[0, : self.n_action_steps].detach().float().cpu().numpy()
        if actions.shape != (self.n_action_steps, ACTION_DIM) or not np.isfinite(actions).all():
            raise ValueError(f"bad action chunk shape/values: {actions.shape}")
        self._inference_count += 1
        return actions

    def on_trial_end(self, result=None):
        logging.info(
            "[server] trial end: episode=%d success=%s obs=%d inferences=%d",
            self._episode_index,
            (result or {}).get("success"),
            self._obs_count,
            self._inference_count,
        )


def build_model(cfg: RecurrentServerConfig) -> RecurrentPi05Model:
    from lerobot.utils.random_utils import set_seed

    validate_config(cfg)
    if cfg.memory_tick != "none" and not checkpoint_has_memory(cfg):
        raise ValueError("Checkpoint has no external-memory weights; refusing to serve an untrained memory")
    if cfg.policy.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    set_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    # make_policy would demand a dataset/env for feature shapes; a pretrained checkpoint
    # already carries input/output features, so load it directly (same code path as
    # make_policy's pretrained branch).
    policy_cls = get_policy_class(cfg.policy.type)
    if cfg.strict_weights:
        from safetensors.torch import load_file

        policy = policy_cls(cfg.policy)
        weights = policy._fix_pytorch_state_dict_keys(
            load_file(str(Path(cfg.policy.pretrained_path) / "model.safetensors")), cfg.policy
        )
        weights = {
            key if key.startswith("model.") else "model." + key: value for key, value in weights.items()
        }
        logging.info("[server] strict weight load: %s", policy.load_state_dict(weights, strict=True))
        del weights
        policy = policy.eval().to(cfg.policy.device)
    else:
        policy = policy_cls.from_pretrained(cfg.policy.pretrained_path, config=cfg.policy).eval()
    memory = getattr(policy.model, "external_memory", None)
    if memory is not None and getattr(memory, "has_recurrent_state", True):
        wrong = [
            name
            for name, parameter in memory.named_parameters()
            if parameter.is_floating_point() and parameter.dtype != torch.float32
        ]
        if wrong:
            raise RuntimeError(f"Memory parameters must remain FP32: {wrong[:5]}")
        # The policy constructor enables TF32 globally. The memory bank's read,
        # projections and decay also require full FP32, not only its SPD solve.
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        audit_seen = set()

        def audit_tensors(value):
            if isinstance(value, torch.Tensor):
                if value.is_floating_point() and value.dtype != torch.float32:
                    raise RuntimeError(f"Memory compute received {value.dtype}; FP32 is required")
            elif isinstance(value, dict):
                for item in value.values():
                    audit_tensors(item)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    audit_tensors(item)

        def audit_memory_input(module, args, kwargs):
            audit_tensors(args)
            audit_tensors(kwargs)
            if torch.is_autocast_enabled("cuda") or torch.get_float32_matmul_precision() != "highest":
                raise RuntimeError("Memory compute requires disabled AMP and full FP32 matmul")
            name = type(module).__name__
            if name not in audit_seen:
                logging.info("[server] memory runtime audit: %s inputs FP32, AMP off, matmul highest", name)
                audit_seen.add(name)

        def audit_memory_projection(module, args, output):
            audit_tensors(output)

        memory.bank.register_forward_pre_hook(audit_memory_input, with_kwargs=True)
        memory.kv_projection.register_forward_pre_hook(audit_memory_input, with_kwargs=True)
        memory.kv_projection.register_forward_hook(audit_memory_projection)
        logging.info("[server] memory precision: parameters/states FP32; autocast disabled; TF32 disabled")
    elif memory is not None:
        logging.info("[server] stateless adapter: standard host autocast; no recurrent-state FP32 override")
    overrides = {"device_processor": {"device": str(cfg.policy.device)}}
    tokenizer = cfg.tokenizer_path
    if tokenizer is None:
        local_tokenizer = Path(cfg.policy.pretrained_path) / "tokenizer"
        if local_tokenizer.is_dir():
            tokenizer = str(local_tokenizer)
    if tokenizer:
        overrides["tokenizer_processor"] = {"tokenizer_name": tokenizer}
    pre, post = make_pre_post_processors(
        policy_cfg=cfg.policy,
        pretrained_path=cfg.policy.pretrained_path,
        preprocessor_overrides=overrides,
    )
    n_action_steps = resolve_n_action_steps(cfg)
    model = RecurrentPi05Model(
        policy,
        pre,
        post,
        memory_tick=cfg.memory_tick,
        n_action_steps=n_action_steps,
        observation_stride=cfg.observation_stride,
    )
    logging.info(
        "[server] policy ready: tick=%s stride=%d actions/inference=%d dtype=%s device=%s",
        cfg.memory_tick,
        cfg.observation_stride,
        n_action_steps,
        cfg.policy.dtype,
        cfg.policy.device,
    )
    return model


def serve(cfg: RecurrentServerConfig) -> None:
    xpl_root = Path(cfg.server.xpolicylab_root) if cfg.server.xpolicylab_root else default_xpolicylab_root()
    if not (xpl_root / "client_server" / "ws" / "model_server.py").is_file():
        raise FileNotFoundError(f"XPolicyLab checkout not found at {xpl_root}; set --server.xpolicylab_root")
    # `XPolicyLab.utils...` resolves via the parent dir; `client_server...` via the checkout itself.
    sys.path.insert(0, str(xpl_root.parent))
    sys.path.insert(0, str(xpl_root))
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    model = build_model(cfg)
    server = PolicyServer(
        model,
        PolicyServerConfig(
            host=cfg.server.host,
            port=cfg.server.port,
            ws_ping_interval_s=cfg.server.ws_ping_interval_s,
            ws_ping_timeout_s=cfg.server.ws_ping_timeout_s,
        ),
    )
    logging.info("[server] listening on %s:%d", cfg.server.host, cfg.server.port)
    try:
        asyncio.run(server.serve_forever())
    except KeyboardInterrupt:
        logging.info("[server] interrupted; shut down")


def main(cfg: RecurrentServerConfig) -> None:
    serve(cfg)
