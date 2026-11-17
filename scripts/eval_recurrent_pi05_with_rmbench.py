#!/usr/bin/env python
"""Recurrent-memory PI05 policy server for RMBench (XPolicyLab split deployment).

Runs in the dram env; the RMBench simulator runs in the RMBench env
(scripts/eval_policy_xpolicylab.py there acts as the client).

RMBench data is 50 Hz. Training subsamples observations with observation_stride=5
(VLM + memory at 10 Hz) while each observation regresses a 50-step action chunk at
the raw 50 Hz. This server reproduces that at eval time: memory_tick="inference"
makes update_obs buffer-only, and each get_action advances VLM + memory exactly
once, returning the first `observation_stride` (5) actions of the chunk.

Example:
    python scripts/eval_recurrent_pi05_with_rmbench.py \
        --policy.path=outputs/dram_pi05_rmbench_native_kv/pretrained_model \
        --policy.device=cuda --policy.dtype=bfloat16 --server.port=19000

Simulator side (RMBench conda env, RMBench repo):
    python scripts/eval_policy_xpolicylab.py --task_name <task> --policy_name pi05_recurrent \
        --port 19000 --additional_info action_type=joint ...

To keep memory at 5 control steps but replan every 10, use
--memory_tick=stride --observation_stride=5 --n_action_steps=10.
Use stride mode for both comparison arms; the 5-step arm is equivalent to the
original inference mode when the client sends one observation per control step.

For parallel environments add --batch.enabled=true --batch.max_size=4 here,
and --eval_batch true --num_workers 4 on the simulator. See README_rmbench_batch_inference.md.
"""

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]


def _configure_environment():
    """Local defaults, before importing HF/torch; never change the parent shell."""
    sys.path.insert(0, str(_ROOT / "src"))
    defaults = {
        "HF_HUB_CACHE": str(_ROOT / "local_cache/hub"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)
    for key in ("ALL_PROXY", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(key, None)
        os.environ.pop(key.lower(), None)


_configure_environment()
sys.path.insert(0, str(Path(__file__).resolve().parent))

import recurrent_pi05_xpolicylab_server as shared  # noqa: E402
from robotwin_batch_server import BatchOptions  # noqa: E402


@dataclass
class RMBenchServerConfig(shared.RecurrentServerConfig):
    batch: BatchOptions = field(default_factory=BatchOptions)
    observation_stride: int = 5  # 50 Hz control / 5 = 10 Hz VLM+memory
    memory_tick: str = "inference"  # buffer obs; tick once per get_action


@shared.parser.wrap()
def main(cfg: RMBenchServerConfig):
    if cfg.batch.enabled:
        from robotwin_batch_server import serve

        serve(cfg, benchmark="RMBench")
    else:
        shared.serve(cfg)


if __name__ == "__main__":
    from lerobot.utils.utils import init_logging

    init_logging()
    main()
