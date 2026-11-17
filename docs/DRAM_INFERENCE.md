# DRAM inference with PI0.5

This checkout extends LeRobot v0.6.0 with DRAM streaming inference. The ordinary
`pi05` policy remains the registered policy type. Its optional `external_storage`
configuration selects the DRAM adapter; setting it to `null` preserves stock PI0.5.

The migrated runtime contains the DRAM memory bank and its PI0.5 integration,
including `last_hidden`, `hidden_token`, and `native_kv` source modes. GRU,
Transformer and stateless comparison adapters, the separate MEM history mechanism,
recurrent training, TBPTT and trained RTC were not migrated. Standard LeRobot
training files are unchanged. Calling a loss forward with DRAM enabled raises an
explicit inference-only error.

## Environment

Activate the prepared environment, or install the PI dependencies in a Python
3.12 environment:

```bash
conda activate dram
python -m pip install -e ".[pi]"
```

The migration was checked with Python 3.12.14, PyTorch 2.9.1+cu128, torchvision
0.24.1+cu128, transformers 5.5.4 and draccus 0.10.0. The RMBench simulator and
XPolicyLab client remain in their own checkout and environment.

## Checkpoint files

The RMBench release is the original 50,000-step checkpoint. Its local directory is:

```text
outputs/dram_pi05_rmbench_native_kv/pretrained_model/
```

Keep these runtime artifacts together:

- `config.json` and `model.safetensors`;
- `policy_preprocessor.json` and `policy_postprocessor.json`;
- the normalizer and unnormalizer `.safetensors` files referenced by those JSON files;
- the `tokenizer/` directory.

`train_config.json` is not read by inference and is not required for a release.
Model weight files are unchanged. The release `config.json` files explicitly
record the DRAM storage defaults (`type`, `read_before_write` and
`linear_attention_backend`). Legacy storage configurations without a `type`
field still decode as DRAM.

The separate MEM method's inactive options (`use_visual_memory`,
`use_proprioceptive_memory`, `memory_frames`, `memory_stride` and
`memory_temporal_attention_every`) have been removed from PI05Config and the
published `config.json` / `train_config.json` files. Configurations copied
from the old mixed repository must have these unused options removed before
loading here. Preprocessing uses stock PI0.5 single-observation state prompts;
the MEM history-window and prompt-omission switches are not present.

The saved RMBench architecture uses Native KV sources, 18 memory layers, eight
heads, key/value head dimensions of 128, 256 readout slots, and simultaneous
frame writes. Model parameters, memory states and the memory solve retain the
saved FP32 behavior. Preserve the saved geometry and parameter names.

DRAM loading is strict. A checkpoint missing memory parameters, an incompatible
topology, or an unreadable weights file is an error; inference never silently
substitutes a randomly initialized memory. Use eager execution with
`compile_model=false` and `gradient_checkpointing=false`.

## RMBench policy server

From the repository root:

```bash
conda activate dram
CKPT=outputs/dram_pi05_rmbench_native_kv/pretrained_model

python scripts/eval_recurrent_pi05_with_rmbench.py \
  --policy.path="$CKPT" \
  --policy.device=cuda:0 \
  --policy.dtype=float32 \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=false \
  --strict_weights=true \
  --memory_tick=stride \
  --observation_stride=5 \
  --n_action_steps=5 \
  --server.host=127.0.0.1 \
  --server.port=19000
```

The server finds XPolicyLab at the sibling path `../RMBench/XPolicyLab`. For another
layout, pass `--server.xpolicylab_root=/path/to/RMBench/XPolicyLab`. The tokenizer
is loaded automatically from the checkpoint's `tokenizer/` directory; an explicit
`--tokenizer_path` can override it.

Run the RMBench simulator/client separately and connect it to the same port.
Observations use the existing XPolicyLab camera and dual-arm state mapping.

RMBench control runs at 50 Hz. With `observation_stride=5`, VLM and memory advance
at control steps 0, 5, 10, and so on. `get_action()` samples the latest context
without a second memory write. `n_action_steps` controls how many actions the client
executes and may be changed to 10 while retaining the five-step memory cadence.
Use `memory_tick=stride` for that comparison. The historical `inference` mode is
also available when each inference executes exactly one observation stride.

For concurrent clients, add `--batch.enabled=true --batch.max_size=4` and use
RMBench's matching batch client. Each session owns its memory, context and random
generator. Reset a session with a fresh trial identifier for each episode.

## Python interface and state ownership

```python
context = policy.update_observation(processed_observation)
actions = policy.predict_action_chunk(context=context)
policy.reset()
```

Call `update_observation()` once per new memory observation. It reads previous
states, writes the current frame once, and returns an observation snapshot.
Sampling a snapshot does not advance memory or mutate its prefix cache. A snapshot
may be reused during the same episode and is rejected after `reset()` or by another
policy instance. `select_action()` handles per-observation memory updates and its
action queue when using the policy directly.

## Validation

The migrated and original 50k model weights and processor artifacts were
compared with SHA-256 and matched. Release policy configurations retain the
same active DRAM settings while explicitly recording storage defaults and
removing inactive MEM options.

An alignment check used the first 16 recorded control observations of RMBench
episode 0, all three camera streams, and memory updates at frames 0, 5, 10 and 15.
With the same fixed noise and precision, preprocessed tensors, all 18 memory
states, memory readouts, action chunks, denormalized actions and server-adapter
actions were bitwise equal between the old and migrated implementations. Stock
PI0.5 was also compared against the unmodified v0.6.0 sampling methods using the
same parameters and inputs, with zero output difference. This is an inference
alignment check, not a complete benchmark success-rate evaluation.

Run the CPU and protocol regression tests with:

```bash
python -m pytest -q \
  tests/policies/pi0_pi05/test_pi05_dram_inference.py \
  tests/test_rmbench_batch_inference.py \
  tests/test_rmbench_stride_inference.py \
  tests/test_robotwin_batch_inference.py
```

They cover all three DRAM source modes, legacy configuration registration,
read-before-write semantics, reusable snapshots, reset boundaries, action and
memory cadence, independent sessions and retry handling. Tests requiring the
external RMBench/XPolicyLab checkout skip when it is unavailable.

