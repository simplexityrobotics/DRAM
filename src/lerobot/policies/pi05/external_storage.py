#!/usr/bin/env python

# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PI05 adapters: last_hidden, hidden_token and native_kv.

Each adapter owns ONE bank and one initial learned-query stream. Every bank
layer writes raw VLM sources to its own state; only fused queries flow between
layers. Reads use the old states, never the current frame's writes. Generic
storage returns raw head-space readouts; the adapter owns expert-facing K/V
projections. This module is independent of the stock vision/proprioceptive MEM.
"""

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from lerobot.policies.external_memory_utils import external_memory_autocast
from lerobot.utils.import_utils import _transformers_available

from ..storage.configuration_storage import StorageMemoryConfig
from ..storage.memory_bank import MemoryBank

if TYPE_CHECKING or _transformers_available:
    from transformers.models.gemma import modeling_gemma
else:
    modeling_gemma = None

# All memory slots share one position; -1 is not a historical-frame timestamp.
MEMORY_ROPE_PLACEHOLDER = -1


class MemoryKVProjection(nn.Module):
    """Flatten RAW memory heads and independently project to each expert layer."""

    def __init__(self, token_dim: int, num_layers: int, num_kv_heads: int, head_dim: int):
        """Allocate independent projections from flattened raw memory heads."""
        super().__init__()
        self.token_dim = token_dim
        self.head_dim = head_dim
        self.k_projs = nn.ModuleList(
            nn.Linear(token_dim, num_kv_heads * head_dim, bias=False) for _ in range(num_layers)
        )
        self.v_projs = nn.ModuleList(
            nn.Linear(token_dim, num_kv_heads * head_dim, bias=False) for _ in range(num_layers)
        )

    def forward(self, readouts, rotary_emb, rope_position: int):
        """Project shared or layerwise raw readouts and rotate memory keys."""
        if isinstance(readouts, Tensor):
            readouts = [readouts] * len(self.k_projs)
        if len(readouts) != len(self.k_projs):
            raise ValueError("Expected one memory readout per expert layer.")
        result = []
        for raw, k_proj, v_proj in zip(readouts, self.k_projs, self.v_projs, strict=True):
            if raw.ndim != 4 or raw.shape[-2] * raw.shape[-1] != self.token_dim:
                raise ValueError("Expected raw readout (B, M, H_memory, dv_memory).")
            mem = raw.flatten(-2).to(k_proj.weight.dtype)
            batch, slots = mem.shape[:2]
            k = k_proj(mem).view(batch, slots, -1, self.head_dim).transpose(1, 2)
            v = v_proj(mem).view(batch, slots, -1, self.head_dim).transpose(1, 2)
            positions = torch.full((batch, slots), rope_position, dtype=torch.long, device=mem.device)
            cos, sin = rotary_emb(mem, positions)
            k = modeling_gemma.apply_rotary_pos_emb(k, k, cos, sin, unsqueeze_dim=1)[0]
            result.append((k, v))
        return result


class Pi05ExternalMemory(nn.Module):
    """last_hidden: configurable-depth bank, final readout shared by expert layers.

    Subclasses only choose raw sources and layerwise readout selection. State is
    always a flat list, one (B,H,dk,dv) tensor per bank layer, with no internal detach.
    """

    needs_prefix_hidden_states = False
    layer_aligned = False

    def __init__(
        self,
        config: StorageMemoryConfig,
        vlm_width: int,
        expert_width: int,
        rope_position: int = MEMORY_ROPE_PLACEHOLDER,
        num_expert_layers: int = 18,
        num_kv_heads: int = 1,
        head_dim: int = 256,
        follow_amp: bool = False,
        *,
        source_num_kv_heads: int | None = None,
        source_head_dim: int | None = None,
    ):
        """Build an adapter-owned query stream, bank and expert K/V projections."""
        super().__init__()
        if config.output_mode != "emit_slots" or config.input_mode != "qkv_source":
            raise ValueError("PI05 memory requires input_mode='qkv_source', output_mode='emit_slots'.")
        if config.memory_slots is None:
            raise ValueError(
                "PI05 memory requires a positive memory_slots count for adapter learned queries."
            )
        if any(
            value is not None
            for value in (
                config.num_token_groups,
                config.memory_write_compress_queries,
                config.extra_token_dim,
            )
        ):
            raise ValueError("PI05 memory does not provide token groups, write pooling or extra tokens.")
        source_width = vlm_width
        if source_num_kv_heads is not None:
            if source_head_dim is None:
                raise ValueError("Native sources require source_head_dim.")
            source_width = source_num_kv_heads * source_head_dim
        if config.kv_source_dims != (source_width, source_width):
            raise ValueError(
                f"kv_input_dim must match the VLM source widths ({source_width}, {source_width}), "
                f"got {config.kv_input_dim!r}."
            )
        self.config = config
        self.source_width = source_width
        self.follow_amp = follow_amp
        self.memory_slots = config.memory_slots
        self.rope_position = rope_position
        self.num_expert_layers = num_expert_layers
        # Adapter determines aligned depth from the actual model, not a hardcoded 18.
        # Do not mutate the caller's storage config or allocate duplicate queries.
        bank_config = replace(
            config,
            memory_slots=None,
            num_layers=num_expert_layers if self.layer_aligned else config.num_layers,
        )
        self.bank = MemoryBank(bank_config)
        self.memory_queries = nn.Parameter(torch.empty(1, self.memory_slots, config.query_token_dim))
        nn.init.normal_(self.memory_queries, std=0.02)
        self.kv_projection = MemoryKVProjection(
            config.num_heads * config.head_v_dim, num_expert_layers, num_kv_heads, head_dim
        )
        # The final fused output is deliberately unused. Keep generic storage
        # untouched, but exclude this adapter's dead fusion/mixer from training.
        last = self.bank.layers[-1]
        for module in (last.memory.gate_proj, last.memory.out_norm, last.memory.out_proj, last.intra_frame):
            if module is not None:
                module.requires_grad_(False)
        self.inference_states: list[Tensor] | None = None

    def reset_inference_states(self) -> None:
        """Drop all carried states at an episode boundary."""
        self.inference_states = None

    def get_inference_states(self, batch_size: int, device: torch.device) -> list[Tensor]:
        """Initialize or retrieve the flat list of streaming memory states."""
        if self.inference_states is None:
            self.inference_states = self.bank.init_states(batch_size, device=device)
        elif self.inference_states[0].shape[0] != batch_size:
            raise ValueError("external_storage inference batch size changed without policy.reset().")
        return self.inference_states

    def _validate_source(self, source: Tensor, reference: Tensor | None = None) -> None:
        if not isinstance(source, Tensor) or source.ndim != 3 or source.shape[-1] != self.source_width:
            raise ValueError(f"Expected VLM source (B, L, {self.source_width}).")
        if reference is not None and (
            source.shape != reference.shape
            or source.device != reference.device
            or source.dtype != reference.dtype
        ):
            raise ValueError("All VLM layer sources must have matching shape, device and dtype.")

    def _sources(self, prefix_hidden):
        self._validate_source(prefix_hidden)
        x = prefix_hidden.float()
        return x, x

    def emit_and_write(self, prefix_source, key_padding_mask, states):
        """Read past states with evolving queries and write current raw sources."""
        key, value = self._sources(prefix_source)
        batch = key.shape[-3]
        with external_memory_autocast(
            key.device, training=self.training, follow_amp=self.follow_amp, inference_follow_amp=True
        ):
            result = self.bank(
                query=self.memory_queries.expand(batch, -1, -1),
                key=key,
                value=value,
                states=states,
                kv_padding_mask=key_padding_mask,
                compute_new_tokens=False,
                return_details=True,
            )
        readouts = result.layer_readouts if self.layer_aligned else result.readout
        return readouts, result.new_states

    def project_memory_kv(self, mem_tokens, rotary_emb: nn.Module):
        """Adapt raw memory readouts within the configured precision context."""
        device = mem_tokens.device if isinstance(mem_tokens, Tensor) else mem_tokens[0].device
        with external_memory_autocast(
            device, training=self.training, follow_amp=self.follow_amp, inference_follow_amp=True
        ):
            return self.kv_projection(mem_tokens, rotary_emb, self.rope_position)

    @staticmethod
    def append_memory_kv(past_key_values, memory_kv):
        """Append AFTER the full prefix (padding included), preserving cache dtype."""
        prefix_layers = list(past_key_values)
        if len(prefix_layers) != len(memory_kv):
            raise ValueError("Memory K/V and prefix cache layer counts must match.")
        for index, (prefix, (k, v)) in enumerate(zip(prefix_layers, memory_kv, strict=True)):
            # Transformers cache iterators may include extra per-layer metadata.
            pk, pv = prefix[:2]
            if k.shape != v.shape or k.shape[:2] != pk.shape[:2] or k.shape[-1] != pk.shape[-1]:
                raise ValueError("Memory K/V must match prefix batch, KV heads and head dimension.")
            past_key_values.update(k.to(pk.dtype), v.to(pv.dtype), index)
        return past_key_values


class Pi05ExternalMemoryPerLayer(Pi05ExternalMemory):
    """hidden_token: ONE aligned bank; each layer writes the matching VLM output.

    Uses hidden_states[1:]: block outputs, with the final entry post-final-norm
    following the VLM's output_hidden_states convention. Every raw readout goes
    to the corresponding expert layer, while new_tokens feed the next bank layer.
    """

    needs_prefix_hidden_states = True
    layer_aligned = True

    def _sources(self, prefix_hiddens):
        if len(prefix_hiddens) != self.num_expert_layers + 1:
            raise ValueError(f"Expected {self.num_expert_layers + 1} VLM hidden-state entries.")
        reference = prefix_hiddens[1]
        for hidden in prefix_hiddens[1:]:
            self._validate_source(hidden, reference)
        x = torch.stack(prefix_hiddens[1:]).float()
        return x, x


class Pi05ExternalMemoryNativeKV(Pi05ExternalMemoryPerLayer):
    """native_kv: ONE aligned bank writing each VLM layer's pre-RoPE K/V."""

    def __init__(
        self,
        config,
        vlm_width,
        expert_width,
        num_expert_layers,
        rope_position=MEMORY_ROPE_PLACEHOLDER,
        num_kv_heads=1,
        head_dim=256,
        source_num_kv_heads=1,
        source_head_dim=256,
        follow_amp=False,
    ):
        """Match native VLM source widths without sharing its projection weights."""
        super().__init__(
            config,
            vlm_width,
            expert_width,
            rope_position=rope_position,
            num_expert_layers=num_expert_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            follow_amp=follow_amp,
            source_num_kv_heads=source_num_kv_heads,
            source_head_dim=source_head_dim,
        )

    @staticmethod
    def native_sources(prefix_hiddens, vlm_layers):
        """Recompute native K/V from layer INPUTS, before RoPE; no cache unrotation."""
        if len(prefix_hiddens) != len(vlm_layers) + 1:
            raise ValueError("Expected VLM layer inputs plus the final output.")
        sources = []
        for hidden, layer in zip(prefix_hiddens[:-1], vlm_layers, strict=True):
            x, _ = layer.input_layernorm(hidden)
            x = x.to(layer.self_attn.k_proj.weight.dtype)
            sources.append((layer.self_attn.k_proj(x), layer.self_attn.v_proj(x)))
        return sources

    def _sources(self, prefix_kv):
        if len(prefix_kv) != self.num_expert_layers:
            raise ValueError("Expected native K/V for every VLM layer.")
        keys, values = [], []
        reference = prefix_kv[0][0]
        for k, v in prefix_kv:
            self._validate_source(k, reference)
            self._validate_source(v, reference)
            keys.append(k)
            values.append(v)
        return torch.stack(keys).float(), torch.stack(values).float()


def make_external_memory(policy_config, vlm_config, expert_config):
    """Construct the saved DRAM topology without adding another policy type."""
    mode = policy_config.external_storage_mode
    aligned = mode in ("hidden_token", "native_kv")
    if aligned and vlm_config.depth != expert_config.depth:
        raise ValueError("Layer-aligned DRAM requires matching VLM and expert depths.")
    memory_cls = {
        "last_hidden": Pi05ExternalMemory,
        "hidden_token": Pi05ExternalMemoryPerLayer,
        "native_kv": Pi05ExternalMemoryNativeKV,
    }[mode]
    source = {}
    if mode == "native_kv":
        source = {"source_num_kv_heads": vlm_config.num_kv_heads, "source_head_dim": vlm_config.head_dim}
    return memory_cls(
        policy_config.external_storage,
        vlm_width=vlm_config.width,
        expert_width=expert_config.width,
        num_expert_layers=expert_config.depth,
        num_kv_heads=expert_config.num_kv_heads,
        head_dim=expert_config.head_dim,
        follow_amp=policy_config.unified_amp_for_storage,
        **source,
    )
