#!/usr/bin/env python

"""MemoryBank: a stack of memory blocks plus the host-integration interfaces.

The bank owns ``config.num_layers`` ``LinearAttentionMemoryBlock``s and the
per-layer states (a list of ``(B, H, d_k, d_v)`` tensors). It is host-agnostic
and itself stateless: the CALLER owns state lifetime — create states with
``init_states`` on episode start, carry them across calls (detached at TBPTT
chunk boundaries during training), and drop them via ``reset()`` on episode
boundaries.

Output modes (``StorageMemoryConfig.output_mode``):

- ``"fuse_tokens"``: the bank returns the fused token stream ``(B, P, D)``
  after all blocks; the host consumes it in place of its own features.
- ``"emit_slots"``: the bank returns raw ``(B, M, H, dv)`` readouts from
  learned or external queries. Zero memory gives zero raw readout; nonempty
  memory does not pass through the fusion branch's zero-init projection.
  Any head flattening, output norm/projection or host injection is owned by
  the policy adapter, not this generic bank.

Training uses ``forward_sequence`` over a window (TBPTT); streaming inference
calls the module through ``bank(...)``. Both share the same per-block step, so they are
equivalent by construction.
"""

from typing import NamedTuple

import torch
import torch.nn as nn
from torch import Tensor

from .configuration_storage import StorageMemoryConfig
from .memory_block import LinearAttentionMemoryBlock


class MemoryBankOutput(NamedTuple):
    """All readouts are raw matrix reads and remain attached to autograd.

    new_tokens: (B,Q,Dq); readout: (B,Q,H,dv). forward_sequence adds a T
    dimension after B. layer_readouts holds one raw readout per bank layer.
    new_states always contains final (B,H,dk,dv) states, not a time stack.
    """

    new_tokens: Tensor | None
    readout: Tensor
    new_states: list[Tensor]
    layer_readouts: tuple[Tensor, ...]


class MemoryBank(nn.Module):
    """Stacked memory blocks with state management and fuse/emit host APIs."""

    def __init__(self, config: StorageMemoryConfig):
        """Source geometry and emitted width are configured independently.

        config.input_mode selects a shared source or independent Q/K/V;
        kv_input_dim only determines widths. Fusion/mixers still enrich the
        residual stream passed to downstream blocks.
        query_token_dim controls query/fused widths; emitted raw readouts
        retain their memory head axes (num_heads, head_v_dim).
        """
        super().__init__()
        self.config = config
        self.input_mode = config.input_mode
        self.layers = nn.ModuleList(LinearAttentionMemoryBlock(config) for _ in range(config.num_layers))

        # Register adapters before optimizer construction, never lazily during
        # forward. Adapt to source widths, NOT projected memory head widths.
        self.extra_adapters = nn.ModuleDict()
        if config.extra_token_dim is not None:
            key_dim, value_dim = config.kv_source_dims
            self.extra_adapters.update(
                {
                    name: nn.Linear(config.extra_token_dim, width, bias=False)
                    for name, width in (("q", config.query_token_dim), ("k", key_dim), ("v", value_dim))
                }
            )

        # Raw learned query tokens: every block projects them through its core.
        # External queries can replace these; memory_slots=None avoids allocating
        # an unused learned-query parameter for external-query-only hosts.
        self.memory_queries = None
        if config.memory_slots is not None:
            self.memory_queries = nn.Parameter(torch.empty(1, config.memory_slots, config.query_token_dim))
            nn.init.normal_(self.memory_queries, std=0.02)

    # -- state lifetime (owned by the caller) ---------------------------------
    def init_states(
        self,
        batch_size: int,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> list[Tensor]:
        """One zero state ``(B, H, d_k, d_v)`` per block, for episode starts."""
        return [block.memory.init_state(batch_size, device=device, dtype=dtype) for block in self.layers]

    def reset(self) -> None:
        """Episode boundary: drop carried states.

        The bank is stateless between calls, so this is a no-op marker: the
        caller discards its state list and creates fresh ones with
        ``init_states`` for the next episode.
        """
        return None

    def _layers(self, tensor: Tensor | None, rank: int, name: str) -> list[Tensor | None]:
        """Expand shared tensors or split an explicit leading bank-layer axis."""
        if tensor is None:
            return [None] * len(self.layers)
        if not isinstance(tensor, Tensor):
            raise ValueError(f"{name} must be a tensor, not an implicit list of sources.")
        if tensor.ndim == rank:
            return [tensor] * len(self.layers)
        if tensor.ndim == rank + 1 and tensor.shape[0] == len(self.layers):
            return list(tensor.unbind(0))
        raise ValueError(f"{name} must have rank {rank}, or rank {rank + 1} with first axis num_layers.")

    def _states(self, states, reference):
        if states is None:
            return self.init_states(reference.shape[0], device=reference.device)
        if len(states) != len(self.layers):
            raise ValueError(f"Expected {len(self.layers)} memory states.")
        expected = (reference.shape[0], self.config.num_heads, self.config.head_k_dim, self.config.head_v_dim)
        if any(s.shape != expected or s.device != reference.device for s in states):
            raise ValueError(f"Every state must have shape {expected} on the input device.")
        return states

    @staticmethod
    def _joined_mask(mask, extra_mask, source, extra):
        if extra is None:
            return mask
        if mask is None and extra_mask is None:
            return None
        if mask is None:
            mask = torch.zeros(source.shape[:2], dtype=torch.bool, device=source.device)
        if extra_mask is None:
            extra_mask = torch.zeros(extra.shape[:2], dtype=torch.bool, device=source.device)
        return torch.cat([mask, extra_mask], dim=1)

    def _prepare(
        self,
        query,
        key,
        value,
        query_padding_mask,
        kv_padding_mask,
        extra_tokens,
        extra_padding_mask,
        token_group_ids,
    ):
        """Validate all layers before reading/writing; never choose mode by identity."""
        core = self.layers[0].memory
        if self.input_mode == "tokens":
            # Identity is an entry contract, not a switch for initialization or math.
            if key is not value or query is not key:
                raise ValueError("tokens mode requires query, key and value to be the same tensor object.")
            for x, rank, name in (
                (key, 3, "key"),
                (extra_tokens, 3, "extra_tokens"),
                (kv_padding_mask, 2, "kv_padding_mask"),
                (query_padding_mask, 2, "query_padding_mask"),
                (extra_padding_mask, 2, "extra_padding_mask"),
                (token_group_ids, 1, "token_group_ids"),
            ):
                if x is not None and x.ndim != rank:
                    raise ValueError(f"tokens mode requires shared {name} with rank {rank}.")
            if query_padding_mask is None:
                query_padding_mask = kv_padding_mask
            if kv_padding_mask is None:
                kv_padding_mask = query_padding_mask
            if (
                query_padding_mask is not None
                and kv_padding_mask is not None
                and not torch.equal(query_padding_mask, kv_padding_mask)
            ):
                raise ValueError("tokens mode requires matching query and KV padding masks.")
        if not isinstance(query, Tensor) or query.ndim != 3 or query.shape[-1] != self.config.query_token_dim:
            raise ValueError("query must have shape (B,M,query_token_dim), without a bank-layer axis.")
        keys, values = self._layers(key, 3, "key"), self._layers(value, 3, "value")
        qpads = self._layers(query_padding_mask, 2, "query_padding_mask")
        kpads = self._layers(kv_padding_mask, 2, "kv_padding_mask")
        extras = self._layers(extra_tokens, 3, "extra_tokens")
        epads = self._layers(extra_padding_mask, 2, "extra_padding_mask")
        if token_group_ids is not None and self.config.num_token_groups is None:
            raise ValueError("Set num_token_groups before passing token_group_ids.")
        groups = self._layers(token_group_ids, 1, "token_group_ids")
        if extra_tokens is None and extra_padding_mask is not None:
            raise ValueError("extra_padding_mask requires extra_tokens.")
        reference = query
        for k, v, qpad, kpad, extra, epad in zip(keys, values, qpads, kpads, extras, epads, strict=True):
            core._validate_kv_sources(k, v)
            core._validate_qkv(query, k, v)
            if k.shape[0] != reference.shape[0] or k.device != reference.device or k.shape[1] == 0:
                raise ValueError("All layer K/V sources must match the query batch/device and be nonempty.")
            core._validate_padding_mask(kpad, k, "kv_padding_mask")
            core._validate_padding_mask(qpad, query, "query_padding_mask")
            if extra is not None:
                width = (
                    self.config.query_token_dim
                    if self.input_mode == "tokens"
                    else self.config.extra_token_dim
                )
                if (
                    extra.shape[0] != reference.shape[0]
                    or extra.device != reference.device
                    or extra.shape[-1] != width
                ):
                    raise ValueError(
                        "extra_tokens must match source batch/device and configured extra_token_dim."
                    )
                core._validate_padding_mask(epad, extra, "extra_padding_mask")

        cache = {}

        def augment(source, extra, kind):
            if extra is None:
                return source
            # Cache reuse only avoids repeated work, never changes source semantics.
            cache_key = (kind, id(source), id(extra))
            if cache_key not in cache:
                if self.input_mode == "tokens":
                    adapted = extra
                else:
                    if kind not in self.extra_adapters:
                        raise ValueError("Set extra_token_dim to use qkv_source extra_tokens.")
                    adapted = self.extra_adapters[kind](extra)
                cache[cache_key] = torch.cat([source, adapted], dim=1)
            return cache[cache_key]

        # Query extras enter once. Layer-specific extras after index 0 affect
        # only that layer's K/V writes; they never overwrite the evolving Q stream.
        q = augment(query, extras[0], "q")
        q_masks = [self._joined_mask(mask, epads[0], query, extras[0]) for mask in qpads]
        prepared = []
        for k, v, mask, extra, epad, ids in zip(keys, values, kpads, extras, epads, groups, strict=True):
            if self.input_mode == "tokens":
                augmented_k = q
                augmented_v = augmented_k
            else:
                augmented_k, augmented_v = augment(k, extra, "k"), augment(v, extra, "v")
            mask = self._joined_mask(mask, epad, k, extra)
            if ids is not None:
                if (
                    ids.ndim != 1
                    or ids.shape[0] != k.shape[1]
                    or ids.dtype != torch.long
                    or ids.device != k.device
                ):
                    raise ValueError("token_group_ids must be long (L,) on the source device.")
                if extra is not None:
                    group = int(ids.max().item()) + 1 if ids.numel() else 0
                    ids = torch.cat(
                        [ids, torch.full((extra.shape[1],), group, dtype=torch.long, device=k.device)]
                    )
                if self.config.num_token_groups is not None and (
                    ids.min() < 0 or ids.max() >= self.config.num_token_groups
                ):
                    raise ValueError("token_group_ids contains an out-of-range group, including extras.")
            elif self.config.num_token_groups is not None:
                raise ValueError("token_group_ids is required when num_token_groups is configured.")
            prepared.append((augmented_k, augmented_v, mask, ids))
        return q, q_masks, prepared

    @staticmethod
    def _select_output(result: MemoryBankOutput) -> Tensor:
        return result.readout if result.new_tokens is None else result.new_tokens

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        states: list[Tensor] | None = None,
        *,
        query_padding_mask: Tensor | None = None,
        kv_padding_mask: Tensor | None = None,
        extra_tokens: Tensor | None = None,
        extra_padding_mask: Tensor | None = None,
        token_group_ids: Tensor | None = None,
        compute_new_tokens: bool | None = None,
        return_details: bool = False,
    ) -> tuple[Tensor, list[Tensor]] | MemoryBankOutput:
        """Explicit Q/K/V with construction-time source routing.

        tokens: Q/K/V must be the SAME object (B,L,D). Each new_tokens stream
        supplies all three sources to the next layer.
        qkv_source: query is (B,M,Dq); K and V are independently shared
        (B,L,D) or layer-stacked (N,B,L,D). Only Q evolves between layers.
        Masks have shared (B,L) or layer-stacked (N,B,L) shapes, True=padding.
        Extras follow the same shared/layer convention; only layer 0 extras
        enter Q, while each layer receives its own extra K/V and write mask.
        output_mode only supplies the default FINAL output selection.
        """
        query, masks, sources = self._prepare(
            query,
            key,
            value,
            query_padding_mask,
            kv_padding_mask,
            extra_tokens,
            extra_padding_mask,
            token_group_ids,
        )
        states = self._states(states, query)
        if compute_new_tokens is None:
            compute_new_tokens = self.config.output_mode == "fuse_tokens"
        readouts, new_states = [], []
        for index, (block, state, mask, source) in enumerate(
            zip(self.layers, states, masks, sources, strict=True)
        ):
            k, v, kv_mask, ids = source
            if self.input_mode == "tokens":
                k = v = query
            query, readout, new_state = block(
                query=query,
                key=k,
                value=v,
                state=state,
                query_padding_mask=mask,
                kv_padding_mask=kv_mask,
                token_group_ids=ids,
                compute_new_tokens=compute_new_tokens or index < len(self.layers) - 1,
            )
            readouts.append(readout)
            new_states.append(new_state)
        result = MemoryBankOutput(query, readout, new_states, tuple(readouts))
        return result if return_details else (self._select_output(result), new_states)
