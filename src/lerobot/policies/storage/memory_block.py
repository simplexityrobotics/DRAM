#!/usr/bin/env python

"""Linear-attention memory block: memory core + optional intra-frame mixer.

Per call the block processes ONE frame of tokens, in this order (matching the
recurrent_dit GLA layer): (1) memory read/fuse/write via
``GatedDeltaRuleKernel`` (strictly past state), then (2) an optional standard
pre-norm ``nn.TransformerEncoderLayer`` over the current frame's tokens only.

Key design points:

- Every layer exposes raw (B,Q,H,dv) readout without any output transform.
  Optional new_tokens perform gated/norm/project/residual fusion, then the
  mixer; compute_new_tokens=False skips that entire branch and returns None,
  without changing reads or writes.
- In shared-token stacks, mixed outputs feed the NEXT layer's write sources,
  not the current layer's writes. In raw-source stacks only the query stream
  evolves: each layer writes independently projected raw K/V sources.
- ``token_group_ids`` (one group id per position) select a zero-initialized
  per-group bias on the memory write gate beta. Groups are generic: cameras,
  text, action tokens — all just groups.
- Padded tokens are suppressed from writing (zero beta in the core), are
  excluded from frame-decay pooling, and are masked out of the intra-frame
  attention. Frames whose tokens are ALL padded pass through exactly
  unchanged and never touch the state.
- Optional group-wise write-path compression (``MemoryWritePooler``): pool
  each group's tokens into a few summary slots used ONLY for memory writes;
  reads stay full-resolution and group identity survives compression.

The recurrent state is supplied and returned by the caller, so the block can
be dropped into any architecture that wants cross-frame memory. This block is
unrelated to any causal-conv block; it is the generic distillation of the
recurrent_dit ``GatedLinearAttentionLayer``.
"""

import torch
import torch.nn as nn
from torch import Tensor

from .configuration_storage import StorageMemoryConfig
from .memory_core import GatedDeltaRuleKernel

# sigmoid(-30) ~= 9e-14: padded frames/tokens effectively do not write.
WRITE_SUPPRESSION_LOGIT = -30.0


class MemoryWritePooler(nn.Module):
    """Perceiver-style pooler producing summary slots for the memory WRITE path."""

    def __init__(self, token_dim: int, num_queries: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        if num_queries <= 0:
            raise ValueError("num_queries must be positive.")
        self.num_queries = num_queries
        self.queries = nn.Parameter(torch.empty(1, num_queries, token_dim))
        nn.init.normal_(self.queries, std=0.02)
        self.query_norm = nn.LayerNorm(token_dim)
        self.memory_norm = nn.LayerNorm(token_dim)
        self.cross_attn = nn.MultiheadAttention(token_dim, num_heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(token_dim)
        self.ffn = nn.Sequential(
            nn.Linear(token_dim, token_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim * 4, token_dim),
        )

    def forward(self, tokens: Tensor, key_padding_mask: Tensor | None = None) -> Tensor:
        """tokens: (B, L, D) -> summary slots (B, Q, D)."""
        if tokens.dim() != 3:
            raise ValueError(f"MemoryWritePooler expects (B, L, D), got {tuple(tokens.shape)}")
        q = self.queries.expand(tokens.shape[0], -1, -1)
        kv = self.memory_norm(tokens)
        q = (
            q
            + self.cross_attn(
                self.query_norm(q),
                kv,
                kv,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )[0]
        )
        return q + self.ffn(self.ffn_norm(q))


class LinearAttentionMemoryBlock(nn.Module):
    """Memory core + optional intra-frame mixer, for one token stream."""

    def __init__(self, config: StorageMemoryConfig):
        super().__init__()
        self.config = config
        if config.memory_write_compress_queries is not None:
            raise ValueError(
                "The write pooler is no longer supported by the unified read/write interface; "
                "leave memory_write_compress_queries=None. Group beta biases remain supported."
            )
        self.memory = GatedDeltaRuleKernel(config)

        # Standard pre-norm transformer layer over one frame's tokens
        # (disabled blocks just pass the memory output through).
        if config.use_intra_frame_mixer:
            self.intra_frame = nn.TransformerEncoderLayer(
                d_model=self.memory.token_dim,
                nhead=config.num_heads,
                dim_feedforward=self.memory.token_dim * config.mlp_ratio,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )

        else:
            self.intra_frame = None

        # Optional zero-init per-group bias on the memory write gate beta:
        # lets training learn how strongly each token group writes into memory.
        self.beta_group_bias = (
            nn.Parameter(torch.zeros(config.num_token_groups))
            if config.num_token_groups is not None
            else None
        )

    def _mix(self, x: Tensor, padding_mask: Tensor | None) -> Tensor:
        if self.intra_frame is None:
            return x
        safe_mask = padding_mask
        if padding_mask is not None:
            safe_mask = padding_mask.clone()
            safe_mask[padding_mask.all(dim=1), 0] = False
        output = self.intra_frame(x, src_key_padding_mask=safe_mask)
        if padding_mask is not None:
            output = torch.where(padding_mask.bool().unsqueeze(-1), x, output)
        return output

    def _write_bias(self, key: Tensor, token_group_ids: Tensor | None) -> Tensor | None:
        """Validate group IDs and return the optional per-source write bias."""
        if self.beta_group_bias is not None:
            if token_group_ids is None or token_group_ids.shape != (key.shape[1],):
                raise ValueError("token_group_ids must have one group id per write position.")
            if token_group_ids.dtype != torch.long or token_group_ids.device != key.device:
                raise ValueError("token_group_ids must be long on the source device.")
            if token_group_ids.numel() and (
                token_group_ids.min() < 0 or token_group_ids.max() >= len(self.beta_group_bias)
            ):
                raise ValueError("token_group_ids contains an out-of-range group.")
        elif token_group_ids is not None:
            raise ValueError("Set num_token_groups before passing token_group_ids.")
        return None if self.beta_group_bias is None else self.beta_group_bias[token_group_ids][None, :, None]

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        state: Tensor,
        *,
        query_padding_mask: Tensor | None = None,
        kv_padding_mask: Tensor | None = None,
        token_group_ids: Tensor | None = None,
        compute_new_tokens: bool = True,
    ) -> tuple[Tensor | None, Tensor, Tensor]:
        """Explicit Q/K/V -> (new_tokens, raw readout, new_state).

        tokens requires one shared Q/K/V object and calls core(state=state, x=query).
        qkv_source additionally passes k_source/key and v_source/value.
        Mixer acts only AFTER fusion and is skipped when compute_new_tokens=False.
        """
        self.memory._validate_qkv(query, key, value)
        self.memory._validate_padding_mask(query_padding_mask, query, "query_padding_mask")
        if self.config.input_mode == "tokens" and not (query is key is value):
            raise ValueError("tokens block requires the same tensor object for Q/K/V.")
        separate = self.config.input_mode == "qkv_source"
        new_tokens, readout, new_state = self.memory(
            state=state,
            x=query,
            k_source=key if separate else None,
            v_source=value if separate else None,
            query_padding_mask=query_padding_mask,
            kv_padding_mask=kv_padding_mask,
            beta_logit_bias=self._write_bias(key, token_group_ids),
            compute_new_tokens=compute_new_tokens,
        )
        if new_tokens is not None:
            new_tokens = self._mix(new_tokens, query_padding_mask)
        return new_tokens, readout, new_state
