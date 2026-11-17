#!/usr/bin/env python

"""Gated delta-rule memory core.

An associative-matrix recurrent memory layer, read/write decomposed: the
current frame's tokens query the PAST state (``q @ S``), the readout is fused
residually back into the tokens, and only then is the state updated with a
frame-level decay gate plus either sequential delta writes or a simultaneous
joint proximal update of the whole frame. The core performs NO
intra-frame token mixing — pair it with any intra-frame mixer (see
``LinearAttentionMemoryBlock``).

The layer is read/write decomposed so that training can unroll frames in a
python loop over a short window (TBPTT) while streaming inference carries the
state indefinitely — both paths call the module's ``forward``, so they are equivalent
by construction.

One execution interface: forward reads the old state by default, or the completed
current-frame write when read_before_write=False. Each frame is written once.
_project normalizes sources once and delegates to _project_query and
_project_write_inputs. All state/readout math stays in _read, _write and _fuse.
Shared tokens reuse one norm for Q/K/V; independent sources use separate norms.
The zero-initialized fusion output projection starts new_tokens at the input,
but raw readouts never pass through that projection.

Shapes: tokens ``(B, L, D)``; state ``(B, H, d_k, d_v)``.

Sequential updates retain the original ordered delta-rule math; simultaneous
updates remove write-order dependence without changing the recurrent state geometry.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from .configuration_storage import StorageMemoryConfig

try:
    # Exact chunked delta-rule reference implementation (pure PyTorch, fp32
    # internally), vendored from Hugging Face transformers' Qwen3-Next model.
    from transformers.models.qwen3_next.modeling_qwen3_next import (
        torch_chunk_gated_delta_rule,
    )
except ImportError:  # pragma: no cover
    # The simultaneous update does not depend on either sequential kernel.
    torch_chunk_gated_delta_rule = None

try:
    # Optional Triton chunk kernel (CUDA): identical math to the reference op
    # above. Automatically preferred for sequential CUDA writes when installed.
    from fla.ops.gated_delta_rule import (
        chunk_gated_delta_rule as _fla_chunk_gated_delta_rule,
    )
except ImportError:  # pragma: no cover
    _fla_chunk_gated_delta_rule = None


class _SeparateKVNorm(nn.Module):
    """Independent source norms; keep parameter names stable across API changes."""

    def __init__(self, key_dim: int, value_dim: int):
        super().__init__()
        self.source_dims = (key_dim, value_dim)
        self.key_norm = nn.LayerNorm(key_dim)
        self.value_norm = nn.LayerNorm(value_dim)

    def forward(self, key: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
        return self.key_norm(key), self.value_norm(value)


class GatedDeltaRuleKernel(nn.Module):
    """One gated delta-rule memory layer over a flat token stream."""

    def __init__(self, config: StorageMemoryConfig):
        """Args:
        config: StorageMemoryConfig with kv_input_dim, num_heads, head_k_dim,
            head_v_dim, initial_frame_decay and update_mode. The memory state has
            shape (B, num_heads, head_k_dim, head_v_dim). The frame gate is only
            one source of forgetting; current-frame writes also modify history.
            config.input_mode selects shared tokens or independent Q/K/V
            sources; input widths never determine source identity. Forward's
            compute_new_tokens flag controls residual fusion independently of
            output_mode. Readout and new_state are always returned.
        """
        super().__init__()
        self.config = config
        self.update_mode = config.update_mode
        self.read_before_write = config.read_before_write

        self.input_mode = config.input_mode
        key_source_dim, value_source_dim = config.kv_source_dims
        self.token_dim = config.query_token_dim
        write_gate_dim = key_source_dim if self.input_mode == "tokens" else key_source_dim + value_source_dim
        self.num_heads = config.num_heads
        self.head_k_dim = config.head_k_dim
        self.head_v_dim = config.head_v_dim
        kv_source_dims = config.kv_source_dims if self.input_mode == "qkv_source" else None
        self.kv_source_dims = kv_source_dims

        k_dim = self.num_heads * self.head_k_dim
        v_dim = self.num_heads * self.head_v_dim

        # Pre-norm: q/k/v/beta/gamma are projected from the normalized input,
        # while the fusion residual is added back to the RAW input — standard
        # pre-norm block style, so the residual stream is never normalized.
        self.in_norm = (
            nn.LayerNorm(self.token_dim) if kv_source_dims is None else _SeparateKVNorm(*kv_source_dims)
        )
        self.query_norm = nn.LayerNorm(self.token_dim) if self.input_mode == "qkv_source" else None

        # All queries, learned or supplied by a host, use this projection.
        self.q_proj = nn.Linear(self.token_dim, k_dim, bias=False)
        self.k_proj = nn.Linear(key_source_dim, k_dim, bias=False)
        self.v_proj = nn.Linear(value_source_dim, v_dim, bias=False)
        # Per-token write strength beta in (0, 1).
        self.beta_proj = nn.Linear(write_gate_dim, self.num_heads, bias=True)
        if config.initial_beta is not None:
            # Both input modes start with the requested beta, independent of
            # source content. Parameters remain trainable and checkpoint-compatible.
            nn.init.zeros_(self.beta_proj.weight)
            nn.init.constant_(
                self.beta_proj.bias, math.log(config.initial_beta / (1.0 - config.initial_beta))
            )
        # Input-dependent frame-level forgetting, Qwen3-Next style:
        #   gamma = exp(-exp(A_log) * softplus(a + dt_bias)),  a from mean-pooled tokens.
        # decay_proj is zero-initialized so gamma starts exactly at initial_frame_decay.
        self.decay_proj = nn.Linear(write_gate_dim, self.num_heads, bias=False)
        nn.init.zeros_(self.decay_proj.weight)
        self.A_log = nn.Parameter(torch.zeros(self.num_heads))
        # softplus(b) = -ln(gamma0)  =>  b = ln(expm1(-ln gamma0))
        init_b = math.log(math.expm1(-math.log(config.initial_frame_decay)))
        self.dt_bias = nn.Parameter(torch.full((self.num_heads,), float(init_b)))

        self.out_norm = nn.LayerNorm(v_dim)
        self.out_proj = nn.Linear(v_dim, self.token_dim, bias=False)
        # Zero-init => the fusion starts as an exact identity mapping.
        nn.init.zeros_(self.out_proj.weight)
        # GDN-style data-dependent output gate on the memory readout:
        # g = sigmoid(gate_proj(x)) per channel, applied to o before norm/proj,
        # so each token decides how much history to listen to. Bias starts at
        # zero (gate ~= 0.5); identity-at-init still comes from out_proj.
        self.gate_proj = nn.Linear(self.token_dim, v_dim, bias=True)
        nn.init.zeros_(self.gate_proj.bias)

    # -- state management ----------------------------------------------------
    def init_state(
        self,
        batch_size: int,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        """Return a zero memory state of shape (B, num_heads, d_k, d_v). Call on episode reset."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        return torch.zeros(
            batch_size,
            self.num_heads,
            self.head_k_dim,
            self.head_v_dim,
            device=device,
            dtype=dtype,
        )

    # -- projections and gates ------------------------------------------------
    def _project_query(self, x: Tensor) -> Tensor:
        """x: (B, L, D) -> q (B, L, H, d_k), with l2-normalized (read side)."""
        batch, num_tokens, _ = x.shape
        q = self.q_proj(x).view(batch, num_tokens, self.num_heads, self.head_k_dim)
        return F.normalize(q, p=2, dim=-1, eps=1e-6)

    def _project_write_inputs(
        self,
        x: Tensor | None = None,
        *,
        k_source: Tensor | None = None,
        v_source: Tensor | None = None,
        beta_logit_bias: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Normalized sources -> K/V and beta; no norms or state updates here.

        tokens uses the same normalized x for K, V and single-source beta.
        qkv_source uses separate normalized K/V and their two-source beta.
        """

        if self.input_mode == "tokens":
            key, value = (x, x)

        else:
            self._validate_input_mode(k_source, v_source)
            key, value = (k_source, v_source)

        self._validate_kv_sources(key, value)
        k = self.k_proj(key).view(key.shape[0], key.shape[1], self.num_heads, self.head_k_dim)
        v = self.v_proj(value).view(value.shape[0], value.shape[1], self.num_heads, self.head_v_dim)
        if self.input_mode == "tokens":
            logits = self.beta_proj(x)
        else:
            # Same parameter matrix/bias as before; avoid concatenating beta inputs.
            wk, wv = self.beta_proj.weight.split(self.config.kv_source_dims, dim=1)
            logits = F.linear(key, wk, self.beta_proj.bias) + F.linear(value, wv)

        if beta_logit_bias is not None:
            logits = logits + beta_logit_bias.to(device=logits.device, dtype=logits.dtype)
        if self.update_mode == "simultaneous":
            # Keep sigmoid in FP32 under AMP: BF16 can otherwise round beta to 1
            # before the odds conversion in _write. Preserve FP64 for diagnostics.
            logits = logits if logits.dtype == torch.float64 else logits.float()
        return F.normalize(k, p=2, dim=-1, eps=1e-6), v, logits.sigmoid()

    def _validate_input_mode(self, k_source: Tensor | None, v_source: Tensor | None) -> None:
        if self.input_mode == "tokens":
            if k_source is not None or v_source is not None:
                raise ValueError("tokens mode accepts only x; leave k_source and v_source=None.")
        elif k_source is None or v_source is None:
            raise ValueError("qkv_source mode requires both k_source and v_source.")

    def _validate_kv_sources(self, key: Tensor, value: Tensor) -> None:
        if not isinstance(key, Tensor) or not isinstance(value, Tensor):
            raise ValueError("K/V sources must be tensors.")
        if key.dim() != 3 or value.dim() != 3 or key.shape[:2] != value.shape[:2]:
            raise ValueError("Raw K/V must be (B, L, Dk)/(B, L, Dv) with matching batch and token lengths.")

        if (key.shape[-1], value.shape[-1]) != self.config.kv_source_dims:
            raise ValueError(f"Expected raw K/V widths {self.config.kv_source_dims}.")

        if key.device != value.device or key.dtype != value.dtype:
            raise ValueError("Raw K/V must have the same device and dtype.")

    @staticmethod
    def _validate_padding_mask(mask: Tensor | None, reference: Tensor, name: str) -> None:
        if mask is not None and (
            mask.dtype != torch.bool or mask.shape != reference.shape[:2] or mask.device != reference.device
        ):
            raise ValueError(
                f"{name} must be bool {tuple(reference.shape[:2])} on the source device; True=padding."
            )

    def _validate_qkv(self, query: Tensor, key: Tensor, value: Tensor) -> None:
        self._validate_kv_sources(key, value)
        if query.ndim != 3 or query.shape[-1] != self.token_dim:
            raise ValueError(f"query must be (B,Q,{self.token_dim}).")

        if query.shape[0] != key.shape[0] or query.device != key.device:
            raise ValueError("Q/K/V must have matching batch sizes and devices.")

        if query.shape[1] == 0 or key.shape[1] == 0:
            raise ValueError("Q/K/V must have nonempty token axes; use padding masks for empty observations.")

    def _validate_inputs(
        self,
        state,
        x,
        k_source,
        v_source,
        query_padding_mask,
        kv_padding_mask,
        beta_logit_bias,
    ) -> None:
        """Validate all sources before projections or memory updates."""
        self._validate_input_mode(k_source, v_source)
        if not isinstance(x, Tensor) or x.ndim != 3 or x.shape[-1] != self.token_dim:
            raise ValueError(f"x must be (B,Q,{self.token_dim}).")
        key, value = (x, x) if self.input_mode == "tokens" else (k_source, v_source)
        self._validate_qkv(x, key, value)
        self._validate_padding_mask(query_padding_mask, x, "query_padding_mask")
        self._validate_padding_mask(kv_padding_mask, key, "kv_padding_mask")
        if state.shape != (x.shape[0], self.num_heads, self.head_k_dim, self.head_v_dim):
            raise ValueError("State geometry does not match the source batch and memory heads.")
        if state.device != x.device:
            raise ValueError("State and sources must share a device.")
        if beta_logit_bias is not None:
            target = (*key.shape[:2], self.num_heads)
            if not isinstance(beta_logit_bias, Tensor):
                raise ValueError("beta_logit_bias must be a tensor broadcastable to (B,L,H).")
            try:
                shape = torch.broadcast_shapes(beta_logit_bias.shape, target)
            except RuntimeError as exc:
                raise ValueError("beta_logit_bias must broadcast to (B,L,H).") from exc
            if shape != target:
                raise ValueError("beta_logit_bias must broadcast to (B,L,H) without adding axes.")

    def _project(
        self,
        x: Tensor,
        *,
        k_source: Tensor | None = None,
        v_source: Tensor | None = None,
        kv_padding_mask: Tensor | None = None,
        beta_logit_bias: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Prepare raw sources once, then call query/write projection helpers.

        Returns (q, k, v, beta, gamma), all computed on every call.
        No state or readout is processed.
        """

        if self.input_mode == "tokens":
            normed = self.in_norm(x)
            q = self._project_query(normed)
            k, v, beta = self._project_write_inputs(normed, beta_logit_bias=beta_logit_bias)

        else:
            q = self._project_query(self.query_norm(x))
            normed_k, normed_v = self.in_norm(k_source, v_source)
            k, v, beta = self._project_write_inputs(
                k_source=normed_k, v_source=normed_v, beta_logit_bias=beta_logit_bias
            )
            normed = torch.cat([normed_k, normed_v], dim=-1)

        gamma = self._frame_decay(normed, token_mask=None if kv_padding_mask is None else ~kv_padding_mask)
        return q, k, v, beta, gamma

    def _frame_decay(self, x: Tensor, token_mask: Tensor | None = None) -> Tensor:
        """Return per-frame retention gamma (B, H), pooling only valid tokens.

        Args:
            x: Normalized tokens with shape (B, L, D).
            token_mask: Optional boolean mask with shape (B, P), where True marks
                a valid token. Padded tokens are excluded from the pooled input
                used to predict the decay.
        """
        if token_mask is None:
            pooled = x.mean(dim=1)
        else:
            if token_mask.shape != x.shape[:2]:
                raise ValueError(
                    f"token_mask must have shape {tuple(x.shape[:2])}, got {tuple(token_mask.shape)}."
                )
            mask = token_mask.to(device=x.device, dtype=x.dtype).unsqueeze(-1)
            pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)

        a = self.decay_proj(pooled)
        log_decay = -self.A_log.exp() * F.softplus(a + self.dt_bias)
        return log_decay.exp()

    # -- memory primitives ----------------------------------------------------
    def _read(self, q: Tensor, state: Tensor) -> Tensor:
        """Query the selected state. q: (B,L,H,d_k), state: (B,H,d_k,d_v)."""
        q = q * (self.head_k_dim**-0.5)
        return torch.einsum("bphk,bhkv->bphv", q.float(), state)

    def _write(self, state: Tensor, k: Tensor, v: Tensor, beta: Tensor, gamma: Tensor) -> Tensor:
        """Decay once per frame, then update jointly or in token order.

        Simultaneous solves min_S 0.5||S-S0||^2 + 0.5 sum_i w_i||k_i S-v_i||^2,
        where S0=gamma*state and w=beta/(1-beta). For a unit key, one-token
        updates match sequential delta writes (below the beta cap of 0.99).
        No token-count normalization is applied. Padding arrives with beta=0.
        """
        if self.update_mode == "simultaneous":
            # Disable autocast for Gram/residual products AND the SPD solve, not
            # just the solver. Carry FP32 states even when projections use BF16.
            # Preserve explicit FP64 inputs for numerical/gradient checks.
            dtype = torch.float64 if state.dtype == torch.float64 else torch.float32
            # Trainers/PI05 enable TF32 globally. Autocast=False alone does not
            # prevent reduced-precision dot products from spoiling the Gram's
            # positive definiteness. Restore the host setting even on failure.
            matmul_precision = torch.get_float32_matmul_precision()
            try:
                if state.is_cuda:
                    torch.set_float32_matmul_precision("highest")
                with torch.autocast(device_type=state.device.type, enabled=False):
                    s0 = state.to(dtype) * gamma.to(dtype)[..., None, None]
                    keys = k.to(dtype).transpose(1, 2)  # (B,H,L,dk)
                    values = v.to(dtype).transpose(1, 2)  # (B,H,L,dv)
                    # Bound odds at 99: near-unit beta with hundreds of
                    # collinear keys otherwise makes even FP32 Gram sums ill-conditioned.
                    strength = beta.to(dtype).transpose(1, 2).clamp(max=0.99)
                    weight = (strength / (1 - strength)).unsqueeze(-1)
                    kt = keys.transpose(-1, -2)
                    gram = kt @ (weight * keys)  # (B,H,dk,dk)
                    # Remove floating-point asymmetry before Cholesky.
                    gram = 0.5 * (gram + gram.transpose(-1, -2))
                    system = gram + torch.eye(self.head_k_dim, device=state.device, dtype=dtype)
                    rhs = kt @ (weight * (values - keys @ s0))
                    factor = torch.linalg.cholesky(system)
                    return s0 + torch.cholesky_solve(rhs, factor)
            finally:
                if state.is_cuda:
                    torch.set_float32_matmul_precision(matmul_precision)

        # Sequential mode retains the original math/dtype handling. No broad
        # exception fallback: kernel failures must not silently change execution.
        backend = self.config.linear_attention_backend
        if backend == "fla":
            if _fla_chunk_gated_delta_rule is None:
                raise ImportError(
                    "linear_attention_backend='fla' requires flash-linear-attention. "
                    "Install it in the active training environment."
                )
            if not k.is_cuda:
                raise ValueError("linear_attention_backend='fla' requires a CUDA-compatible device.")
        decayed = gamma.to(state.dtype).view(-1, self.num_heads, 1, 1) * state
        if backend != "torch" and _fla_chunk_gated_delta_rule is not None and k.is_cuda:
            # The Triton kernel requires uniform dtypes; under autocast k/v/beta
            # are bf16 while the state stays fp32, so cast everything to fp32
            # (matching what the reference op computes in internally).
            k32, v32, beta32 = k.float(), v.float(), beta.float()
            _, new_state = _fla_chunk_gated_delta_rule(
                k32,
                k32,
                v32,
                torch.zeros_like(beta32),
                beta32,
                initial_state=decayed,
                output_final_state=True,
            )
        else:
            if torch_chunk_gated_delta_rule is None:
                raise ImportError(
                    "Sequential writes without a CUDA FLA kernel require transformers >= 4.57 "
                    "with Qwen3-Next's torch_chunk_gated_delta_rule."
                )
            # The reference casts inputs to fp32, but its matmuls still inherit
            # outer autocast unless explicitly disabled here.
            with torch.autocast(device_type=state.device.type, enabled=False):
                _, new_state = torch_chunk_gated_delta_rule(
                    k, k, v, torch.zeros_like(beta), beta, initial_state=decayed, output_final_state=True
                )
        return new_state

    def _fuse(self, query: Tensor, readout: Tensor) -> Tensor:
        """
        Original gated residual fusion
        The raw head readout is gated BEFORE output norm/projection. None of
        these operations belongs to the independently returned raw readout.
        """
        batch, num_tokens = query.shape[:2]
        o = readout.reshape(batch, num_tokens, self.num_heads * self.head_v_dim).to(query.dtype)
        o = o * torch.sigmoid(self.gate_proj(query))
        return query + self.out_proj(self.out_norm(o))

    def forward(
        self,
        state: Tensor,
        x: Tensor,
        *,
        k_source: Tensor | None = None,
        v_source: Tensor | None = None,
        query_padding_mask: Tensor | None = None,
        kv_padding_mask: Tensor | None = None,
        beta_logit_bias: Tensor | None = None,
        compute_new_tokens: bool = True,
    ) -> tuple[Tensor | None, Tensor, Tensor]:
        """Read/write in configured order; return (new_tokens, raw_readout, new_state).

        tokens uses x alone; qkv_source reads x and writes separate K/V.
        compute_new_tokens=False skips fusion only, never reading or writing.
        beta_logit_bias optionally adjusts write strength before sigmoid.
        """
        self._validate_inputs(
            state,
            x,
            k_source,
            v_source,
            query_padding_mask,
            kv_padding_mask,
            beta_logit_bias,
        )
        q, k, v, beta, gamma = self._project(
            x,
            k_source=k_source,
            v_source=v_source,
            kv_padding_mask=kv_padding_mask,
            beta_logit_bias=beta_logit_bias,
        )
        if self.read_before_write:
            readout = self._read(q, state)
            if query_padding_mask is not None:
                readout = readout.masked_fill(query_padding_mask[..., None, None], 0)
            new_tokens = None
            if compute_new_tokens:
                new_tokens = self._fuse(x, readout)
                if query_padding_mask is not None:
                    new_tokens = torch.where(query_padding_mask.unsqueeze(-1), x, new_tokens)
            if kv_padding_mask is not None:
                beta = beta.masked_fill(kv_padding_mask.unsqueeze(-1), 0)
            new_state = self._write(state, k, v, beta, gamma)
            if kv_padding_mask is not None:
                has_writes = (~kv_padding_mask).any(dim=1).view(-1, 1, 1, 1)
                new_state = torch.where(has_writes, new_state, state)
        else:
            if kv_padding_mask is not None:
                beta = beta.masked_fill(kv_padding_mask.unsqueeze(-1), 0)
            new_state = self._write(state, k, v, beta, gamma)
            if kv_padding_mask is not None:
                has_writes = (~kv_padding_mask).any(dim=1).view(-1, 1, 1, 1)
                new_state = torch.where(has_writes, new_state, state)
            readout = self._read(q, new_state)
            if query_padding_mask is not None:
                readout = readout.masked_fill(query_padding_mask[..., None, None], 0)
            new_tokens = None
            if compute_new_tokens:
                new_tokens = self._fuse(x, readout)
                if query_padding_mask is not None:
                    new_tokens = torch.where(query_padding_mask.unsqueeze(-1), x, new_tokens)
        return new_tokens, readout, new_state
