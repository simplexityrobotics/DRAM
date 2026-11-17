#!/usr/bin/env python

"""Configuration for the storage (recurrent memory) module.

Follows the RTCConfig embedding style: a plain dataclass that host policy
configs embed as an optional field, e.g. ``storage_config:
StorageMemoryConfig | None = None`` (the same way pi05 embeds
``rtc_config: RTCConfig | None = None``).
"""

from dataclasses import dataclass


@dataclass
class StorageMemoryConfig:
    """Configuration for a stack of gated delta-rule memory layers.

    The memory state of one layer is one associative matrix per attention
    head with shape ``(B, num_heads, head_k_dim, head_v_dim)``; a
    ``MemoryBank`` carries ``num_layers`` such states.

    Integration modes:
    - ``"fuse_tokens"``: memory readout is fused residually back into the
      host's token stream (type-I host: the host keeps its own token
      geometry; storage only enriches features).
    - ``"emit_slots"``: the bank emits raw ``(B, M, H, dv)`` reads through
      the stack's states; the policy adapter owns any output transform.
    """

    # Core geometry
    num_layers: int = 4  # Number of memory layers (one state matrix set per layer).
    # Construction-time parameterization AND bank routing, never a forward
    # signature switch. tokens: shared stream; qkv_source: evolving Q/raw K/V.
    input_mode: str = "tokens"
    # Width of query inputs and fused outputs, including learned queries.
    # Raw readout instead retains (num_heads, head_v_dim) as its last axes.
    query_token_dim: int = 1024
    # Input widths ONLY: int D means (D, D); a tuple specifies (Dk, Dv).
    # Neither form implies source identity. Both modes use explicit Q/K/V args.
    kv_input_dim: int | tuple[int, int] = 1024
    num_heads: int = 8  # Independent associative memory matrices per layer.
    head_k_dim: int = 64  # Key/query dim per head; state has head_k_dim rows.
    head_v_dim: int = 64  # Value dim per head; state has head_v_dim columns.

    # Write dynamics
    # Initial per-frame retention gamma in (0, 1); the gate is learned afterwards.
    initial_frame_decay: float = 0.95
    # Initial per-token/head write strength; None preserves Linear's random init.
    # Only initializes new parameters; loading a checkpoint restores its gates.
    initial_beta: float | None = None
    # sequential: ordered delta writes, automatically using FLA on CUDA when
    # installed, otherwise Qwen3-Next's PyTorch chunk kernel.
    # simultaneous: order-independent joint proximal update of the whole frame.
    update_mode: str = "simultaneous"  # "sequential" | "simultaneous"
    # Legacy/default: read history first. False reads the completed current-frame write.
    read_before_write: bool = True
    # Sequential writes: auto preserves legacy selection; fla requires the
    # CUDA-compatible FLA kernel, while torch forces the reference implementation.
    linear_attention_backend: str = "auto"  # "auto" | "torch" | "fla"

    # Integration
    output_mode: str = "fuse_tokens"  # "fuse_tokens" | "emit_slots"; independent of input_mode.
    # Number of fixed-length summary tokens emitted in "emit_slots" mode.
    # None = no learned queries; emit_slots then requires caller-provided queries.
    memory_slots: int | None = None

    # Optional raw extra-token width for qkv_source. The bank
    # adapts extras to Q/K/V SOURCE widths before the core's own projections.
    # None allocates no adapters; tokens mode retains same-width extras.
    extra_token_dim: int | None = None

    # Optional intra-frame mixer (one pre-norm TransformerEncoderLayer per block).
    # Read the selected memory state, add the query residual, then mix new_tokens. The
    # forward-only compute_new_tokens flag can skip fusion and this mixer.
    # Readouts are always available before residual/mixer, in both modes.
    # Shared-token block outputs also feed downstream layers' write inputs.
    use_intra_frame_mixer: bool = True
    mlp_ratio: int = 4  # FFN expansion ratio of the intra-frame mixer.
    dropout: float = 0.0  # Dropout inside the blocks.

    # Optional zero-init per-token-group bias on the memory write gate beta
    # (groups are generic: cameras, text, action tokens, ...). None disables
    # group biases; token_group_ids are then not required at call time.
    num_token_groups: int | None = None
    # Legacy serialized field. Blocks reject non-None values: write pooling is
    # not part of the unified read/write API. Independent of group beta biases.
    memory_write_compress_queries: int | None = None

    def __post_init__(self):
        if self.input_mode == "token":  # Accept the initial singular spelling on reload.
            self.input_mode = "tokens"
        if self.input_mode not in ("tokens", "qkv_source"):
            raise ValueError("input_mode must be 'tokens' or 'qkv_source'")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if type(self.query_token_dim) is not int or self.query_token_dim <= 0:
            raise ValueError("query_token_dim must be a positive integer")
        # JSON represents tuples as lists; accept the same geometry on reload.
        if isinstance(self.kv_input_dim, list):
            self.kv_input_dim = tuple(self.kv_input_dim)
        dims = self.kv_input_dim if isinstance(self.kv_input_dim, tuple) else (self.kv_input_dim,)
        if (isinstance(self.kv_input_dim, tuple) and len(dims) != 2) or any(
            type(dim) is not int or dim <= 0 for dim in dims
        ):
            raise ValueError(
                "kv_input_dim must be a positive integer or a pair of positive integers (Dk, Dv)"
            )
        if self.num_heads <= 0 or self.head_k_dim <= 0 or self.head_v_dim <= 0:
            raise ValueError("num_heads/head_k_dim/head_v_dim must be positive")
        if not 0.0 < self.initial_frame_decay < 1.0:
            raise ValueError("initial_frame_decay must be in (0, 1)")
        if self.initial_beta is not None and (
            not isinstance(self.initial_beta, (int, float)) or not 0.0 < self.initial_beta < 1.0
        ):
            raise ValueError("initial_beta must be in (0, 1), or None to preserve random initialization")
        if self.update_mode not in ("sequential", "simultaneous"):
            raise ValueError(f"update_mode must be 'sequential' or 'simultaneous', got {self.update_mode!r}")
        if type(self.read_before_write) is not bool:
            raise ValueError("read_before_write must be a boolean")
        if self.linear_attention_backend not in ("auto", "torch", "fla"):
            raise ValueError("linear_attention_backend must be 'auto', 'torch' or 'fla'")
        if self.update_mode == "simultaneous" and self.linear_attention_backend == "fla":
            raise ValueError("linear_attention_backend='fla' requires update_mode='sequential'")
        if self.input_mode == "tokens" and self.kv_source_dims != (
            self.query_token_dim,
            self.query_token_dim,
        ):
            raise ValueError("tokens input requires query_token_dim and both K/V input widths to match")
        if self.output_mode not in ("fuse_tokens", "emit_slots"):
            raise ValueError(f"output_mode must be 'fuse_tokens' or 'emit_slots', got {self.output_mode!r}")
        if self.extra_token_dim is not None:
            if type(self.extra_token_dim) is not int or self.extra_token_dim <= 0:
                raise ValueError("extra_token_dim must be a positive integer or None")
            if self.input_mode != "qkv_source":
                raise ValueError("extra_token_dim adapters require qkv_source")
        if self.memory_slots is not None and (type(self.memory_slots) is not int or self.memory_slots <= 0):
            raise ValueError("memory_slots must be a positive integer or None")
        if self.mlp_ratio <= 0:
            raise ValueError("mlp_ratio must be positive")
        if not 0.0 <= self.dropout <= 1.0:
            raise ValueError("dropout must be in [0, 1]")
        if self.num_token_groups is not None and (
            type(self.num_token_groups) is not int or self.num_token_groups <= 0
        ):
            raise ValueError("num_token_groups must be positive, or None to disable")
        if self.memory_write_compress_queries is not None and self.memory_write_compress_queries <= 0:
            raise ValueError("memory_write_compress_queries must be positive, or None to disable")

    @property
    def kv_source_dims(self) -> tuple[int, int]:
        """Resolve K/V widths without inferring the identity of their sources."""
        return (
            self.kv_input_dim
            if isinstance(self.kv_input_dim, tuple)
            else (self.kv_input_dim, self.kv_input_dim)
        )
