"""Static, export-friendly PyTorch implementation of BailingMoeV3 (bailing_hybrid).

Designed for Google LiteRT-LM (`litert-torch==0.10.0` + `ai-edge-quantizer==0.10.0`)
deployment on Android devices:
  - Zero `fla-core`, zero Triton, zero CUDA kernels, zero `trust_remote_code`.
  - All 24 layers preserved bit-accurately in static shapes for `torch.export`:
      * 18 Kimi Delta Attention (KDA) linear-attention layers (`lower_bound=-5`)
      *  6 Multi-Head Latent Attention (MLA) layers with interleaved RoPE & gate
      *  1 dense SwiGLU MLP layer (`layer 0`)
      * 23 128-expert / top-8 MoE layers (`layers 1..23`) lowered via indexed
        `F.embedding` (`TFL_EMBEDDING_LOOKUP`, natively INT4-quantizable and
        externalizable in `.litertlm` bundles) + micro-batched `torch.bmm`.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast


BAILING_DEFAULT_CONFIG: Dict[str, Any] = {
    "model_type": "bailing_hybrid",
    "architectures": ["BailingMoeV3ForCausalLM"],
    "vocab_size": 157184,
    "hidden_size": 1536,
    "intermediate_size": 4608,
    "moe_intermediate_size": 512,
    "moe_shared_expert_intermediate_size": 512,
    "num_hidden_layers": 24,
    "first_k_dense_replace": 1,
    "layer_group_size": 4,
    "num_attention_heads": 16,
    "num_key_value_heads": 16,
    "head_dim": 128,
    "q_lora_rank": 256,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "qk_head_dim": 192,
    "v_head_dim": 128,
    "gated_attention_proj_granularity_type": "head_wise",
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "n_group": 8,
    "topk_group": 4,
    "routed_scaling_factor": 2.5,
    "num_shared_experts": 1,
    "norm_topk_prob": True,
    "short_conv_kernel_size": 4,
    "kda_lower_bound": -5.0,
    "kda_safe_gate": True,
    "no_kda_lora": True,
    "rms_norm_eps": 1e-6,
    "rope_theta": 6000000.0,
    "rotary_dim": 64,
    "partial_rotary_factor": 0.5,
    "rope_interleave": True,
    "max_position_embeddings": 131072,
    "tie_word_embeddings": False,
    "pad_token_id": 156892,
    "eos_token_id": 156895,
    "bos_token_id": 156891,
}


def is_mla_layer(layer_idx: int, num_hidden_layers: int, layer_group_size: int) -> bool:
  """Matches `BailingMoeV3DecoderLayer` layer routing."""
  return (layer_idx + 1) % layer_group_size == 0 or layer_idx >= (
      num_hidden_layers // layer_group_size
  ) * layer_group_size


class BailingStaticConfig(PretrainedConfig):
  """HuggingFace-compatible config decorated with LiteRTLMCache hybrid metadata."""

  model_type = "bailing_hybrid"

  def __init__(
      self,
      *,
      moe_micro_batch: int = 4,
      **kwargs: Any,
  ):
    merged = dict(BAILING_DEFAULT_CONFIG)
    merged.update(kwargs)

    # Preserve raw KDA head_dim (128 in HF config.json), while exposing
    # `head_dim = qk_head_dim` (192) so `LiteRTLMCacheLayer` allocates the padded
    # MLA K/V cache shape `[1, H, S, 192]`.
    kda_head_dim = int(merged.pop("kda_head_dim", merged.get("head_dim", 128)))
    qk_head_dim = int(
        merged.get(
            "qk_head_dim",
            int(merged.get("qk_nope_head_dim", 128))
            + int(merged.get("qk_rope_head_dim", 64)),
        )
    )
    super().__init__(**merged)

    self.kda_head_dim = kda_head_dim
    self.qk_head_dim = qk_head_dim
    self.head_dim = qk_head_dim
    self.moe_micro_batch = int(moe_micro_batch)

    self.layer_types = [
        "full_attention"
        if is_mla_layer(i, self.num_hidden_layers, self.layer_group_size)
        else "linear_attention"
        for i in range(self.num_hidden_layers)
    ]

    # Exact `LiteRTLMConvCacheLayer` layout fields for 18 KDA layers:
    # conv_states: [B, 6144, 3], recurrent_states: [B, 16, 128, 128] (fp32).
    self.linear_num_key_heads = int(self.num_attention_heads)
    self.linear_key_head_dim = int(self.kda_head_dim)
    self.linear_num_value_heads = int(self.num_attention_heads)
    self.linear_value_head_dim = int(self.kda_head_dim)
    self.linear_conv_kernel_dim = int(self.short_conv_kernel_size)
    self.rope_type = "default"

  @classmethod
  def from_hf_json(
      cls, config_path: str, *, moe_micro_batch: int = 4, **overrides: Any
  ) -> "BailingStaticConfig":
    with open(config_path, "r", encoding="utf-8") as f:
      data = json.load(f)
    data.pop("auto_map", None)
    data.pop("quantization_config", None)
    data.pop("moe_micro_batch", None)
    data.update(overrides)
    return cls(moe_micro_batch=moe_micro_batch, **data)


class StaticAttentionCacheLayer:
  """Minimal static KV cache layer mirroring `LiteRTLMCacheLayer` for standalone tests."""

  def __init__(
      self,
      keys: torch.Tensor,
      values: torch.Tensor,
      *,
      k_ts_idx: int = 2,
      v_ts_idx: int = 3,
  ):
    self.keys = keys
    self.values = values
    self.k_ts_idx = k_ts_idx
    self.v_ts_idx = v_ts_idx
    self.layer_type = "full_attention"
    self.max_cache_len = keys.shape[k_ts_idx]

  def get_k_ts_idx(self) -> int:
    return self.k_ts_idx

  def get_v_ts_idx(self) -> int:
    return self.v_ts_idx

  def update(
      self,
      key_states: torch.Tensor,
      value_states: torch.Tensor,
      layer_idx: int,
      cache_kwargs: Optional[Dict[str, Any]] = None,
  ) -> Tuple[torch.Tensor, torch.Tensor]:
    del layer_idx
    cache_kwargs = cache_kwargs or {}
    cache_position = cache_kwargs["cache_position"]
    pos_idx = cache_position.reshape(-1).to(torch.long)

    k = key_states.to(self.keys.dtype)
    v = value_states.to(self.values.dtype)

    if self.k_ts_idx == 3:
      new_k = self.keys.index_copy(3, pos_idx, k.transpose(-2, -1))
    else:
      new_k = self.keys.index_copy(2, pos_idx, k)

    if self.v_ts_idx == 3:
      new_v = self.values.index_copy(3, pos_idx, v.transpose(-2, -1))
    else:
      new_v = self.values.index_copy(2, pos_idx, v)

    self.keys = new_k
    self.values = new_v
    return self.keys, self.values


class StaticConvCacheLayer:
  """Minimal static KDA state cache mirroring `LiteRTLMConvCacheLayer`."""

  def __init__(
      self,
      conv_states: torch.Tensor,
      recurrent_states: torch.Tensor,
  ):
    self.conv_states = conv_states
    self.recurrent_states = recurrent_states
    self.conv_kernel_size = conv_states.shape[-1]
    self.layer_type = "linear_attention"

  def update_conv_state(
      self,
      conv_states: torch.Tensor,
      state_idx: int = 0,
      valid_mask: Optional[torch.Tensor] = None,
      **kwargs: Any,
  ) -> torch.Tensor:
    del state_idx, kwargs
    seq_len = conv_states.shape[-1]
    if valid_mask is not None:
      mask = valid_mask.unsqueeze(0).unsqueeze(0) if valid_mask.dim() == 1 else valid_mask.unsqueeze(1)
      conv_states = conv_states * mask.to(conv_states.dtype)
    padded = torch.cat([self.conv_states, conv_states], dim=-1)
    if seq_len > 1 and valid_mask is not None:
      l_state = self.conv_kernel_size
      total_len = l_state + seq_len
      num_real = valid_mask.to(torch.float32).sum()
      row_idx = torch.arange(total_len, device=padded.device, dtype=torch.float32).unsqueeze(1)
      col_target = num_real + torch.arange(l_state, device=padded.device, dtype=torch.float32).unsqueeze(0)
      selector = (row_idx == col_target).to(padded.dtype)
      next_state = padded @ selector
    else:
      next_state = padded[:, :, -self.conv_kernel_size :]
    self.conv_states = next_state
    return self.conv_states

  def update_recurrent_state(
      self, recurrent_states: torch.Tensor, state_idx: int = 0, **kwargs: Any
  ) -> torch.Tensor:
    del state_idx, kwargs
    self.recurrent_states = recurrent_states.to(torch.float32)
    return self.recurrent_states


class StaticHybridCache:
  """Standalone hybrid cache used when running tests without `litert_torch`."""

  def __init__(
      self,
      config: BailingStaticConfig,
      *,
      batch_size: int = 1,
      cache_length: int = 128,
      dtype: torch.dtype = torch.float32,
      k_ts_idx: int = 2,
      v_ts_idx: int = 3,
      device: torch.device | str = "cpu",
  ):
    self.layers: List[Any] = []
    self._cache_position: Optional[torch.Tensor] = None
    self._valid_mask: Optional[torch.Tensor] = None

    k_shape = (
        (batch_size, config.num_key_value_heads, cache_length, config.qk_head_dim)
        if k_ts_idx == 2
        else (batch_size, config.num_key_value_heads, config.qk_head_dim, cache_length)
    )
    v_shape = (
        (batch_size, config.num_key_value_heads, cache_length, config.qk_head_dim)
        if v_ts_idx == 2
        else (batch_size, config.num_key_value_heads, config.qk_head_dim, cache_length)
    )
    conv_dim = (
        config.linear_num_key_heads * config.linear_key_head_dim * 2
        + config.linear_num_value_heads * config.linear_value_head_dim
    )
    conv_w = config.linear_conv_kernel_dim - 1

    for layer_type in config.layer_types:
      if layer_type == "full_attention":
        self.layers.append(
            StaticAttentionCacheLayer(
                torch.zeros(k_shape, dtype=dtype, device=device),
                torch.zeros(v_shape, dtype=dtype, device=device),
                k_ts_idx=k_ts_idx,
                v_ts_idx=v_ts_idx,
            )
        )
      else:
        self.layers.append(
            StaticConvCacheLayer(
                torch.zeros((batch_size, conv_dim, conv_w), dtype=dtype, device=device),
                torch.zeros(
                    (
                        batch_size,
                        config.linear_num_value_heads,
                        config.linear_key_head_dim,
                        config.linear_value_head_dim,
                    ),
                    dtype=torch.float32,
                    device=device,
                ),
            )
        )

  def set_cache_runtime_args(self, kwargs: Dict[str, Any]) -> None:
    self._cache_position = kwargs.get("cache_position")
    self._valid_mask = kwargs.get("valid_mask")

  def update(
      self,
      key_states: torch.Tensor,
      value_states: torch.Tensor,
      layer_idx: int,
      cache_kwargs: Optional[Dict[str, Any]] = None,
  ) -> Tuple[torch.Tensor, torch.Tensor]:
    merged_kwargs = dict(cache_kwargs or {})
    if merged_kwargs.get("cache_position") is None and self._cache_position is not None:
      merged_kwargs["cache_position"] = self._cache_position
    return self.layers[layer_idx].update(
        key_states, value_states, layer_idx, merged_kwargs
    )


class BailingStaticRMSNorm(nn.Module):
  def __init__(self, hidden_size: int, eps: float = 1e-6):
    super().__init__()
    self.weight = nn.Parameter(torch.ones(hidden_size))
    self.variance_epsilon = eps

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    x = hidden_states.to(torch.float32)
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + self.variance_epsilon)
    return (self.weight.to(torch.float32) * x).to(input_dtype)


class BailingStaticRotaryEmbedding(nn.Module):
  """Static RoPE matching `BailingMoeV3RotaryEmbedding` (`qk_rope_head_dim=64`)."""

  def __init__(self, dim: int, base: float = 6000000.0):
    super().__init__()
    self.dim = dim
    self.base = float(base)
    inv_freq = 1.0 / (
        self.base
        ** (torch.arange(0, self.dim, 2, dtype=torch.int64).to(torch.float32) / self.dim)
    )
    self.register_buffer("inv_freq", inv_freq, persistent=False)

  def forward(
      self, x_dtype: torch.dtype, position_ids: torch.Tensor
  ) -> Tuple[torch.Tensor, torch.Tensor]:
    # position_ids: [B, T]
    inv_freq_expanded = self.inv_freq[None, :, None].float().expand(
        position_ids.shape[0], -1, 1
    )
    pos_expanded = position_ids[:, None, :].float()
    freqs = (inv_freq_expanded @ pos_expanded).transpose(1, 2)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype=x_dtype), emb.sin().to(dtype=x_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
  half = x.shape[-1] // 2
  return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb_interleave(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
  """Interleaved RoPE (`rope_interleave=True`) matching `modeling_bailing_moe_v3.py`."""
  cos_u = cos.unsqueeze(1)
  sin_u = sin.unsqueeze(1)

  b, h, s, d = q.shape
  q_reord = q.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)

  bk, hk, sk, dk = k.shape
  k_reord = k.view(bk, hk, sk, dk // 2, 2).transpose(4, 3).reshape(bk, hk, sk, dk)

  q_embed = (q_reord * cos_u) + (_rotate_half(q_reord) * sin_u)
  k_embed = (k_reord * cos_u) + (_rotate_half(k_reord) * sin_u)
  return q_embed, k_embed


class BailingStaticMLP(nn.Module):
  def __init__(self, hidden_size: int, intermediate_size: int):
    super().__init__()
    self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
    self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
    self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _static_topk(x: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
  """Select top-k values and indices along the last dim via iterative argmax+mask (avoids STABLEHLO_SORT)."""
  n = x.shape[-1]
  ids = torch.arange(n, dtype=torch.int64, device=x.device).view(*([1] * (x.ndim - 1)), n)
  work = x
  neg_inf = x.new_full((), -1e9)
  vals: List[torch.Tensor] = []
  idxs: List[torch.Tensor] = []
  for _ in range(k):
    idx = torch.argmax(work, dim=-1, keepdim=True)
    val = torch.gather(work, dim=-1, index=idx)
    vals.append(val)
    idxs.append(idx)
    work = torch.where(ids == idx, neg_inf, work)
  return torch.cat(vals, dim=-1), torch.cat(idxs, dim=-1)


class BailingStaticGate(nn.Module):
  """Static, scatter-free top-k group-limited sigmoid router."""

  def __init__(self, config: BailingStaticConfig):
    super().__init__()
    self.top_k = int(config.num_experts_per_tok)
    self.num_experts = int(config.num_experts)
    self.n_group = int(config.n_group)
    self.topk_group = int(config.topk_group)
    self.gating_dim = int(config.hidden_size)
    self.routed_scaling_factor = float(config.routed_scaling_factor)

    self.weight = nn.Parameter(torch.empty((self.num_experts, self.gating_dim)))
    self.register_buffer("expert_bias", torch.zeros((self.num_experts,), dtype=torch.float32))
    self.register_buffer(
        "group_ids",
        torch.arange(self.n_group, dtype=torch.int64),
        persistent=False,
    )

  def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    x_flat = hidden_states.reshape(-1, self.gating_dim).to(torch.float32)
    logits = F.linear(x_flat, self.weight.to(torch.float32))
    scores = torch.sigmoid(logits)
    scores_for_routing = scores + self.expert_bias.to(torch.float32)

    num_tokens = x_flat.shape[0]
    experts_per_group = self.num_experts // self.n_group

    top2_vals, _ = _static_topk(
        scores_for_routing.view(num_tokens, self.n_group, experts_per_group), 2
    )
    group_scores = top2_vals.sum(dim=-1)
    _, group_idx = _static_topk(group_scores, self.topk_group)

    # Pure comparison instead of in-place `scatter_` so `torch.export` + TFLite stay clean.
    group_mask = (group_idx.unsqueeze(-1) == self.group_ids.view(1, 1, -1)).any(dim=1)
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(num_tokens, self.n_group, experts_per_group)
        .reshape(num_tokens, self.num_experts)
    )
    masked_scores = torch.where(
        score_mask,
        scores_for_routing,
        scores_for_routing.new_full((), -1e9),
    )
    _, topk_idx = _static_topk(masked_scores, self.top_k)

    gathered = torch.gather(scores, dim=1, index=topk_idx)
    if self.top_k > 1:
      topk_weight = gathered / (gathered.sum(dim=-1, keepdim=True) + 1e-20)
    else:
      topk_weight = gathered
    topk_weight = topk_weight * self.routed_scaling_factor
    return topk_idx, topk_weight


class BailingStaticSparseMoeBlock(nn.Module):
  """128-expert SwiGLU MoE backed by `nn.Embedding` (`TFL_EMBEDDING_LOOKUP`) tables."""

  def __init__(self, config: BailingStaticConfig):
    super().__init__()
    self.hidden_size = int(config.hidden_size)
    self.moe_intermediate_size = int(config.moe_intermediate_size)
    self.num_experts = int(config.num_experts)
    self.num_experts_per_tok = int(config.num_experts_per_tok)
    self.micro_batch = max(1, int(getattr(config, "moe_micro_batch", 4)))

    self.gate = BailingStaticGate(config)
    total_rows = self.num_experts * self.moe_intermediate_size

    # Packed expert weights: `[E * D_int, H]`. `down_emb` stores `down_proj.weight.T`
    # (`[E * D_int, H]`) so each active expert reads contiguous `[D_int, H]` slices.
    self.gate_emb = nn.Embedding(total_rows, self.hidden_size)
    self.up_emb = nn.Embedding(total_rows, self.hidden_size)
    self.down_emb = nn.Embedding(total_rows, self.hidden_size)

    self.register_buffer(
        "expert_row_offsets",
        torch.arange(self.moe_intermediate_size, dtype=torch.int32).view(1, 1, -1),
        persistent=False,
    )

    if config.num_shared_experts is not None and config.num_shared_experts > 0:
      self.shared_experts: Optional[BailingStaticMLP] = BailingStaticMLP(
          self.hidden_size,
          int(config.moe_shared_expert_intermediate_size) * int(config.num_shared_experts),
      )
    else:
      self.shared_experts = None

  def _eval_chunk(
      self,
      x_chunk: torch.Tensor,
      topk_idx_chunk: torch.Tensor,
      topk_w_chunk: torch.Tensor,
  ) -> torch.Tensor:
    m = x_chunk.shape[0]
    k = self.num_experts_per_tok
    d_int = self.moe_intermediate_size
    h = self.hidden_size

    row_ids = (
        topk_idx_chunk.to(torch.int32).unsqueeze(-1) * d_int + self.expert_row_offsets
    ).reshape(-1)

    w_gate = F.embedding(row_ids, self.gate_emb.weight).view(m * k, d_int, h)
    w_up = F.embedding(row_ids, self.up_emb.weight).view(m * k, d_int, h)

    x_rep = x_chunk.unsqueeze(1).expand(m, k, h).reshape(m * k, h, 1)
    gate_act = torch.bmm(w_gate, x_rep).squeeze(-1)
    up_act = torch.bmm(w_up, x_rep).squeeze(-1)
    hidden = F.silu(gate_act) * up_act

    w_down_t = F.embedding(row_ids, self.down_emb.weight).view(m * k, d_int, h)
    out_k = torch.bmm(hidden.unsqueeze(1), w_down_t).view(m, k, h)

    return (out_k * topk_w_chunk.to(out_k.dtype).unsqueeze(-1)).sum(dim=1)

  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    identity = hidden_states
    bsz, seq_len, h = hidden_states.shape
    topk_idx, topk_weight = self.gate(hidden_states)

    x_flat = hidden_states.reshape(-1, h)
    total_tokens = x_flat.shape[0]

    if total_tokens <= self.micro_batch:
      y_flat = self._eval_chunk(x_flat, topk_idx, topk_weight)
    else:
      chunks = []
      for start in range(0, total_tokens, self.micro_batch):
        end = min(start + self.micro_batch, total_tokens)
        chunks.append(
            self._eval_chunk(
                x_flat[start:end],
                topk_idx[start:end],
                topk_weight[start:end],
            )
        )
      y_flat = torch.cat(chunks, dim=0)

    y = y_flat.view(bsz, seq_len, h)
    if self.shared_experts is not None:
      y = y + self.shared_experts(identity)
    return y


class BailingStaticMultiLatentAttention(nn.Module):
  """Static Multi-Head Latent Attention (`layer_idx in {3, 7, 11, 15, 19, 23}`)."""

  def __init__(self, config: BailingStaticConfig, layer_idx: int):
    super().__init__()
    self.config = config
    self.layer_idx = layer_idx
    self.num_heads = int(config.num_attention_heads)
    self.q_lora_rank = int(config.q_lora_rank)
    self.kv_lora_rank = int(config.kv_lora_rank)
    self.qk_nope_head_dim = int(config.qk_nope_head_dim)
    self.qk_rope_head_dim = int(config.qk_rope_head_dim)
    self.qk_head_dim = int(config.qk_head_dim)
    self.v_head_dim = int(config.v_head_dim)
    self.scaling = float(self.qk_head_dim ** (-0.5))

    self.q_a_proj = nn.Linear(config.hidden_size, self.q_lora_rank, bias=False)
    self.q_a_layernorm = BailingStaticRMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
    self.q_b_proj = nn.Linear(
        self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False
    )

    self.kv_a_proj_with_mqa = nn.Linear(
        config.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=False
    )
    self.kv_a_layernorm = BailingStaticRMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
    self.kv_b_proj = nn.Linear(
        self.kv_lora_rank,
        self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
        bias=False,
    )

    self.g_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)
    self.dense = nn.Linear(
        self.num_heads * self.v_head_dim, config.hidden_size, bias=False
    )

  def forward(
      self,
      hidden_states: torch.Tensor,
      position_embeddings: Tuple[torch.Tensor, torch.Tensor],
      attention_mask: Optional[torch.Tensor],
      past_key_values: Optional[Any] = None,
      cache_position: Optional[torch.Tensor] = None,
  ) -> torch.Tensor:
    batch_size, seq_length, _ = hidden_states.shape

    q_states = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
    q_states = q_states.view(batch_size, seq_length, self.num_heads, self.qk_head_dim).transpose(1, 2)
    q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

    compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
    k_latent, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)

    kv_expanded = self.kv_b_proj(self.kv_a_layernorm(k_latent)).view(
        batch_size, seq_length, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
    ).transpose(1, 2)
    k_pass, value_states = torch.split(kv_expanded, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

    k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)
    cos, sin = position_embeddings
    q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)
    k_rot = k_rot.expand(batch_size, self.num_heads, seq_length, self.qk_rope_head_dim)

    query_states = torch.cat((q_pass, q_rot), dim=-1)
    key_states = torch.cat((k_pass, k_rot), dim=-1)

    if self.qk_head_dim != self.v_head_dim:
      value_states_padded = F.pad(value_states, (0, self.qk_head_dim - self.v_head_dim))
    else:
      value_states_padded = value_states

    k_ts_idx = 2
    v_ts_idx = 2
    if past_key_values is not None:
      layer_cache = past_key_values.layers[self.layer_idx]
      k_ts_idx = layer_cache.get_k_ts_idx() if hasattr(layer_cache, "get_k_ts_idx") else getattr(layer_cache, "k_ts_idx", 2)
      v_ts_idx = layer_cache.get_v_ts_idx() if hasattr(layer_cache, "get_v_ts_idx") else getattr(layer_cache, "v_ts_idx", 3)
      cached_k, cached_v = past_key_values.update(
          key_states,
          value_states_padded,
          self.layer_idx,
          {"sin": sin, "cos": cos, "cache_position": cache_position},
      )
    else:
      cached_k, cached_v = key_states, value_states_padded

    k_for_matmul = cached_k.transpose(-2, -1) if k_ts_idx == 2 else cached_k
    v_for_matmul = cached_v.transpose(-2, -1) if v_ts_idx == 3 else cached_v

    attn_weights = torch.matmul(query_states, k_for_matmul) * self.scaling
    if attention_mask is not None:
      kv_seq_len = k_for_matmul.shape[-1]
      causal_mask = attention_mask[:, :, :, :kv_seq_len].to(attn_weights.dtype)
      attn_weights = attn_weights + causal_mask

    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    attn_output = torch.matmul(attn_weights, v_for_matmul)
    attn_output = attn_output[..., : self.v_head_dim]
    attn_output = attn_output.transpose(1, 2).contiguous()

    gate = torch.sigmoid(self.g_proj(hidden_states).to(torch.float32)).to(hidden_states.dtype)
    attn_output = attn_output * gate.unsqueeze(-1)
    attn_output = attn_output.reshape(batch_size, seq_length, self.num_heads * self.v_head_dim)
    return self.dense(attn_output)


class BailingStaticKimiDeltaAttention(nn.Module):
  """Pure-PyTorch Kimi Delta Attention (KDA) matching `fla` `chunk_kda` / `fused_recurrent_kda`."""

  def __init__(self, config: BailingStaticConfig, layer_idx: int):
    super().__init__()
    self.config = config
    self.layer_idx = layer_idx
    self.hidden_size = int(config.hidden_size)
    self.head_dim = int(config.kda_head_dim)
    self.num_heads = int(config.num_attention_heads)
    self.conv_size = int(config.short_conv_kernel_size)
    self.lower_bound = float(config.kda_lower_bound)
    self.rms_norm_eps = float(config.rms_norm_eps)
    self.proj_size = self.num_heads * self.head_dim
    self.q_scale = float(self.head_dim ** -0.5)

    self.q_proj = nn.Linear(self.hidden_size, self.proj_size, bias=False)
    self.k_proj = nn.Linear(self.hidden_size, self.proj_size, bias=False)
    self.v_proj = nn.Linear(self.hidden_size, self.proj_size, bias=False)

    # Combined causal depthwise conv1d kernel (`[3 * proj_size, kernel_size]`).
    self.qkv_conv_weight = nn.Parameter(torch.empty((3 * self.proj_size, self.conv_size)))

    self.A_log = nn.Parameter(torch.empty((self.num_heads,), dtype=torch.float32))
    self.dt_bias = nn.Parameter(torch.empty((self.proj_size,), dtype=torch.float32))

    self.f_proj = nn.Linear(self.hidden_size, self.proj_size, bias=False)
    self.b_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
    self.g_proj = nn.Linear(self.hidden_size, self.proj_size, bias=False)

    self.o_norm_weight = nn.Parameter(torch.ones((self.head_dim,)))
    self.o_proj = nn.Linear(self.proj_size, self.hidden_size, bias=False)

  def _apply_short_conv(
      self,
      qkv_in: torch.Tensor,
      conv_state: torch.Tensor,
  ) -> torch.Tensor:
    # qkv_in: [B, 3 * proj_size, T], conv_state: [B, 3 * proj_size, kernel_size - 1]
    seq_len = qkv_in.shape[-1]
    padded = torch.cat([conv_state.to(qkv_in.dtype), qkv_in], dim=-1)
    w = self.qkv_conv_weight.to(qkv_in.dtype)
    acc = torch.zeros_like(qkv_in)
    for k_i in range(self.conv_size):
      acc = acc + padded[:, :, k_i : k_i + seq_len] * w[:, k_i : k_i + 1]
    return F.silu(acc)

  def forward(
      self,
      hidden_states: torch.Tensor,
      past_key_values: Optional[Any] = None,
      valid_mask: Optional[torch.Tensor] = None,
  ) -> torch.Tensor:
    bsz, seq_len, _ = hidden_states.shape

    q_raw = self.q_proj(hidden_states)
    k_raw = self.k_proj(hidden_states)
    v_raw = self.v_proj(hidden_states)
    qkv_in = torch.cat([q_raw, k_raw, v_raw], dim=-1).transpose(1, 2)

    if valid_mask is not None and seq_len > 1:
      mask_f = valid_mask.unsqueeze(1).to(qkv_in.dtype)
      qkv_in_masked = qkv_in * mask_f
    else:
      qkv_in_masked = qkv_in

    if past_key_values is not None:
      layer_cache = past_key_values.layers[self.layer_idx]
      conv_state = layer_cache.conv_states
      recurrent_state = layer_cache.recurrent_states.to(torch.float32)
    else:
      conv_state = torch.zeros(
          (bsz, 3 * self.proj_size, self.conv_size - 1),
          dtype=hidden_states.dtype,
          device=hidden_states.device,
      )
      recurrent_state = torch.zeros(
          (bsz, self.num_heads, self.head_dim, self.head_dim),
          dtype=torch.float32,
          device=hidden_states.device,
      )

    qkv_conv = self._apply_short_conv(qkv_in_masked, conv_state)
    if past_key_values is not None:
      layer_cache.update_conv_state(qkv_in_masked, self.layer_idx, valid_mask=valid_mask)

    q_c, k_c, v_c = torch.split(qkv_conv, self.proj_size, dim=1)
    q = q_c.transpose(1, 2).view(bsz, seq_len, self.num_heads, self.head_dim).to(torch.float32)
    k = k_c.transpose(1, 2).view(bsz, seq_len, self.num_heads, self.head_dim).to(torch.float32)
    v = v_c.transpose(1, 2).view(bsz, seq_len, self.num_heads, self.head_dim).to(torch.float32)

    # Exact `use_qk_l2norm_in_kernel=True` (`fla.modules.norm.l2norm`, eps=1e-6) + q scale
    q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * self.q_scale
    k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)

    # Exact `safe_gate=True, lower_bound=-5`: g = lower_bound * sigmoid(exp(A_log) * (f + dt_bias))
    f_raw = self.f_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).to(torch.float32)
    dt = self.dt_bias.view(1, 1, self.num_heads, self.head_dim).to(torch.float32)
    a_exp = self.A_log.view(1, 1, self.num_heads, 1).to(torch.float32).exp()
    g = self.lower_bound * torch.sigmoid(a_exp * (f_raw + dt))

    beta = torch.sigmoid(self.b_proj(hidden_states).to(torch.float32))

    # Float32 delta-rule recurrence (1 step on decode, T steps on prefill)
    state = recurrent_state
    outs: List[torch.Tensor] = []
    for t in range(seq_len):
      q_t = q[:, t]          # [B, H, K]
      k_t = k[:, t]          # [B, H, K]
      v_t = v[:, t]          # [B, H, V]
      g_t = g[:, t]          # [B, H, K]
      b_t = beta[:, t]       # [B, H]

      state_decayed = state * torch.exp(g_t).unsqueeze(-1)
      kv_mem = torch.matmul(k_t.unsqueeze(-2), state_decayed).squeeze(-2)
      delta = (v_t - kv_mem) * b_t.unsqueeze(-1)
      state_new = state_decayed + k_t.unsqueeze(-1) * delta.unsqueeze(-2)

      if valid_mask is not None and seq_len > 1:
        step_valid = (valid_mask[:, t].to(torch.float32) > 0.5).view(bsz, 1, 1, 1)
        state = torch.where(step_valid, state_new, state)
      else:
        state = state_new

      o_t = torch.matmul(q_t.unsqueeze(-2), state).squeeze(-2)
      outs.append(o_t)

    if past_key_values is not None:
      layer_cache.update_recurrent_state(state, self.layer_idx)

    o = torch.stack(outs, dim=1)  # [B, T, H, V]

    # Exact `FusedRMSNormGated(activation='sigmoid')`
    o_norm = o * torch.rsqrt((o * o).mean(dim=-1, keepdim=True) + self.rms_norm_eps)
    o_norm = o_norm * self.o_norm_weight.to(torch.float32)
    out_gate = torch.sigmoid(
        self.g_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim).to(torch.float32)
    )
    o_gated = (o_norm * out_gate).to(hidden_states.dtype).reshape(bsz, seq_len, self.proj_size)
    return self.o_proj(o_gated)


class BailingStaticDecoderLayer(nn.Module):
  def __init__(self, config: BailingStaticConfig, layer_idx: int):
    super().__init__()
    self.layer_idx = layer_idx
    self.attention_layer_type = config.layer_types[layer_idx]
    if self.attention_layer_type == "full_attention":
      self.attention: nn.Module = BailingStaticMultiLatentAttention(config, layer_idx)
    else:
      self.attention = BailingStaticKimiDeltaAttention(config, layer_idx)

    if layer_idx >= config.first_k_dense_replace and config.num_experts is not None:
      self.mlp: nn.Module = BailingStaticSparseMoeBlock(config)
    else:
      self.mlp = BailingStaticMLP(config.hidden_size, config.intermediate_size)

    self.input_layernorm = BailingStaticRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    self.post_attention_layernorm = BailingStaticRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

  def forward(
      self,
      hidden_states: torch.Tensor,
      position_embeddings: Tuple[torch.Tensor, torch.Tensor],
      attention_mask: Optional[torch.Tensor] = None,
      past_key_values: Optional[Any] = None,
      cache_position: Optional[torch.Tensor] = None,
      valid_mask: Optional[torch.Tensor] = None,
  ) -> torch.Tensor:
    residual = hidden_states
    normed = self.input_layernorm(hidden_states)

    if self.attention_layer_type == "full_attention":
      attn_out = self.attention(
          normed,
          position_embeddings=position_embeddings,
          attention_mask=attention_mask,
          past_key_values=past_key_values,
          cache_position=cache_position,
      )
    else:
      attn_out = self.attention(
          normed,
          past_key_values=past_key_values,
          valid_mask=valid_mask,
      )

    hidden_states = residual + attn_out
    residual = hidden_states
    hidden_states = residual + self.mlp(self.post_attention_layernorm(hidden_states))
    return hidden_states


class BailingStaticModel(nn.Module):
  def __init__(self, config: BailingStaticConfig):
    super().__init__()
    self.config = config
    self.word_embeddings = nn.Embedding(
        config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
    )
    self.layers = nn.ModuleList(
        [BailingStaticDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
    )
    self.norm = BailingStaticRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    self.rotary_emb = BailingStaticRotaryEmbedding(
        dim=int(config.qk_rope_head_dim), base=float(config.rope_theta)
    )

  def forward(
      self,
      input_ids: Optional[torch.Tensor] = None,
      inputs_embeds: Optional[torch.Tensor] = None,
      position_ids: Optional[torch.Tensor] = None,
      attention_mask: Optional[Any] = None,
      past_key_values: Optional[Any] = None,
      cache_position: Optional[torch.Tensor] = None,
      valid_mask: Optional[torch.Tensor] = None,
  ) -> Tuple[torch.Tensor, Any]:
    if inputs_embeds is None:
      assert input_ids is not None
      hidden_states = self.word_embeddings(input_ids)
    else:
      hidden_states = inputs_embeds

    bsz, seq_len = hidden_states.shape[:2]
    if position_ids is None:
      position_ids = torch.arange(seq_len, device=hidden_states.device, dtype=torch.int64).unsqueeze(0).expand(bsz, -1)

    if isinstance(attention_mask, dict):
      full_mask = attention_mask.get("full_attention")
    else:
      full_mask = attention_mask

    position_embeddings = self.rotary_emb(hidden_states.dtype, position_ids)

    for layer in self.layers:
      hidden_states = layer(
          hidden_states,
          position_embeddings=position_embeddings,
          attention_mask=full_mask,
          past_key_values=past_key_values,
          cache_position=cache_position,
          valid_mask=valid_mask,
      )

    hidden_states = self.norm(hidden_states)
    return hidden_states, past_key_values


class BailingStaticForCausalLM(nn.Module):
  """Static HF-compatible `CausalLMOutputWithPast` wrapper for `litert-torch`."""

  _can_compile_fullgraph = True
  _supports_attention_backend = True

  def __init__(self, config: BailingStaticConfig):
    super().__init__()
    self.config = config
    self.model = BailingStaticModel(config)
    self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

  def get_input_embeddings(self) -> nn.Module:
    return self.model.word_embeddings

  def set_input_embeddings(self, value: nn.Module) -> None:
    self.model.word_embeddings = value  # type: ignore[assignment]

  def get_output_embeddings(self) -> nn.Module:
    return self.lm_head

  def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.lm_head = new_embeddings  # type: ignore[assignment]

  def set_attn_implementation(self, implementation: str) -> None:
    self.config._attn_implementation = implementation

  def forward(
      self,
      input_ids: Optional[torch.Tensor] = None,
      inputs_embeds: Optional[torch.Tensor] = None,
      position_ids: Optional[torch.Tensor] = None,
      attention_mask: Optional[Any] = None,
      past_key_values: Optional[Any] = None,
      cache_position: Optional[torch.Tensor] = None,
      valid_mask: Optional[torch.Tensor] = None,
      use_cache: bool = True,
      **kwargs: Any,
  ) -> CausalLMOutputWithPast:
    del use_cache, kwargs
    if input_ids is not None and input_ids.ndim == 1:
      input_ids = input_ids.unsqueeze(0)
    if position_ids is not None and position_ids.ndim == 1:
      position_ids = position_ids.unsqueeze(0)

    if valid_mask is None and input_ids is not None and input_ids.shape[1] > 1:
      pad_id = getattr(self.config, "pad_token_id", None)
      if isinstance(pad_id, int) and pad_id >= 0:
        valid_mask = input_ids != pad_id

    hidden_states, updated_cache = self.model(
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        cache_position=cache_position,
        valid_mask=valid_mask,
    )
    logits = self.lm_head(hidden_states)
    return CausalLMOutputWithPast(logits=logits, past_key_values=updated_cache)


def _iter_safetensor_paths(model_dir: str) -> Tuple[Dict[str, str], List[str]]:
  index_path = os.path.join(model_dir, "model.safetensors.index.json")
  if os.path.exists(index_path):
    with open(index_path, "r", encoding="utf-8") as f:
      weight_map = json.load(f)["weight_map"]
    shards = sorted(set(weight_map.values()))
    return {k: os.path.join(model_dir, v) for k, v in weight_map.items()}, [
        os.path.join(model_dir, s) for s in shards
    ]
  single_path = os.path.join(model_dir, "model.safetensors")
  if os.path.exists(single_path):
    from safetensors import safe_open

    with safe_open(single_path, framework="pt", device="cpu") as sf:
      weight_map = {k: single_path for k in sf.keys()}
    return weight_map, [single_path]
  raise FileNotFoundError(
      f"No model.safetensors.index.json or model.safetensors found in {model_dir}"
  )


def _normalize_target_dtype(
    param: torch.Tensor, target_dtype: torch.dtype, keep_fp32: bool = False
) -> torch.Tensor:
  if keep_fp32:
    return param.to(torch.float32).contiguous()
  return param.to(target_dtype).contiguous()


def load_bailing_static_from_safetensors(
    model_dir: str,
    *,
    dtype: torch.dtype = torch.float32,
    moe_micro_batch: int = 4,
    config_overrides: Optional[Dict[str, Any]] = None,
) -> BailingStaticForCausalLM:
  """Loads `tablinum/Moon-Beam-8B-A1B` safetensors directly into `BailingStaticForCausalLM`."""
  from safetensors import safe_open

  cfg_path = os.path.join(model_dir, "config.json")
  config = BailingStaticConfig.from_hf_json(
      cfg_path, moe_micro_batch=moe_micro_batch, **(config_overrides or {})
  )
  model = BailingStaticForCausalLM(config).to(dtype)

  # Keep KDA float32 state-critical tensors & expert biases in float32.
  for layer in model.model.layers:
    if isinstance(layer.attention, BailingStaticKimiDeltaAttention):
      layer.attention.A_log.data = layer.attention.A_log.data.to(torch.float32)
      layer.attention.dt_bias.data = layer.attention.dt_bias.data.to(torch.float32)
    if isinstance(layer.mlp, BailingStaticSparseMoeBlock):
      layer.mlp.gate.expert_bias.data = layer.mlp.gate.expert_bias.data.to(torch.float32)

  weight_map, _ = _iter_safetensor_paths(model_dir)
  handles: Dict[str, Any] = {}
  try:
    def get_tensor(hf_key: str) -> torch.Tensor:
      shard_path = weight_map[hf_key]
      if shard_path not in handles:
        handles[shard_path] = safe_open(shard_path, framework="pt", device="cpu")
      return handles[shard_path].get_tensor(hf_key)

    with torch.no_grad():
      model.model.word_embeddings.weight.copy_(
          get_tensor("model.word_embeddings.weight").to(dtype)
      )
      model.model.norm.weight.copy_(get_tensor("model.norm.weight").to(dtype))
      model.lm_head.weight.copy_(get_tensor("lm_head.weight").to(dtype))

      for i, layer in enumerate(model.model.layers):
        p = f"model.layers.{i}"
        layer.input_layernorm.weight.copy_(get_tensor(f"{p}.input_layernorm.weight").to(dtype))
        layer.post_attention_layernorm.weight.copy_(
            get_tensor(f"{p}.post_attention_layernorm.weight").to(dtype)
        )

        if isinstance(layer.attention, BailingStaticMultiLatentAttention):
          attn = layer.attention
          attn.q_a_proj.weight.copy_(get_tensor(f"{p}.attention.q_a_proj.weight").to(dtype))
          attn.q_a_layernorm.weight.copy_(get_tensor(f"{p}.attention.q_a_layernorm.weight").to(dtype))
          attn.q_b_proj.weight.copy_(get_tensor(f"{p}.attention.q_b_proj.weight").to(dtype))
          attn.kv_a_proj_with_mqa.weight.copy_(
              get_tensor(f"{p}.attention.kv_a_proj_with_mqa.weight").to(dtype)
          )
          attn.kv_a_layernorm.weight.copy_(
              get_tensor(f"{p}.attention.kv_a_layernorm.weight").to(dtype)
          )
          attn.kv_b_proj.weight.copy_(get_tensor(f"{p}.attention.kv_b_proj.weight").to(dtype))
          attn.g_proj.weight.copy_(get_tensor(f"{p}.attention.g_proj.weight").to(dtype))
          attn.dense.weight.copy_(get_tensor(f"{p}.attention.dense.weight").to(dtype))
        else:
          attn = layer.attention
          attn.q_proj.weight.copy_(get_tensor(f"{p}.attention.q_proj.weight").to(dtype))
          attn.k_proj.weight.copy_(get_tensor(f"{p}.attention.k_proj.weight").to(dtype))
          attn.v_proj.weight.copy_(get_tensor(f"{p}.attention.v_proj.weight").to(dtype))
          attn.f_proj.weight.copy_(get_tensor(f"{p}.attention.f_proj.weight").to(dtype))
          attn.b_proj.weight.copy_(get_tensor(f"{p}.attention.b_proj.weight").to(dtype))
          attn.g_proj.weight.copy_(get_tensor(f"{p}.attention.g_proj.weight").to(dtype))
          attn.o_proj.weight.copy_(get_tensor(f"{p}.attention.o_proj.weight").to(dtype))
          attn.A_log.copy_(get_tensor(f"{p}.attention.A_log").to(torch.float32))
          attn.dt_bias.copy_(get_tensor(f"{p}.attention.dt_bias").to(torch.float32))
          attn.o_norm_weight.copy_(get_tensor(f"{p}.attention.o_norm.weight").to(dtype))

          qw = get_tensor(f"{p}.attention.q_conv1d.weight").squeeze(1).to(dtype)
          kw = get_tensor(f"{p}.attention.k_conv1d.weight").squeeze(1).to(dtype)
          vw = get_tensor(f"{p}.attention.v_conv1d.weight").squeeze(1).to(dtype)
          attn.qkv_conv_weight.copy_(torch.cat([qw, kw, vw], dim=0))

        if isinstance(layer.mlp, BailingStaticMLP):
          mlp = layer.mlp
          mlp.gate_proj.weight.copy_(get_tensor(f"{p}.mlp.gate_proj.weight").to(dtype))
          mlp.up_proj.weight.copy_(get_tensor(f"{p}.mlp.up_proj.weight").to(dtype))
          mlp.down_proj.weight.copy_(get_tensor(f"{p}.mlp.down_proj.weight").to(dtype))
        else:
          moe = layer.mlp
          moe.gate.weight.copy_(get_tensor(f"{p}.mlp.gate.weight").to(dtype))
          moe.gate.expert_bias.copy_(get_tensor(f"{p}.mlp.gate.expert_bias").to(torch.float32))
          if moe.shared_experts is not None:
            moe.shared_experts.gate_proj.weight.copy_(
                get_tensor(f"{p}.mlp.shared_experts.gate_proj.weight").to(dtype)
            )
            moe.shared_experts.up_proj.weight.copy_(
                get_tensor(f"{p}.mlp.shared_experts.up_proj.weight").to(dtype)
            )
            moe.shared_experts.down_proj.weight.copy_(
                get_tensor(f"{p}.mlp.shared_experts.down_proj.weight").to(dtype)
            )

          d_int = moe.moe_intermediate_size
          for e in range(moe.num_experts):
            r0 = e * d_int
            r1 = r0 + d_int
            moe.gate_emb.weight[r0:r1].copy_(
                get_tensor(f"{p}.mlp.experts.{e}.gate_proj.weight").to(dtype)
            )
            moe.up_emb.weight[r0:r1].copy_(
                get_tensor(f"{p}.mlp.experts.{e}.up_proj.weight").to(dtype)
            )
            moe.down_emb.weight[r0:r1].copy_(
                get_tensor(f"{p}.mlp.experts.{e}.down_proj.weight").transpose(0, 1).to(dtype)
            )
  finally:
    handles.clear()

  model.eval()
  return model


class BailingStreamingWeightsLoader:
  """On-demand FQN -> Tensor loader for Converter V2 (`meta`-device tracing)."""

  def __init__(self, model_dir: str, config: BailingStaticConfig, dtype: torch.dtype = torch.float32):
    self.model_dir = model_dir
    self.config = config
    self.dtype = dtype
    self.weight_map, _ = _iter_safetensor_paths(model_dir)
    self._handles: Dict[str, Any] = {}

  def _get(self, hf_key: str) -> torch.Tensor:
    from safetensors import safe_open

    shard_path = self.weight_map[hf_key]
    if shard_path not in self._handles:
      self._handles[shard_path] = safe_open(shard_path, framework="pt", device="cpu")
    return self._handles[shard_path].get_tensor(hf_key)

  @staticmethod
  def _strip_wrapper_prefix(name: str) -> str:
    for prefix in ("model.layers.", "model.word_embeddings.", "model.norm.", "lm_head."):
      if name.startswith(prefix):
        return name
    for wrap in ("static_model.", "module."):
      if name.startswith(wrap):
        return name[len(wrap) :]
    return name

  def __call__(self, name: str) -> torch.Tensor:
    fqn = self._strip_wrapper_prefix(name)

    if fqn == "model.word_embeddings.weight":
      return _normalize_target_dtype(self._get("model.word_embeddings.weight"), self.dtype)
    if fqn == "model.norm.weight":
      return _normalize_target_dtype(self._get("model.norm.weight"), self.dtype)
    if fqn == "lm_head.weight":
      return _normalize_target_dtype(self._get("lm_head.weight"), self.dtype)

    if fqn in self.weight_map:
      keep_fp32 = fqn.endswith(("A_log", "dt_bias", "expert_bias"))
      return _normalize_target_dtype(self._get(fqn), self.dtype, keep_fp32=keep_fp32)

    parts = fqn.split(".")
    # e.g. model.layers.{i}.attention.o_norm_weight or qkv_conv_weight
    if len(parts) >= 5 and parts[0] == "model" and parts[1] == "layers":
      idx = int(parts[2])
      sub = parts[3]
      tail = ".".join(parts[4:])
      hf_base = f"model.layers.{idx}.{sub}"

      if sub == "attention":
        if tail == "o_norm_weight":
          return _normalize_target_dtype(self._get(f"{hf_base}.o_norm.weight"), self.dtype)
        if tail == "qkv_conv_weight":
          qw = self._get(f"{hf_base}.q_conv1d.weight").squeeze(1)
          kw = self._get(f"{hf_base}.k_conv1d.weight").squeeze(1)
          vw = self._get(f"{hf_base}.v_conv1d.weight").squeeze(1)
          return torch.cat([qw, kw, vw], dim=0).to(self.dtype).contiguous()

      if sub == "mlp" and tail in ("gate_emb.weight", "up_emb.weight", "down_emb.weight"):
        n_exp = int(self.config.num_experts)
        if tail == "gate_emb.weight":
          chunks = [self._get(f"{hf_base}.experts.{e}.gate_proj.weight") for e in range(n_exp)]
          return torch.cat(chunks, dim=0).to(self.dtype).contiguous()
        if tail == "up_emb.weight":
          chunks = [self._get(f"{hf_base}.experts.{e}.up_proj.weight") for e in range(n_exp)]
          return torch.cat(chunks, dim=0).to(self.dtype).contiguous()
        chunks = [
            self._get(f"{hf_base}.experts.{e}.down_proj.weight").transpose(0, 1)
            for e in range(n_exp)
        ]
        return torch.cat(chunks, dim=0).to(self.dtype).contiguous()

    raise KeyError(f"Unmapped parameter FQN: {name}")

  def close(self) -> None:
    self._handles.clear()
