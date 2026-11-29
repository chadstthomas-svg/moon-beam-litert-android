"""Local CPU parity, safetensors roundtrip, and `torch.export` tests for `bailing_static.py`."""

from __future__ import annotations

import json
import os
import sys
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
  sys.path.insert(0, ROOT_DIR)

from bailing_static import (
    BailingStaticConfig,
    BailingStaticForCausalLM,
    BailingStaticGate,
    BailingStaticKimiDeltaAttention,
    BailingStaticMultiLatentAttention,
    BailingStaticRotaryEmbedding,
    BailingStaticSparseMoeBlock,
    BailingStreamingWeightsLoader,
    StaticHybridCache,
    apply_rotary_pos_emb_interleave,
    load_bailing_static_from_safetensors,
)


def _make_causal_mask(seq_len: int, cache_len: int, pos: torch.Tensor) -> torch.Tensor:
  c_pos = torch.arange(cache_len, dtype=pos.dtype).view(1, 1, 1, cache_len)
  q_pos = pos.view(1, 1, seq_len, 1)
  return torch.where(
      c_pos <= q_pos,
      torch.zeros((1,), dtype=torch.float32),
      torch.full((1,), -1e38, dtype=torch.float32),
  )


def _tiny_config(**overrides) -> BailingStaticConfig:
  base = dict(
      vocab_size=256,
      hidden_size=64,
      intermediate_size=96,
      moe_intermediate_size=32,
      moe_shared_expert_intermediate_size=32,
      num_hidden_layers=4,
      first_k_dense_replace=1,
      layer_group_size=4,
      num_attention_heads=4,
      num_key_value_heads=4,
      kda_head_dim=16,
      q_lora_rank=24,
      kv_lora_rank=32,
      qk_nope_head_dim=16,
      qk_rope_head_dim=8,
      qk_head_dim=24,
      v_head_dim=16,
      num_experts=8,
      num_experts_per_tok=2,
      n_group=4,
      topk_group=2,
      routed_scaling_factor=2.5,
      num_shared_experts=1,
      short_conv_kernel_size=4,
      kda_lower_bound=-5.0,
      rms_norm_eps=1e-6,
      rope_theta=6000000.0,
      rotary_dim=8,
      pad_token_id=0,
      eos_token_id=2,
      bos_token_id=1,
      moe_micro_batch=2,
  )
  base.update(overrides)
  return BailingStaticConfig(**base)


def test_gate_parity() -> None:
  torch.manual_seed(101)
  cfg = _tiny_config(hidden_size=64, num_experts=16, num_experts_per_tok=4, n_group=4, topk_group=2)
  gate = BailingStaticGate(cfg).eval()
  with torch.no_grad():
    gate.weight.normal_(std=0.2)
    gate.expert_bias.normal_(std=0.05)

  x = torch.randn(2, 7, 64)
  with torch.no_grad():
    got_idx, got_w = gate(x)

    # Exact reference from `modeling_bailing_moe_v3.BailingMoeV3Gate`
    x_flat = x.view(-1, 64)
    logits = F.linear(x_flat.float(), gate.weight.float())
    scores = torch.sigmoid(logits)
    scores_routing = scores + gate.expert_bias
    num_tokens = x_flat.shape[0]
    group_scores = scores_routing.view(num_tokens, cfg.n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
    group_idx = torch.topk(group_scores, k=cfg.topk_group, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_idx, 1)
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(num_tokens, cfg.n_group, cfg.num_experts // cfg.n_group)
        .reshape(num_tokens, -1)
    )
    masked_scores = scores_routing.masked_fill(~score_mask.bool(), float("-inf"))
    ref_idx = torch.topk(masked_scores, k=cfg.num_experts_per_tok, dim=-1)[1]
    ref_s = torch.gather(scores, dim=1, index=ref_idx)
    ref_w = (ref_s / (ref_s.sum(dim=-1, keepdim=True) + 1e-20)) * cfg.routed_scaling_factor

  assert torch.equal(got_idx, ref_idx), "Gate topk_idx mismatch!"
  diff = float((got_w - ref_w).abs().max().item())
  assert diff < 1e-6, f"Gate weight diff too large: {diff}"
  print(f"PASS test_gate_parity (max_abs_diff={diff:.3e})")


def test_moe_embedding_lookup_parity() -> None:
  torch.manual_seed(202)
  cfg = _tiny_config(hidden_size=48, moe_intermediate_size=24, num_experts=8, num_experts_per_tok=3, moe_micro_batch=2)
  moe = BailingStaticSparseMoeBlock(cfg).eval()
  with torch.no_grad():
    for p in moe.parameters():
      p.normal_(std=0.1)
    moe.gate.expert_bias.normal_(std=0.05)

  for t in (5, 1):
    x = torch.randn(1, t, 48)
    with torch.no_grad():
      got = moe(x)

      # Naive loop reference
      topk_idx, topk_w = moe.gate(x)
      x_flat = x.view(-1, 48)
      ref_out = torch.zeros_like(x_flat)
      d_int = cfg.moe_intermediate_size
      for tok_i in range(x_flat.shape[0]):
        xt = x_flat[tok_i : tok_i + 1]
        for k_i in range(cfg.num_experts_per_tok):
          e = int(topk_idx[tok_i, k_i].item())
          wg = moe.gate_emb.weight[e * d_int : (e + 1) * d_int]
          wu = moe.up_emb.weight[e * d_int : (e + 1) * d_int]
          wd = moe.down_emb.weight[e * d_int : (e + 1) * d_int].transpose(0, 1)
          h = F.silu(F.linear(xt, wg)) * F.linear(xt, wu)
          ref_out[tok_i : tok_i + 1] += topk_w[tok_i, k_i] * F.linear(h, wd)
      ref = ref_out.view_as(x) + moe.shared_experts(x)

    diff = float((got - ref).abs().max().item())
    assert diff < 1e-5, f"MoE T={t} diff too large: {diff}"
    print(f"PASS test_moe_embedding_lookup_parity T={t} (max_abs_diff={diff:.3e})")


def test_kda_prefill_and_decode_parity() -> None:
  torch.manual_seed(303)
  cfg = _tiny_config(hidden_size=64, num_attention_heads=4, kda_head_dim=16)
  kda = BailingStaticKimiDeltaAttention(cfg, layer_idx=0).eval()
  with torch.no_grad():
    for p in kda.parameters():
      p.normal_(std=0.1)
    kda.A_log.copy_(torch.log(torch.linspace(1.0, 4.0, cfg.num_attention_heads)))

  # Test padded prefill (`T=8`, 6 real + 2 pad) then 4 decode steps vs naive reference on the 10 real tokens
  real_x = torch.randn(1, 10, 64)
  padded_prefill = torch.cat([real_x[:, :6], torch.randn(1, 2, 64)], dim=1)
  valid_prefill = torch.tensor([[True] * 6 + [False] * 2], dtype=torch.bool)

  cache_stream = StaticHybridCache(cfg, cache_length=32)
  with torch.no_grad():
    out_p = kda(padded_prefill, past_key_values=cache_stream, valid_mask=valid_prefill)[:, :6]
    outs_d = []
    for t in range(6, 10):
      outs_d.append(kda(real_x[:, t : t + 1], past_key_values=cache_stream, valid_mask=None))
    got = torch.cat([out_p] + outs_d, dim=1)

    # Naive reference over unpadded sequence of length 10
    q_in = kda.q_proj(real_x).transpose(1, 2)
    k_in = kda.k_proj(real_x).transpose(1, 2)
    v_in = kda.v_proj(real_x).transpose(1, 2)
    ps = kda.proj_size
    w_q = kda.qkv_conv_weight[:ps].unsqueeze(1)
    w_k = kda.qkv_conv_weight[ps : 2 * ps].unsqueeze(1)
    w_v = kda.qkv_conv_weight[2 * ps :].unsqueeze(1)
    qc = F.silu(F.conv1d(F.pad(q_in, (3, 0)), w_q, groups=ps)).transpose(1, 2).view(1, 10, 4, 16)
    kc = F.silu(F.conv1d(F.pad(k_in, (3, 0)), w_k, groups=ps)).transpose(1, 2).view(1, 10, 4, 16)
    vc = F.silu(F.conv1d(F.pad(v_in, (3, 0)), w_v, groups=ps)).transpose(1, 2).view(1, 10, 4, 16)
    q = qc / torch.sqrt((qc * qc).sum(-1, keepdim=True) + 1e-6) * (16 ** -0.5)
    k = kc / torch.sqrt((kc * kc).sum(-1, keepdim=True) + 1e-6)
    f = kda.f_proj(real_x).view(1, 10, 4, 16) + kda.dt_bias.view(1, 1, 4, 16)
    g = -5.0 * torch.sigmoid(kda.A_log.view(1, 1, 4, 1).exp() * f)
    beta = torch.sigmoid(kda.b_proj(real_x))
    S = torch.zeros(1, 4, 16, 16)
    ref_o = torch.zeros_like(vc)
    for i in range(10):
      S = S * g[:, i, :, :, None].exp()
      kv_mem = (k[:, i, :, :, None] * S).sum(-2)
      S = S + (beta[:, i, :, None] * k[:, i])[:, :, :, None] * (vc[:, i] - kv_mem)[:, :, None, :]
      ref_o[:, i] = (q[:, i, :, :, None] * S).sum(-2)
    rms = ref_o * torch.rsqrt((ref_o * ref_o).mean(-1, keepdim=True) + cfg.rms_norm_eps) * kda.o_norm_weight
    gate = torch.sigmoid(kda.g_proj(real_x).view(1, 10, 4, 16))
    ref = kda.o_proj((rms * gate).reshape(1, 10, ps))

  diff = float((got - ref).abs().max().item())
  assert diff < 1e-4, f"KDA diff too large: {diff}"
  print(f"PASS test_kda_prefill_and_decode_parity (max_abs_diff={diff:.3e})")


def test_mla_prefill_and_decode_parity() -> None:
  torch.manual_seed(404)
  cfg = _tiny_config(hidden_size=64, num_attention_heads=4, num_key_value_heads=4)
  mla = BailingStaticMultiLatentAttention(cfg, layer_idx=3).eval()
  rope = BailingStaticRotaryEmbedding(cfg.qk_rope_head_dim, cfg.rope_theta)
  with torch.no_grad():
    for p in mla.parameters():
      p.normal_(std=0.1)

  cache_len = 24
  x = torch.randn(1, 12, 64)
  with torch.no_grad():
    pos_full = torch.arange(12).unsqueeze(0)
    cos_f, sin_f = rope(x.dtype, pos_full)
    ref = mla(
        x,
        position_embeddings=(cos_f, sin_f),
        attention_mask=_make_causal_mask(12, 12, pos_full[0]),
        past_key_values=None,
    )

    cache = StaticHybridCache(cfg, cache_length=cache_len)
    pos_p = torch.arange(8, dtype=torch.int32)
    cos_p, sin_p = rope(x.dtype, pos_p.unsqueeze(0))
    got_p = mla(
        x[:, :8],
        position_embeddings=(cos_p, sin_p),
        attention_mask=_make_causal_mask(8, cache_len, pos_p),
        past_key_values=cache,
        cache_position=pos_p,
    )
    decs = []
    for t in range(8, 12):
      pt = torch.tensor([t], dtype=torch.int32)
      ct, st = rope(x.dtype, pt.unsqueeze(0))
      decs.append(
          mla(
              x[:, t : t + 1],
              position_embeddings=(ct, st),
              attention_mask=_make_causal_mask(1, cache_len, pt),
              past_key_values=cache,
              cache_position=pt,
          )
      )
    got = torch.cat([got_p] + decs, dim=1)

  diff = float((got - ref).abs().max().item())
  assert diff < 1e-4, f"MLA diff too large: {diff}"
  print(f"PASS test_mla_prefill_and_decode_parity (max_abs_diff={diff:.3e})")


class _ExportWrapper(nn.Module):
  def __init__(self, lm: BailingStaticForCausalLM, cfg: BailingStaticConfig, cache_len: int):
    super().__init__()
    self.lm = lm
    self.cfg = cfg
    self.cache_len = cache_len

  def forward(
      self,
      tokens: torch.Tensor,
      input_pos: torch.Tensor,
      attention_mask: torch.Tensor,
      k3: torch.Tensor,
      v3: torch.Tensor,
      c0: torch.Tensor,
      r0: torch.Tensor,
      c1: torch.Tensor,
      r1: torch.Tensor,
      c2: torch.Tensor,
      r2: torch.Tensor,
  ):
    cache = StaticHybridCache(self.cfg, cache_length=self.cache_len, dtype=torch.float32)
    cache.layers[0].conv_states = c0
    cache.layers[0].recurrent_states = r0
    cache.layers[1].conv_states = c1
    cache.layers[1].recurrent_states = r1
    cache.layers[2].conv_states = c2
    cache.layers[2].recurrent_states = r2
    cache.layers[3].keys = k3
    cache.layers[3].values = v3

    out = self.lm(
        input_ids=tokens,
        position_ids=input_pos.unsqueeze(0),
        attention_mask=attention_mask,
        past_key_values=cache,
        cache_position=input_pos,
    )
    return (
        out.logits,
        cache.layers[3].keys,
        cache.layers[3].values,
        cache.layers[0].conv_states,
        cache.layers[0].recurrent_states,
    )


def test_full_model_prefill_decode_and_torch_export() -> None:
  torch.manual_seed(505)
  cfg = _tiny_config()
  lm = BailingStaticForCausalLM(cfg).eval()
  with torch.no_grad():
    for name, p in lm.named_parameters():
      if name.endswith("A_log"):
        p.copy_(torch.log(torch.linspace(1.0, 4.0, cfg.num_attention_heads)))
      elif "norm" in name:
        p.fill_(1.0)
      else:
        p.normal_(std=0.05)
    for layer in lm.model.layers:
      if hasattr(layer.mlp, "gate"):
        layer.mlp.gate.expert_bias.normal_(std=0.02)

  cache_len = 24
  tokens_full = torch.randint(3, 200, (1, 11), dtype=torch.int32)
  with torch.no_grad():
    cache_ref = StaticHybridCache(cfg, cache_length=cache_len)
    pos_full = torch.arange(11, dtype=torch.int32)
    ref_logits = lm(
        input_ids=tokens_full,
        position_ids=pos_full.unsqueeze(0),
        attention_mask=_make_causal_mask(11, cache_len, pos_full),
        past_key_values=cache_ref,
        cache_position=pos_full,
    ).logits

    cache_inc = StaticHybridCache(cfg, cache_length=cache_len)
    pos_p = torch.arange(8, dtype=torch.int32)
    l_p = lm(
        input_ids=tokens_full[:, :8],
        position_ids=pos_p.unsqueeze(0),
        attention_mask=_make_causal_mask(8, cache_len, pos_p),
        past_key_values=cache_inc,
        cache_position=pos_p,
    ).logits
    l_decs = []
    for t in range(8, 11):
      pt = torch.tensor([t], dtype=torch.int32)
      l_decs.append(
          lm(
              input_ids=tokens_full[:, t : t + 1],
              position_ids=pt.unsqueeze(0),
              attention_mask=_make_causal_mask(1, cache_len, pt),
              past_key_values=cache_inc,
              cache_position=pt,
          ).logits
      )
    got_logits = torch.cat([l_p] + l_decs, dim=1)

  diff = float((ref_logits - got_logits).abs().max().item())
  assert diff < 1e-4, f"Full model incremental diff too large: {diff}"

  # Verify clean `torch.export.export()` trace for BOTH prefill (T=8) and decode (T=1)
  wrapper = _ExportWrapper(lm, cfg, cache_len).eval()
  init_cache = StaticHybridCache(cfg, cache_length=cache_len)
  common_states = (
      init_cache.layers[3].keys,
      init_cache.layers[3].values,
      init_cache.layers[0].conv_states,
      init_cache.layers[0].recurrent_states,
      init_cache.layers[1].conv_states,
      init_cache.layers[1].recurrent_states,
      init_cache.layers[2].conv_states,
      init_cache.layers[2].recurrent_states,
  )
  ep_prefill = torch.export.export(
      wrapper,
      (
          tokens_full[:, :8],
          torch.arange(8, dtype=torch.int32),
          _make_causal_mask(8, cache_len, torch.arange(8, dtype=torch.int32)),
          *common_states,
      ),
  )
  assert len(list(ep_prefill.graph.nodes)) > 0

  ep_decode = torch.export.export(
      wrapper,
      (
          tokens_full[:, 8:9],
          torch.tensor([8], dtype=torch.int32),
          _make_causal_mask(1, cache_len, torch.tensor([8], dtype=torch.int32)),
          *common_states,
      ),
  )
  assert len(list(ep_decode.graph.nodes)) > 0
  print(f"PASS test_full_model_prefill_decode_and_torch_export (max_abs_diff={diff:.3e})")


def test_safetensors_loader_roundtrip() -> None:
  from safetensors.torch import save_file

  torch.manual_seed(606)
  cfg = _tiny_config()
  src = BailingStaticForCausalLM(cfg).eval()
  with torch.no_grad():
    for name, p in src.named_parameters():
      if name.endswith("A_log"):
        p.copy_(torch.log(torch.linspace(1.0, 4.0, cfg.num_attention_heads)))
      elif "norm" in name:
        p.fill_(1.0)
      else:
        p.normal_(std=0.05)
    for layer in src.model.layers:
      if hasattr(layer.mlp, "gate"):
        layer.mlp.gate.expert_bias.normal_(std=0.02)

  # Serialize using exact HuggingFace `tablinum/Moon-Beam-8B-A1B` tensor keys
  hf_tensors = {
      "model.word_embeddings.weight": src.model.word_embeddings.weight.detach().clone(),
      "model.norm.weight": src.model.norm.weight.detach().clone(),
      "lm_head.weight": src.lm_head.weight.detach().clone(),
  }
  for i, layer in enumerate(src.model.layers):
    p = f"model.layers.{i}"
    hf_tensors[f"{p}.input_layernorm.weight"] = layer.input_layernorm.weight.detach().clone()
    hf_tensors[f"{p}.post_attention_layernorm.weight"] = layer.post_attention_layernorm.weight.detach().clone()
    if isinstance(layer.attention, BailingStaticMultiLatentAttention):
      a = layer.attention
      for attr in ("q_a_proj", "q_a_layernorm", "q_b_proj", "kv_a_proj_with_mqa", "kv_a_layernorm", "kv_b_proj", "g_proj", "dense"):
        hf_tensors[f"{p}.attention.{attr}.weight"] = getattr(a, attr).weight.detach().clone()
    else:
      a = layer.attention
      for attr in ("q_proj", "k_proj", "v_proj", "f_proj", "b_proj", "g_proj", "o_proj"):
        hf_tensors[f"{p}.attention.{attr}.weight"] = getattr(a, attr).weight.detach().clone()
      hf_tensors[f"{p}.attention.A_log"] = a.A_log.detach().clone()
      hf_tensors[f"{p}.attention.dt_bias"] = a.dt_bias.detach().clone()
      hf_tensors[f"{p}.attention.o_norm.weight"] = a.o_norm_weight.detach().clone()
      ps = a.proj_size
      qw, kw, vw = torch.split(a.qkv_conv_weight.detach().clone(), ps, dim=0)
      hf_tensors[f"{p}.attention.q_conv1d.weight"] = qw.unsqueeze(1).contiguous()
      hf_tensors[f"{p}.attention.k_conv1d.weight"] = kw.unsqueeze(1).contiguous()
      hf_tensors[f"{p}.attention.v_conv1d.weight"] = vw.unsqueeze(1).contiguous()

    if hasattr(layer.mlp, "gate_emb"):
      m = layer.mlp
      hf_tensors[f"{p}.mlp.gate.weight"] = m.gate.weight.detach().clone()
      hf_tensors[f"{p}.mlp.gate.expert_bias"] = m.gate.expert_bias.detach().clone()
      if m.shared_experts is not None:
        for attr in ("gate_proj", "up_proj", "down_proj"):
          hf_tensors[f"{p}.mlp.shared_experts.{attr}.weight"] = getattr(m.shared_experts, attr).weight.detach().clone()
      d_int = m.moe_intermediate_size
      for e in range(m.num_experts):
        r0, r1 = e * d_int, (e + 1) * d_int
        hf_tensors[f"{p}.mlp.experts.{e}.gate_proj.weight"] = m.gate_emb.weight[r0:r1].detach().clone()
        hf_tensors[f"{p}.mlp.experts.{e}.up_proj.weight"] = m.up_emb.weight[r0:r1].detach().clone()
        hf_tensors[f"{p}.mlp.experts.{e}.down_proj.weight"] = m.down_emb.weight[r0:r1].transpose(0, 1).detach().clone().contiguous()
    else:
      m = layer.mlp
      for attr in ("gate_proj", "up_proj", "down_proj"):
        hf_tensors[f"{p}.mlp.{attr}.weight"] = getattr(m, attr).weight.detach().clone()

  with tempfile.TemporaryDirectory() as tmpdir:
    cfg_dict = cfg.to_dict()
    cfg_dict["head_dim"] = cfg.kda_head_dim
    with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as f:
      json.dump(cfg_dict, f)
    save_file(hf_tensors, os.path.join(tmpdir, "model.safetensors"))

    reloaded = load_bailing_static_from_safetensors(tmpdir, dtype=torch.float32, moe_micro_batch=cfg.moe_micro_batch)
    loader = BailingStreamingWeightsLoader(tmpdir, cfg, dtype=torch.float32)
    try:
      for pname, param in src.named_parameters():
        loaded_p = loader(pname)
        assert torch.allclose(param.detach(), loaded_p, atol=1e-7), f"Streaming mismatch on {pname}"
    finally:
      loader.close()

  toks = torch.tensor([[5, 19, 31, 47]], dtype=torch.int32)
  pos = torch.arange(4, dtype=torch.int32)
  mask = _make_causal_mask(4, 16, pos)
  with torch.no_grad():
    out1 = src(input_ids=toks, position_ids=pos.unsqueeze(0), attention_mask=mask, past_key_values=StaticHybridCache(cfg, cache_length=16), cache_position=pos).logits
    out2 = reloaded(input_ids=toks, position_ids=pos.unsqueeze(0), attention_mask=mask, past_key_values=StaticHybridCache(cfg, cache_length=16), cache_position=pos).logits
  diff = float((out1 - out2).abs().max().item())
  assert diff == 0.0, f"Roundtrip diff: {diff}"
  print(f"PASS test_safetensors_loader_roundtrip (max_abs_diff={diff:.3e})")


if __name__ == "__main__":
  test_gate_parity()
  test_moe_embedding_lookup_parity()
  test_kda_prefill_and_decode_parity()
  test_mla_prefill_and_decode_parity()
  test_full_model_prefill_decode_and_torch_export()
  test_safetensors_loader_roundtrip()
  print("ALL TESTS PASSED")
