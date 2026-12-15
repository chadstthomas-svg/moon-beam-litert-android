#!/usr/bin/env python3
"""Export `tablinum/Moon-Beam-8B-A1B` (`bailing_hybrid`) to `.litertlm` for Android
and upload the quantized bundle + Kotlin integration card to Hugging Face.

IMPORTANT:
  `litert-torch==0.10.0` depends on `litert-converter==0.5.*`, which only ships
  Linux `x86_64` (`manylinux_2_27_x86_64`) and macOS ARM64 (`macosx_12_0_arm64`)
  wheels. Run `--dry-run-preflight` anywhere (including Windows ARM64) to verify
  environment/auth, and run the actual conversion in Google Colab High-RAM or on
  a `>= 48-64 GB` Linux `x86_64` / Apple Silicon host.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import importlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from bailing_static import (
    BailingStaticConfig,
    BailingStaticForCausalLM,
    BailingStreamingWeightsLoader,
    StaticHybridCache,
    load_bailing_static_from_safetensors,
)


SUPPORTED_QUANT_RECIPES = (
    "dynamic_wi4_afp32",
    "dynamic_wi4b32_afp32",
    "dynamic_wi8_afp32",
    "weight_only_wi4_afp32",
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="Export Moon-Beam-8B-A1B to quantized Android .litertlm and upload to Hugging Face."
  )
  parser.add_argument(
      "--source-repo",
      default="tablinum/Moon-Beam-8B-A1B",
      help="Source Hugging Face SafeTensors repository ID.",
  )
  parser.add_argument(
      "--local-model-dir",
      default=None,
      help="Optional local checkpoint directory (skips HF download).",
  )
  parser.add_argument(
      "--output-dir",
      default="./out_moonbeam_litert",
      help="Directory where `model.litertlm`, `README.md`, and `export_manifest.json` are written.",
  )
  parser.add_argument(
      "--target-repo",
      default="chadstthomas/Moon-Beam-8B-A1B-LiteRT",
      help="Target Hugging Face repository ID for upload.",
  )
  parser.add_argument(
      "--prefill-lengths",
      default="32",
      help="Comma-separated static prefill chunk lengths (default: 32).",
  )
  parser.add_argument(
      "--cache-length",
      type=int,
      default=2048,
      help="Static maximum KV/cache length for MLA attention layers (default: 2048).",
  )
  parser.add_argument(
      "--quant",
      default="dynamic_wi4_afp32",
      choices=SUPPORTED_QUANT_RECIPES,
      help="ai-edge-quantizer recipe (default: dynamic_wi4_afp32).",
  )
  parser.add_argument(
      "--moe-micro-batch",
      type=int,
      default=4,
      help="Token micro-batch size for MoE lookup+bmm during prefill (default: 4).",
  )
  parser.add_argument(
      "--converter-mode",
      default="auto",
      choices=("auto", "v1", "v2"),
      help="Converter pipeline: `auto` uses V2 if TensorFlow bytecode API is available, else V1 `litert-converter`.",
  )
  parser.add_argument(
      "--model-dtype",
      default="float32",
      choices=("float32", "bfloat16"),
      help="Source PyTorch load dtype before quantization (default: float32).",
  )
  parser.add_argument(
      "--keep-temp",
      action="store_true",
      help="Keep intermediate unquantized `.tflite` files in work_dir.",
  )
  parser.add_argument(
      "--verify-torch",
      action="store_true",
      help="Run PyTorch prefill/decode consistency check before TFLite conversion.",
  )
  parser.add_argument(
      "--smoke-test",
      action="store_true",
      help="Inspect output `.litertlm` via `litertlm_peek` and run a `litert-lm` prompt smoke test if installed.",
  )
  parser.add_argument(
      "--private",
      action="store_true",
      help="Create target HF repo as private if it does not yet exist.",
  )
  upload_grp = parser.add_mutually_exclusive_group()
  upload_grp.add_argument(
      "--upload",
      dest="upload",
      action="store_true",
      help="Upload output folder to `--target-repo` on Hugging Face (default).",
  )
  upload_grp.add_argument(
      "--no-upload",
      dest="upload",
      action="store_false",
      help="Skip Hugging Face upload after local build.",
  )
  parser.set_defaults(upload=True)
  parser.add_argument(
      "--dry-run-preflight",
      action="store_true",
      help="Check OS/arch, RAM/disk, dependencies, and HF authentication, then exit 0.",
  )
  return parser.parse_args(argv)


def _get_total_ram_gb() -> Optional[float]:
  try:
    if sys.platform.startswith("linux") and os.path.exists("/proc/meminfo"):
      with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
          if line.startswith("MemTotal:"):
            kb = int(line.split()[1])
            return kb / (1024.0 * 1024.0)
    elif sys.platform == "win32":
      import ctypes

      class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

      mem = _MemoryStatusEx()
      mem.dwLength = ctypes.sizeof(_MemoryStatusEx)
      if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
        return mem.ullTotalPhys / (1024.0 ** 3)
  except Exception:
    return None
  return None


def _is_supported_litert_converter_host() -> bool:
  sys_name = platform.system()
  mach = platform.machine().lower()
  if sys_name == "Linux" and mach in ("x86_64", "amd64"):
    return True
  if sys_name == "Darwin" and mach in ("arm64", "aarch64"):
    return True
  return False


def collect_preflight_status(output_dir: str) -> Dict[str, Any]:
  os.makedirs(output_dir, exist_ok=True)
  disk = shutil.disk_usage(output_dir)
  ram_gb = _get_total_ram_gb()

  pkgs: Dict[str, Optional[str]] = {}
  for pkg in (
      "torch",
      "transformers",
      "safetensors",
      "huggingface_hub",
      "litert_torch",
      "litert_converter",
      "ai_edge_quantizer",
      "litert_lm_builder",
      "litert_lm",
  ):
    try:
      mod = importlib.import_module(pkg)
      pkgs[pkg] = getattr(mod, "__version__", "installed")
    except ImportError:
      pkgs[pkg] = None

  hf_user: Optional[str] = None
  hf_orgs: List[str] = []
  hf_err: Optional[str] = None
  try:
    from huggingface_hub import HfApi

    info = HfApi().whoami()
    hf_user = info.get("name")
    hf_orgs = [o.get("name") for o in info.get("orgs", []) if o.get("name")]
  except Exception as exc:
    hf_err = str(exc)

  return {
      "system": platform.system(),
      "machine": platform.machine(),
      "python": sys.version.split()[0],
      "converter_host_supported": _is_supported_litert_converter_host(),
      "ram_gb": round(ram_gb, 2) if ram_gb is not None else None,
      "disk_free_gb": round(disk.free / (1024.0 ** 3), 2),
      "packages": pkgs,
      "hf_user": hf_user,
      "hf_orgs": hf_orgs,
      "hf_error": hf_err,
  }


def print_preflight(status: Dict[str, Any]) -> None:
  print("=== Moon-Beam LiteRT-LM Export Preflight ===")
  print(f"Host OS/Arch        : {status['system']} / {status['machine']} (Python {status['python']})")
  print(f"LiteRT Converter OS : {'SUPPORTED' if status['converter_host_supported'] else 'UNSUPPORTED (requires Linux x86_64 or macOS arm64)'}")
  print(f"Physical RAM        : {status['ram_gb']} GB")
  print(f"Output Free Disk    : {status['disk_free_gb']} GB")
  if status["hf_user"]:
    print(f"Hugging Face Auth   : {status['hf_user']} (orgs: {status['hf_orgs']})")
  else:
    print(f"Hugging Face Auth   : NOT AUTHENTICATED ({status['hf_error']})")
  print("Packages:")
  for k, v in status["packages"].items():
    print(f"  - {k:20s}: {v or 'NOT INSTALLED'}")


def _make_causal_mask(
    seq_len: int, cache_length: int, input_pos: torch.Tensor
) -> torch.Tensor:
  cache_positions = torch.arange(cache_length, device=input_pos.device).view(1, 1, 1, cache_length)
  q_pos = input_pos.view(1, 1, seq_len, 1)
  causal = cache_positions <= q_pos
  return torch.where(
      causal,
      torch.zeros((1,), dtype=torch.float32, device=input_pos.device),
      torch.full((1,), -1e38, dtype=torch.float32, device=input_pos.device),
  )


def _register_bailing_exportables() -> None:
  """Hooks `bailing_hybrid` prefill/decode exportables into `litert_torch` in memory."""
  from litert_torch.generative.export_hf.core import exportable_module
  from litert_torch.generative.export_hf.model_ext import exportables as model_ext_exportables

  class BailingExportableMixin:
    def _update_bailing_sample_masks(
        self, sample_dict: Dict[str, Any]
    ) -> Dict[str, Any]:
      for sample_list in sample_dict.values():
        inputs = sample_list[0]
        if "mask" in inputs and "input_pos" in inputs:
          seq_len = inputs["input_pos"].shape[0]
          cache_len = inputs["mask"].shape[-1]
          inputs["input_pos"] = torch.arange(
              seq_len, dtype=torch.int32, device=inputs["input_pos"].device
          )
          inputs["mask"] = _make_causal_mask(seq_len, cache_len, inputs["input_pos"])
      return sample_dict

  class LiteRTExportableModuleForBailingPrefill(
      BailingExportableMixin,
      exportable_module.LiteRTExportableModuleForDecoderOnlyLMPrefill,
  ):
    def get_sample_inputs(self, model_config: Any, **kwargs: Any) -> Dict[str, Any]:
      return self._update_bailing_sample_masks(
          super().get_sample_inputs(model_config, **kwargs)
      )

  class LiteRTExportableModuleForBailingGenerate(
      BailingExportableMixin,
      exportable_module.LiteRTExportableModuleForDecoderOnlyLMGenerate,
  ):
    def get_sample_inputs(self, model_config: Any, **kwargs: Any) -> Dict[str, Any]:
      return self._update_bailing_sample_masks(
          super().get_sample_inputs(model_config, **kwargs)
      )

  orig_fn = model_ext_exportables.get_prefill_decode_exportables

  def _patched_get_exportables(model_config: Any, export_config: Any):
    if getattr(model_config, "model_type", None) == "bailing_hybrid":
      return (
          LiteRTExportableModuleForBailingPrefill,
          LiteRTExportableModuleForBailingGenerate,
      )
    return orig_fn(model_config, export_config)

  model_ext_exportables.get_prefill_decode_exportables = _patched_get_exportables


def _verify_torch_consistency(
    model: BailingStaticForCausalLM, cache_length: int
) -> None:
  print("Running PyTorch prefill+decode consistency sanity check...")
  torch.manual_seed(0)
  with torch.no_grad():
    cache_a = StaticHybridCache(
        model.config, batch_size=1, cache_length=cache_length, dtype=model.lm_head.weight.dtype
    )
    prompt = torch.tensor([[10, 25, 42, 7]], dtype=torch.int32)
    mask_full = _make_causal_mask(4, cache_length, torch.arange(4, dtype=torch.int32))
    pos_full = torch.arange(4, dtype=torch.int32).unsqueeze(0)
    out_full = model(
        input_ids=prompt,
        position_ids=pos_full,
        attention_mask=mask_full,
        past_key_values=cache_a,
        cache_position=pos_full[0],
        valid_mask=torch.ones_like(prompt, dtype=torch.bool),
    ).logits[:, -1, :]

    cache_b = StaticHybridCache(
        model.config, batch_size=1, cache_length=cache_length, dtype=model.lm_head.weight.dtype
    )
    p3 = prompt[:, :3]
    mask_3 = _make_causal_mask(3, cache_length, torch.arange(3, dtype=torch.int32))
    pos_3 = torch.arange(3, dtype=torch.int32).unsqueeze(0)
    _ = model(
        input_ids=p3,
        position_ids=pos_3,
        attention_mask=mask_3,
        past_key_values=cache_b,
        cache_position=pos_3[0],
        valid_mask=torch.ones_like(p3, dtype=torch.bool),
    )
    pos_step = torch.tensor([[3]], dtype=torch.int32)
    mask_step = _make_causal_mask(1, cache_length, pos_step[0])
    out_step = model(
        input_ids=prompt[:, 3:4],
        position_ids=pos_step,
        attention_mask=mask_step,
        past_key_values=cache_b,
        cache_position=pos_step[0],
        valid_mask=torch.ones((1, 1), dtype=torch.bool),
    ).logits[:, -1, :]

    max_diff = float((out_full.float() - out_step.float()).abs().max().item())
  print(f"  Prefill(4) vs Prefill(3)+Decode(1) max_abs_diff = {max_diff:.3e}")
  if max_diff > 1e-3:
    raise RuntimeError(f"Consistency check failed: max_abs_diff={max_diff}")


def _resolve_model_dir(args: argparse.Namespace) -> str:
  if args.local_model_dir:
    return os.path.abspath(args.local_model_dir)
  from huggingface_hub import snapshot_download

  print(f"Downloading SafeTensors checkpoint: {args.source_repo} ...")
  return snapshot_download(
      repo_id=args.source_repo,
      allow_patterns=[
          "*.safetensors",
          "*.json",
          "*.jinja",
      ],
      ignore_patterns=["mtp/*"],
  )


def _generate_readme(
    *,
    source_repo: str,
    target_repo: str,
    quant: str,
    prefill_lengths: List[int],
    cache_length: int,
    bundle_size_gb: float,
    converter_used: str,
) -> str:
  return f"""---
library_name: litert
base_model: {source_repo}
tags:
  - litert
  - litert-lm
  - android
  - on-device
  - moe
  - bailing_hybrid
  - moon-beam
license: apache-2.0
---

# {target_repo}

Android-ready **LiteRT-LM (`.litertlm`)** conversion of [`{source_repo}`](https://huggingface.co/{source_repo}) (**Moon-Beam 8B-A1B**, `~1B` active parameters per token).

## Conversion Summary

| Property | Value |
| :--- | :--- |
| Source Checkpoint | `{source_repo}` |
| Architecture | `bailing_hybrid` (18 Kimi Delta Attention + 6 MLA layers, 128 Experts / 8 Active + 1 Shared Expert) |
| Quantization | `{quant}` (`FULLY_CONNECTED` + `EMBEDDING_LOOKUP`) |
| Static Prefill Chunks | `{prefill_lengths}` |
| Max Context Length | `{cache_length}` |
| Converter Backend | `{converter_used}` |
| Bundle Size (`model.litertlm`) | `{bundle_size_gb:.2f} GB` |

## Android Integration (`com.google.ai.edge.litertlm:litertlm-android`)

```kotlin
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message

val engine = Engine(
    EngineConfig(
        modelPath = "/data/local/tmp/model.litertlm",
        backend = Backend.CPU, // Also supports Backend.GPU on compatible Adreno/Mali GPUs
    )
)
engine.initialize()

engine.createConversation(ConversationConfig()).use {{ conversation ->
    val response = conversation.sendMessage(Message.of("Explain Kimi Delta Attention briefly."))
    println(response)
}}
engine.close()
```

> **Note:** On Android devices, `~{bundle_size_gb:.2f} GB` storage and **8–12 GB+ device RAM** are recommended due to the 128-expert INT4 weight tables plus runtime activations/KV+KDA states.
"""


def _normalize_jinja_for_litert_lm(tmpl: str) -> str:
  """Normalize Bailing V3 Jinja template so litert_lm list-typed content blocks work."""
  system_marker = "{#- ==================== system message ==================== -#}\n"
  if system_marker not in tmpl:
    raise ValueError(
        "Cannot normalize Bailing V3 chat template: system message marker is missing"
    )
  sys_block = (
      "{%- if messages and messages[0].role == 'system' -%}\n"
      "    {%- if messages[0].content is string -%}\n"
      "        {%- set _sys0 = messages[0].content -%}\n"
      "    {%- else -%}\n"
      "        {%- set _sys_ns = namespace(t='') -%}\n"
      "        {%- for _p in messages[0].content -%}\n"
      "            {%- if _p.text is defined -%}{%- set _sys_ns.t = _sys_ns.t + _p.text -%}"
      "{%- elif _p is string -%}{%- set _sys_ns.t = _sys_ns.t + _p -%}{%- endif -%}\n"
      "        {%- endfor -%}\n"
      "        {%- set _sys0 = _sys_ns.t -%}\n"
      "    {%- endif -%}\n"
      "{%- else -%}\n"
      "    {%- set _sys0 = '' -%}\n"
      "{%- endif -%}"
  )
  # On repeat exports, preserve the original lookups inside the generated block.
  s = tmpl
  if system_marker + sys_block not in tmpl:
    s = s.replace("messages[0].content", "_sys0")
    s = s.replace("messages[0].role == 'system'", "(messages and messages[0].role == 'system')")
    s = s.replace(system_marker, system_marker + sys_block + "\n", 1)
  old_content = (
      "    {%- if message.content is string %}\n"
      "        {%- set content = message.content %}\n"
      "    {%- else %}\n"
      "        {%- set content = '' %}\n"
      "    {%- endif %}"
  )
  new_content = (
      "    {%- if message.content is string %}\n"
      "        {%- set content = message.content %}\n"
      "    {%- elif message.content is sequence %}\n"
      "        {%- set _c_ns = namespace(t='') %}\n"
      "        {%- for _p in message.content %}\n"
      "            {%- if _p.text is defined %}{%- set _c_ns.t = _c_ns.t + _p.text %}"
      "{%- elif _p is string %}{%- set _c_ns.t = _c_ns.t + _p %}{%- endif %}\n"
      "        {%- endfor %}\n"
      "        {%- set content = _c_ns.t %}\n"
      "    {%- else %}\n"
      "        {%- set content = '' %}\n"
      "    {%- endif %}"
  )
  s = s.replace(old_content, new_content, 1)
  s = s.replace("'<role>HUMAN</role>' + message.content + '<|role_end|>'", "'<role>HUMAN</role>' + content + '<|role_end|>'")
  s = s.replace("'<role>SYSTEM</role>' + message.content + '<|role_end|>'", "'<role>SYSTEM</role>' + content + '<|role_end|>'")
  return s


def _run_smoke_test(litertlm_path: str) -> None:
  try:
    from litert_lm_builder import litertlm_peek

    print("=== litertlm_peek summary ===")
    litertlm_peek.peek_litertlm_file(litertlm_path, None, sys.stdout)
  except Exception as exc:
    print(f"WARNING: litertlm_peek inspection skipped/failed: {exc}")

  try:
    import litert_lm

    print("=== Running LiteRT-LM CPU inference smoke test ===")
    backend_cls = litert_lm.Backend.CPU
    backend = backend_cls() if callable(backend_cls) else backend_cls
    with litert_lm.Engine(litertlm_path, backend=backend) as engine:
      with engine.create_conversation() as conv:
        reply = str(conv.send_message("Reply with only the word READY.", max_output_tokens=64)).strip()
        print(f"Smoke response: {reply!r}")
  except ImportError:
    print("`litert_lm` package not installed; skipping runtime prompt test.")
  except Exception as exc:
    print(f"WARNING: runtime smoke test raised {exc!r} (bundle was still produced).")


def _upload_to_hf(output_dir: str, target_repo: str, private: bool) -> str:
  from huggingface_hub import HfApi

  api = HfApi()
  api.create_repo(repo_id=target_repo, repo_type="model", exist_ok=True, private=private)
  print(f"Uploading `{output_dir}` to https://huggingface.co/{target_repo} ...")
  api.upload_folder(
      folder_path=output_dir,
      repo_id=target_repo,
      repo_type="model",
      commit_message="Upload Android .litertlm conversion of Moon-Beam-8B-A1B",
      ignore_patterns=["*.xnnpack_cache"],
  )
  return f"https://huggingface.co/{target_repo}"


def run_export(args: argparse.Namespace) -> int:
  status = collect_preflight_status(args.output_dir)
  print_preflight(status)

  if args.dry_run_preflight:
    return 0

  if not status["converter_host_supported"]:
    raise RuntimeError(
        "litert-converter==0.5.* does not ship wheels for "
        f"{status['system']}/{status['machine']}. "
        "Run this script in Google Colab High-RAM (Linux x86_64) or on a Linux x86_64 / macOS arm64 machine."
    )

  for required in ("litert_torch", "litert_converter", "ai_edge_quantizer", "litert_lm_builder"):
    if not status["packages"].get(required):
      raise RuntimeError(
          f"Missing required package `{required}`. Install dependencies from requirements.txt first."
      )

  from litert_torch._convert import converter_v2
  from litert_torch.generative.export_hf.core import export_lib
  from litert_torch.generative.export_hf.core import exportable_module_config
  from litert_torch.generative.export_hf.core import litert_lm_builder
  from litert_torch.generative.export_hf.core import weights_loader as weights_loader_lib
  import transformers

  prefill_lengths = [int(x.strip()) for x in args.prefill_lengths.split(",") if x.strip()]
  torch_dtype = torch.bfloat16 if args.model_dtype == "bfloat16" else torch.float32

  v2_supported = converter_v2.is_supported()
  if args.converter_mode == "v2":
    if not v2_supported:
      raise RuntimeError(
          "`--converter-mode v2` requested, but `converter_v2.is_supported()` returned False "
          "(requires compatible tf-nightly)."
      )
    use_v2 = True
  elif args.converter_mode == "v1":
    use_v2 = False
  else:
    use_v2 = bool(v2_supported)

  converter_label = "Converter V2 (meta streaming)" if use_v2 else "Converter V1 (litert-converter)"
  print(f"Selected converter backend: {converter_label}")

  t0 = time.perf_counter()
  model_dir = _resolve_model_dir(args)
  cfg_path = os.path.join(model_dir, "config.json")
  model_config = BailingStaticConfig.from_hf_json(
      cfg_path, moe_micro_batch=args.moe_micro_batch
  )

  tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
  jinja_path = os.path.join(model_dir, "chat_template.jinja")
  if not getattr(tokenizer, "chat_template", None) and os.path.exists(jinja_path):
    with open(jinja_path, "r", encoding="utf-8") as f:
      tokenizer.chat_template = f.read()
  if getattr(tokenizer, "chat_template", None):
    tokenizer.chat_template = _normalize_jinja_for_litert_lm(tokenizer.chat_template)

  weights_loader = None
  if use_v2:
    with weights_loader_lib.init_params_on_meta():
      model = BailingStaticForCausalLM(model_config)
    weights_loader = BailingStreamingWeightsLoader(
        model_dir, model_config, dtype=torch_dtype
    )
    # Populate persistent `expert_bias` buffers on CPU while parameters remain meta.
    with torch.no_grad():
      for i, layer in enumerate(model.model.layers):
        if hasattr(layer.mlp, "gate") and hasattr(layer.mlp.gate, "expert_bias"):
          t = weights_loader(f"model.layers.{i}.mlp.gate.expert_bias")
          layer.mlp.gate.expert_bias.copy_(t.to(torch.float32))
  else:
    print(f"Loading model weights into RAM ({torch_dtype}) from {model_dir} ...")
    model = load_bailing_static_from_safetensors(
        model_dir, dtype=torch_dtype, moe_micro_batch=args.moe_micro_batch
    )
    if args.verify_torch:
      _verify_torch_consistency(model, cache_length=min(64, args.cache_length))

  model.eval()
  _register_bailing_exportables()

  output_dir = os.path.abspath(args.output_dir)
  os.makedirs(output_dir, exist_ok=True)
  work_dir = tempfile.mkdtemp(prefix="moonbeam_litert_work_")

  try:
    export_config = exportable_module_config.ExportableModuleConfig(
        model=model_dir,
        output_dir=output_dir,
        work_dir=work_dir,
        keep_temporary_files=args.keep_temp,
        trust_remote_code=False,
        prefill_lengths=prefill_lengths,
        cache_length=args.cache_length,
        cache_lengths=[args.cache_length],
        quantization_recipe=args.quant,
        use_jinja_template=True,
        bundle_litert_lm=True,
        model_dtype=args.model_dtype,
        use_v2=use_v2,
        delete_in_memory_params=use_v2,
        litert_lm_model_type_override="generic",
        sampler_top_p=0.95,
        sampler_top_k=20,
        sampler_temperature=1.0,
    )

    try:
      gen_config = transformers.GenerationConfig.from_pretrained(model_dir)
      if getattr(gen_config, "eos_token_id", None) is None:
        gen_config.eos_token_id = model_config.eos_token_id
    except Exception:
      gen_config = transformers.GenerationConfig(
          eos_token_id=model_config.eos_token_id,
          pad_token_id=model_config.pad_token_id,
          bos_token_id=model_config.bos_token_id,
      )

    source_artifacts = export_lib.SourceModelArtifacts(
        model=model,
        model_config=model_config,
        text_model_config=model_config,
        tokenizer=tokenizer,
        weights_loader=weights_loader,
    )
    exported_artifacts = export_lib.ExportedModelArtifacts()

    exported_artifacts = export_lib.export_text_prefill_decode_model(
        source_artifacts, export_config, exported_artifacts
    )
    # Free PyTorch model RAM before bundling if we didn't stream V2 params.
    del model
    del source_artifacts.model
    gc.collect()

    source_artifacts = dataclasses.replace(
        source_artifacts,
        model=type("_CfgHolder", (), {"config": model_config, "generation_config": gen_config})(),
    )
    exported_artifacts = export_lib.export_tokenizer(
        source_artifacts, export_config, exported_artifacts
    )
    import litert_lm_builder as _litertlm_pkg
    if not hasattr(_litertlm_pkg, "TfLiteModelType"):
      from litert_lm_builder.runtime.proto import llm_metadata_pb2 as _llm_meta_pb2

      class _TfLiteModelTypeCompat:
        PREFILL_DECODE = _llm_meta_pb2.LlmMetadata.TF_LITE_PREFILL_DECODE
        EMBEDDER = _llm_meta_pb2.LlmMetadata.TF_LITE_EMBEDDER
        PER_LAYER_EMBEDDER = _llm_meta_pb2.LlmMetadata.TF_LITE_PER_LAYER_EMBEDDER
        AUX = _llm_meta_pb2.LlmMetadata.TF_LITE_AUX
        AUDIO_ENCODER_HW = _llm_meta_pb2.LlmMetadata.TF_LITE_AUDIO_ENCODER_HW
        END_OF_AUDIO = _llm_meta_pb2.LlmMetadata.TF_LITE_END_OF_AUDIO
        VISION_ADAPTER = _llm_meta_pb2.LlmMetadata.TF_LITE_VISION_ADAPTER
        VISION_ENCODER = _llm_meta_pb2.LlmMetadata.TF_LITE_VISION_ENCODER
        AUDIO_ADAPTER = _llm_meta_pb2.LlmMetadata.TF_LITE_AUDIO_ADAPTER
        END_OF_VISION = _llm_meta_pb2.LlmMetadata.TF_LITE_END_OF_VISION

      _litertlm_pkg.TfLiteModelType = _TfLiteModelTypeCompat
    exported_artifacts = litert_lm_builder.package_model(
        source_artifacts, export_config, exported_artifacts
    )
  finally:
    if weights_loader is not None:
      weights_loader.close()
    if not args.keep_temp and os.path.exists(work_dir):
      shutil.rmtree(work_dir, ignore_errors=True)

  litertlm_path = exported_artifacts.litert_lm_model_path
  if not litertlm_path or not os.path.exists(litertlm_path):
    raise RuntimeError("Packaging finished without producing model.litertlm")

  size_gb = os.path.getsize(litertlm_path) / (1024.0 ** 3)
  elapsed = time.perf_counter() - t0
  print(f"\nBuilt {litertlm_path} ({size_gb:.2f} GB) in {elapsed:.1f}s")

  manifest = {
      "source_repo": args.source_repo,
      "target_repo": args.target_repo,
      "model_type": "bailing_hybrid",
      "quantization_recipe": args.quant,
      "prefill_lengths": prefill_lengths,
      "cache_length": args.cache_length,
      "moe_micro_batch": args.moe_micro_batch,
      "converter_backend": converter_label,
      "bundle_file": os.path.basename(litertlm_path),
      "bundle_size_bytes": os.path.getsize(litertlm_path),
  }
  with open(os.path.join(output_dir, "export_manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)

  readme_txt = _generate_readme(
      source_repo=args.source_repo,
      target_repo=args.target_repo,
      quant=args.quant,
      prefill_lengths=prefill_lengths,
      cache_length=args.cache_length,
      bundle_size_gb=size_gb,
      converter_used=converter_label,
  )
  with open(os.path.join(output_dir, "README.md"), "w", encoding="utf-8") as f:
    f.write(readme_txt)

  if args.smoke_test:
    _run_smoke_test(litertlm_path)

  if args.upload:
    url = _upload_to_hf(output_dir, args.target_repo, private=args.private)
    print(f"Uploaded successfully: {url}")

  return 0


if __name__ == "__main__":
  raise SystemExit(run_export(parse_args()))
