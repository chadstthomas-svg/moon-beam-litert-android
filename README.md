# Moon-Beam-8B-A1B -> Android LiteRT-LM (`.litertlm`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chadstthomas-svg/moon-beam-litert-android/blob/main/Moon_Beam_8B_LiteRT_Android.ipynb)

Turnkey exporter and Google Colab notebook for converting [`tablinum/Moon-Beam-8B-A1B`](https://huggingface.co/tablinum/Moon-Beam-8B-A1B) (`bailing_hybrid`) into a quantized `.litertlm` bundle for **Android** (`com.google.ai.edge.litertlm:litertlm-android`) and publishing directly to [`chadstthomas/Moon-Beam-8B-A1B-LiteRT`](https://huggingface.co/chadstthomas/Moon-Beam-8B-A1B-LiteRT).

## Why Not Local Windows ARM64 Conversion?

Google's `litert-torch==0.10.0` depends on `litert-converter==0.5.*`, which on PyPI ships **only** `manylinux_2_27_x86_64` and `macosx_12_0_arm64` wheels (no Windows or Linux `aarch64` compiler wheel). Because of that, the repository provides:

1. [`Moon_Beam_8B_LiteRT_Android.ipynb`](./Moon_Beam_8B_LiteRT_Android.ipynb) — self-contained **Google Colab** notebook (`>= 51 GB` High-RAM recommended) that runs conversion and uploads directly to Hugging Face.
2. [`export_moonbeam_litert.py`](./export_moonbeam_litert.py) — reusable CLI for **Linux `x86_64` / Apple Silicon macOS**, plus `--dry-run-preflight` diagnostics anywhere (including Windows).
3. [`bailing_static.py`](./bailing_static.py) — pure-PyTorch (`torch.export`-clean, zero `fla-core`/Triton/`trust_remote_code`) implementation of all 24 layers:
   - **18 Kimi Delta Attention (KDA)** layers (`kda_lower_bound = -5`, L2-normalized Q/K, 4-tap depthwise causal conv1d, float32 recurrence state)
   - **6 Multi-Head Latent Attention (MLA)** layers (`q_lora_rank=256`, `kv_lora_rank=512`, interleaved RoPE `rotary_dim=64`, padded `V` `128->192`, head-wise sigmoid gate)
   - **1 Dense SwiGLU MLP + 23 128-Expert / Top-8 MoE Layers** lowered via `F.embedding` (`TFL_EMBEDDING_LOOKUP`, natively INT4-quantizable and externalized above the 2 GiB FlatBuffer limit inside `.litertlm`) + micro-batched `torch.bmm`.

## Quick Start (Google Colab)

1. Click the **Open in Colab** badge above (or open [Moon_Beam_8B_LiteRT_Android.ipynb](https://colab.research.google.com/github/chadstthomas-svg/moon-beam-litert-android/blob/main/Moon_Beam_8B_LiteRT_Android.ipynb)) and select **High-RAM** (`>= 51 GB` CPU, or L4 / A100 High-RAM).
2. Add your Hugging Face write token (`HF_TOKEN`) to Colab **Secrets** (with write access to `chadstthomas`).
3. Click **Runtime -> Run all**.

## Quick Start (Linux `x86_64` / macOS ARM64 CLI)

```bash
pip install -r requirements.txt
huggingface-cli login
python export_moonbeam_litert.py \
  --source-repo tablinum/Moon-Beam-8B-A1B \
  --target-repo chadstthomas/Moon-Beam-8B-A1B-LiteRT \
  --prefill-lengths 32 \
  --cache-length 2048 \
  --quant dynamic_wi4_afp32 \
  --smoke-test \
  --upload
```

## Local CPU Verification (Any OS)

```bash
python tests/test_bailing_static.py
python export_moonbeam_litert.py --dry-run-preflight
```
