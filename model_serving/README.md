# Stage3 BF16 compatibility service

This is a **single-session**, localhost-only-by-default service for the original
stage3 checkpoint on A100. It does not require FP8 hardware or FlashAttention 3.
Do not share an instance between simultaneous game episodes: `/reset` and system
prompt changes clear its one session.

From the ActRethink root:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/serve_stage3_bf16.sh
```

`MODEL_PATH`, `PORT`, `BF16_PYTHON`, `MAX_LEN`, `FORCE_THINKING_STEPS`,
`REASONING_HISTORY_ROUNDS` and `MAX_CONTEXT_IMAGES` override defaults. The default
model is `/public1/zed/Qwen3.5-9B-General-Game-Stage3`, port 8002. API endpoints:
`GET /health`, `POST /reset`, `POST /v1/chat/completions` (`stream=false`).

The local interpreter is an overlay venv at
`qwen3.5-weihao-history_reasoning_1004/.venv`, inheriting the installed
`megatron-sft` packages. `huggingface-hub==1.29.0` and `causal-conv1d==1.6.2.post1`
were installed only into that overlay. For an independent installation, use a
Python 3.10 venv, install Torch 2.8.0/Torchvision 0.23.0 from the cu128 index, then
`pip install -r model_serving/requirements-bf16.txt`. Compiling causal-conv1d may
require a CUDA toolkit and `--no-build-isolation` with Torch already installed.

The service preserves the custom assistant header without a native `<think>`
prefix, sparse thought/continuous history policy (imports the original
`ReasoningSlidingHistory`), system-change resets, idle resets, periodic forced
thought starts, and phase-specific sampling (thought T=.6/p=.95, action T=1/p=1).
Sampling is server-controlled; the client's temperature/top_p fields do not
replace these phase settings.

Important differences from the original optimized server:

- BF16 weights and activations, SDPA attention, standard HF image preprocessing.
- Standard Transformers `generate`, no MTP or custom CUDA graph kernels.
- KV cache is used **within** a generation only. All retained messages and images
  are prefilled again on the next request.
- No bitwise or latency equivalence with FP8 inference is claimed. `/health`
  records these differences, and the evaluator saves it with the experiment.
- Requests exceeding the token/image budget compact retained history; an
  oversized current request fails rather than silently truncating its image.
- Generation stops on the custom action-end token (retained in the reply), or EOS.

Tests:

```bash
~/miniconda3/envs/mcu/bin/python tests/test_bf16_service.py
qwen3.5-weihao-history_reasoning_1004/.venv/bin/python tests/test_bf16_api.py
```

The API tests use a fake backend, not model weights. Real acceptance uses the
Minecraft runner documented in `MCU_RUNNING.md`.
