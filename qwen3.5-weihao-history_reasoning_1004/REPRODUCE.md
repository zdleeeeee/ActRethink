> **2026-09-29 更新：当前默认部署请使用 [INSTALL.md](INSTALL.md)。**
> `start.sh` / `pyproject.toml` / `Dockerfile` 已同步到 GH200 验证版本（FA3、Torch 2.8/cu129）。
> 下文旧环境和“不要使用 Dockerfile”等文字仅描述历史实验，不适用于当前默认入口。

# Reproducing a run on a fresh node

Two machines, and they are not interchangeable:

| | |
|---|---|
| **server node** | GPU + this repo. Serves an OpenAI-compatible endpoint on `:8000`. |
| **client node** | Windows, runs Genshin and the evaluation harness. Drives the server over HTTP. |

They used to be one machine (server in WSL on the gaming box, reached at a
`172.29.x.x` WSL address). They no longer have to be. Everything below assumes
they are separate; if they are not, the only difference is that the URL is
`http://localhost:8000` and *The game contends for the GPU* in `progress.md`
applies — see *Topology* at the end.

---

## 1. Server node

### 1.1 Environment

**Do not install from `pyproject.toml` or the `Dockerfile`.** Both are stale and
will not reproduce these results — `pyproject.toml` pins torch 2.11.0 / triton
3.6.0 / transformers 5.8.0, the `Dockerfile` is further behind still (CUDA 12.8.1,
torch 2.8.0, cp310 wheels). The environment that produced the numbers in
`progress.md`:

```
python 3.13.12        torch 2.12.0+cu130     transformers 5.14.1
triton 3.7.0          flash_attn 2.8.3       flash-linear-attention 0.5.0
causal_conv1d 1.6.2.post1                    safetensors 0.8.0
fastapi 0.136.3       uvicorn 0.49.0         Pillow, numpy
```

`transformers` is the one that will actually break you: the checkpoints declare
`transformers_version: 5.14.1`, and `Qwen3_5ForConditionalGeneration` needs it.

Nothing here is CUDA-arch-specific at build time — the Triton kernels autotune per
GPU at load, and the stack has been verified on both sm_120 (RTX 5090 D v2) and
sm_90 (H20). See *Cross-architecture* below.

#### flash-attn and causal-conv1d: install the prebuilt wheels

**Install both from their GitHub release wheels, never from PyPI's sdist.**
`pip install flash-attn` compiles from source: hours of nvcc, tens of GB of RAM,
and it fails outright on a node without a full CUDA toolkit. The releases ship
prebuilt wheels and the install is seconds.

The wheel must match four things — Python tag, torch minor version, CUDA major,
and the C++11 ABI flag. Derive them from the interpreter you will actually run,
rather than guessing:

```bash
python3 -c "
import torch, sys
print('+cu%storch%scxx11abi%s-cp%d%d-cp%d%d-linux_x86_64' % (
    torch.version.cuda.split('.')[0],
    '.'.join(torch.__version__.split('+')[0].split('.')[:2]),
    str(torch._C._GLIBCXX_USE_CXX11_ABI).upper(),
    *sys.version_info[:2], *sys.version_info[:2]))"
```

On the reference environment that prints
`+cu13torch2.12cxx11abiTRUE-cp313-cp313-linux_x86_64`. Pick the matching asset from:

- <https://github.com/Dao-AILab/flash-attention/releases>
- <https://github.com/Dao-AILab/causal-conv1d/releases>

```bash
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3<TAG>.whl
pip install https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.2.post1/causal_conv1d-1.6.2.post1<TAG>.whl
pip install flash-linear-attention        # ordinary PyPI package, no wheel juggling
```

A mismatched wheel installs happily and then fails at import with an undefined
symbol — that is an ABI or torch-version mismatch, not a broken release. Verify:

```bash
python3 -c "import flash_attn, causal_conv1d, fla; print(flash_attn.__version__, causal_conv1d.__version__, fla.__version__)"
```

**Behind the GFW**, both hosts are often unreachable. Prefix GitHub URLs with a
proxy and point pip at a PyPI mirror — the `Dockerfile` uses `gh-proxy.org` for
exactly this:

```bash
pip install https://gh-proxy.org/https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3<TAG>.whl
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple flash-linear-attention
```

Set the mirror once with `pip config set global.index-url <url>` rather than
per-command. Note the `Dockerfile`'s wheel URLs are pinned to the stale
`cu12torch2.8…cp310` combination and will not match this environment — take the
proxy pattern from it, not the tags.

### 1.2 Code

```bash
git clone git@github.com:game-agent-open/qwen3.5.git && cd qwen3.5
git checkout <commit>     # the git_commit field in the log you are reproducing
```

Every run records its commit in the log's `startup` event. Ignore `start.sh`'s
`CODE_REF` default, which points at a stale branch.

### 1.3 Model

Pin the revision. Checkpoints get re-uploaded.

```bash
hf download weihaotan/gi_insr_0916_128K \
    --revision a1e1c402ff0b7c570bf944945f66a5f6acd60e90
export MODEL_PATH=~/.cache/huggingface/hub/models--weihaotan--gi_insr_0916_128K/snapshots/a1e1c402ff0b7c570bf944945f66a5f6acd60e90
```

**Check the tokenizer before anything else.** One export (`ltzheng/Qwen3.5-9B-General-Game-2700`)
shipped the *base* Qwen3.5 tokenizer, missing the five action tokens at
248077-248081. It loads, runs, and produces plausible output that never terminates.

```bash
python3 -c "
from transformers import AutoTokenizer; import os
tk = AutoTokenizer.from_pretrained(os.environ['MODEL_PATH'], trust_remote_code=True)
s = '<|action_start|>0 0 0<|action_sep|> W Shift<|action_end|>'
ids = tk.encode(s, add_special_tokens=False)
assert tk.decode(ids) == s and len(ids) == 10, (len(ids), tk.decode(ids))
print('tokenizer OK:', len(ids), 'ids')"
```

10 ids and a clean round-trip is correct. ~24 ids means the action tags are being
shredded into plain text — see *The export ships the base tokenizer* in
`progress.md`, and use `make_gg2700.sh` as the pattern for repairing it.

### 1.4 Gate the stack before spending eval time

Checks the fused FP8/Triton path against the HF reference on *this* GPU. Takes a
few minutes and has caught real problems.

```bash
python3 collect_oracle.py --out oracle.pt
ORACLE_PT=oracle.pt python3 infer.py
```

Expect **`top1 = 1.000`** and **`KL ~1e-5`**. Notes:

- `token match` is *not* a pass criterion — `verify()` samples with
  `_gumbel_argmax` against a greedy oracle, so 3/4 and 4/4 are both fine.
- The trailing `decode: … ms/step` line is **not a latency measurement**. It pads
  context with a repeated filler token, the model stops almost immediately, and it
  times a handful of steps. If it prints `[STOPPED EARLY — N/100, ignore]`, ignore
  it. Use `bench_sol.py` for latency.
- A KL of 0.006-0.14 anywhere in `progress.md` predates a fix to
  `collect_oracle.py` and was measured through the wrong prompt. 1e-5 is the
  current reference.

### 1.5 Launch

```bash
LOG=eval_<name>.jsonl ./run_arm.sh streaming135
```

Arms, and what they set:

| arm | flags |
|---|---|
| `streaming` | `--context-scheme sliding --max-context-images 15` |
| `streaming135` | `--context-scheme sliding --max-context-images 135` |
| `sawtooth` | `--context-scheme sawtooth --cycle-images 30` |
| `sawtooth135` | `--context-scheme sawtooth --cycle-images 135` |
| `recompute` | `--stateless --max-context-images 15` |

All arms also get `--host 0.0.0.0 --port 8000 --idle-reset-secs 3600
--force-thinking-steps -1`. `run_arm.sh` refuses to overwrite an existing log.

**`--max-context-images` is the only thing that sets context depth.** The client
sends one frame per request and the server owns the conversation — nothing on the
client side trims history. See *Depth* below.

Record the topology, because nothing else in the log does. `run_arm.sh` composes
the run note itself from `HARNESS`/`ARM`/`GAME` and ignores extra arguments; use
`NOTE` to append:

```bash
NOTE="server=H20-sm90 client=remote-LAN" LOG=eval_<name>.jsonl ./run_arm.sh streaming135
```

### 1.6 Confirm it serves

From the server node — `0.0.0.0` means it is listening, not that anything can reach it:

```bash
curl -s http://localhost:8000/health
curl -s -X POST http://localhost:8000/reset
```

Endpoints: `POST /v1/chat/completions`, `POST /reset`, `GET /health`.

---

## 2. Client node (Windows)

```bash
git clone git@github.com:game-agent-open/evaluation.git
cd evaluation && git checkout realtime-eval
```

**Prove the path first.** This is the first thing that leaves the Windows box:

```powershell
curl http://10.0.0.225:8000/health
```

A health check run *on the server node* proves only that the box talks to itself.
If this fails, it is routing or firewall — both machines must be on the same
subnet, which they did not need to be when the server ran in WSL locally.

Then:

```powershell
$env:MODEL_BASE_URL = "http://10.0.0.225:8000"
python -m eval.genshin.model_evaluation_pause_tasks
```

**The URL must include `http://` and must not include `/v1`.**
`_resolve_api_url()` appends `/v1/chat/completions` itself, and `reset()` derives
`/reset` from that by string replacement. So:

- no scheme → `No connection adapters were found for '10.0.0.225:8000/reset'`
- trailing `/v1` → `/v1/reset`, which 404s

`$env:` is per-shell in PowerShell: open a new window and it is unset, and the
client silently falls back to `DEFAULT_BASE_URL = http://localhost:9000`. Check
with `echo $env:MODEL_BASE_URL` before a 375-episode run.

`MODEL_BASE_URL` is the only variable you need; `MODEL_NAME` and `MODEL_API_KEY`
have workable defaults for a local server.

---

## 3. Verify the run, early

### Depth

Context depth comes from the **server's** `--max-context-images`. Confirm the arm
is what you think, once traffic starts:

```bash
python3 -c "
import json, collections
nh = collections.Counter(); nc = collections.Counter()
for l in open('eval_<name>.jsonl'):
    d = json.loads(l)
    if d.get('event') == 'request':
        nh[d['n_history']] += 1; nc[d['n_cached']] += 1
print(nh.most_common(3), nc.most_common(3))"
```

Steady state should be `n_history` = N-1 and `n_cached` = N for
`--max-context-images N`: 134/135 for the 135 arms, 14/15 for the 15 arms.

Note `n_history` is counted from the server's *reconstructed* context
(`server.py:1001`), not from the request. The harness module does not affect it —
`CONVERSATION_TURNS` in `model_evaluation_pause_tasks.py` was a dead constant and
has been removed. It is still live in `free_exploration.py` and `realtime.py`,
which use the older client-side-history protocol.

### Sanity

`total_ms` p50 in the right range, `accept` ~0.5-0.6, and `reply_preview` starting
with `<|action_start|>` and carrying six `<|action_sep|>`.

---

## 4. Analyse

```bash
python3 compare_arms.py <baseline>.jsonl <new>.jsonl \
    --tasks results/task_results_<baseline>.jsonl results/task_results_<new>.jsonl
```

Copy the harness's `task_results/*.jsonl` off the Windows node first. `compare_arms.py`
pairs run-by-run and reports McNemar, so the arms must have run the same task set
in the same order.

It warns when arms come from different builds. Check whether the differing commits
actually touch a served path before accepting or dismissing the warning — several
pairs in `progress.md` differ only in docs and results.

---

## Topology

**What changes when server and client are separate machines:**

- **No GPU contention.** The 1.216× in `progress.md` is a property of the
  co-located setup, where the server shared a GPU with the game. Do not apply it
  on a split host.
- **A LAN round trip per request**, plus a ~100-200 KB base64 JPEG upload.
  `total_ms` measures server-side work only, so server-side figures stay
  comparable across the move; harness-side wall-clock does not.
- **Nothing in the log records any of this.** Use `--run-note`.

## Cross-architecture

The Triton/FP8 kernels were written and tuned for sm_120 (RTX 5090 D v2) and
autotune per GPU at load. Verified on sm_90 (H20): `top1 = 1.000`, `KL ~3e-5`,
i.e. the disagreement with HF stays at floating-point noise on each host
independently. Per-record KL differs slightly between hosts, which is expected —
different SM counts and autotuner picks give different reduction orders.

**Task success should reproduce across architectures; latency should not.** Every
ms figure in `progress.md` is specific to the 5090 D v2, whose measured bandwidth
(1249 GB/s) is well under a full 5090's. Re-run `bench_sol.py ceilings` on a new
GPU before quoting any SOL percentage — decode is bandwidth-bound and prefill is
compute-bound, so a different card can easily move them in opposite directions.
