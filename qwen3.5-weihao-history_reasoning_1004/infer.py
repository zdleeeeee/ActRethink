from runtime_defaults import apply_defaults
apply_defaults()

import json
import sys, gc, time, os
import torch
import torch.nn.functional as F
from phase_temperature import temperature_from_env, top_p_from_env, scale_target, commit_verified_phase
from pathlib import Path
from safetensors.torch import load_file
from transformers import AutoTokenizer, AutoProcessor
from PIL import Image
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
from attention_backend import ATTENTION_BACKEND, flash_attn_with_kvcache, flash_attn_func
from gdn_t4_candidate import (causal_conv1d_t4, gdn_t4,
                              fused_rms_norm_gated_t4 as gdn_norm4_contiguous)
from kernels import (gemma_rms_norm, fused_rms_norm_fp8, fused_add_rms_norm_fp8,
                     fused_silu_mul_fp8, fused_sigmoid_mul_fp8,
                     fused_rms_norm_gated_fp8, fused_qk_norm_rope, fused_qk_norm_rope_prefill,
                     causal_conv1d_spec, gdn_spec_fused, fused_rms_norm_gated_fp8_spec,
                     fused_rms_norm_gated_spec, fp8w_bf16a_gemm, spec_sample_t4,
                     fp8_quant_tensor, vit_rope, fused_layer_norm_fp8_tensor,
                     gdn_prefill_preprocess, fused_decode_attn,
                     fused_bias_gelu_fp8q, fused_add_bias_)

if os.environ.get("DECODE_GEMM_BK", "0") == "1":
    from decode_gemm_bk import fp8w_bf16a_gemm

if os.environ.get("SPEC_SAMPLE_SPLIT", "0") == "1":
    from spec_sampler_split import spec_sample_t4

if (os.environ.get("DECODE_GEMM_TP4_BK256", "0") == "1"
        or os.environ.get("DECODE_GEMM_TP4_M1", "0") == "1"):
    assert os.environ.get("DECODE_GEMM_BK") == "1"
    from decode_gemm_tp4 import fp8w_bf16a_gemm

if os.environ.get("SPEC_SAMPLE_EXACT_PARALLEL", "0") == "1":
    assert os.environ.get("SPEC_SAMPLE_SPLIT") == "1"
    import spec_sampler_split as _sampler_module
    from spec_sampler_exact_parallel import spec_sample_t4
    _sampler_module.spec_sample_t4 = spec_sample_t4

MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    "/home/ubuntu/.cache/huggingface/hub/models--zhiyuanhucs--sft/snapshots/fb8ec76349a072cec7b6b00bcc5f2cd3e9bcc54e",
)
DEVICE = "cuda"
DTYPE  = torch.bfloat16

# V4 system prompt (2026-09-16) — must match what the evaluation harness sends.
# Held as a file rather than a literal for two reasons.  The V4 text ends a line
# with a backslash (`隐藏主界面: \`), and in a non-raw triple-quoted string that
# is a line continuation: Python would eat both the backslash and the newline and
# silently splice the line into `**运行模式**`.  And the V3 literal had already
# drifted from the harness — straight quotes where the harness has curly ones in
# 下方"合法按键名称" — so every bench importing SYSTEM_PROMPT was measuring a
# prefix production never sends.  <thinking_mode>/<instruction> stay as
# placeholders, substituted by the caller exactly as the harness does.
_PROMPT_TXT   = Path(__file__).resolve().parent / "prompts_genshin_v4.txt"
SYSTEM_PROMPT = _PROMPT_TXT.read_text(encoding="utf-8").rstrip("\n")

# ── geometry (derived from model config) ──────────────────────────────────────
def _load_geometry(model_path):
    import json
    cfg  = json.load(open(Path(model_path) / "config.json"))
    lm   = cfg.get("text_config", cfg)
    rope = lm.get("rope_parameters", {})

    layer_types  = lm["layer_types"]
    attn_layers  = frozenset(i for i, t in enumerate(layer_types) if t == "full_attention")
    partial_rot  = rope.get("partial_rotary_factor", 0.25)

    return dict(
        HIDDEN       = lm["hidden_size"],
        INTER        = lm["intermediate_size"],
        VOCAB        = lm["vocab_size"],
        N_LAYERS     = lm["num_hidden_layers"],
        ATTN_LAYERS  = attn_layers,
        Q_HEADS      = lm["num_attention_heads"],
        KV_HEADS     = lm["num_key_value_heads"],
        HEAD_DIM     = lm["head_dim"],
        ROT_DIMS     = int(lm["head_dim"] * partial_rot),
        DN_KEY_HEADS = lm["linear_num_key_heads"],
        DN_VAL_HEADS = lm["linear_num_value_heads"],
        DN_DIM       = lm["linear_key_head_dim"],
        DN_CONV      = lm["linear_conv_kernel_dim"],
        ROPE_THETA   = rope.get("rope_theta", 10_000_000.0),
        MODEL_MAX_POS = lm.get("max_position_embeddings", 32768),
    )

_geo = _load_geometry(MODEL_PATH)
HIDDEN       = _geo["HIDDEN"]
INTER        = _geo["INTER"]
VOCAB        = _geo["VOCAB"]
N_LAYERS     = _geo["N_LAYERS"]
ATTN_LAYERS  = _geo["ATTN_LAYERS"]
Q_HEADS      = _geo["Q_HEADS"];  KV_HEADS = _geo["KV_HEADS"]
HEAD_DIM     = _geo["HEAD_DIM"]; ROT_DIMS = _geo["ROT_DIMS"]
DN_KEY_HEADS = _geo["DN_KEY_HEADS"]; DN_VAL_HEADS = _geo["DN_VAL_HEADS"]
DN_DIM       = _geo["DN_DIM"];   DN_CONV  = _geo["DN_CONV"]
DN_HEADS     = DN_VAL_HEADS  # backward-compat alias used by profile_decode.py
ROPE_THETA   = _geo["ROPE_THETA"]
MODEL_MAX_POS = _geo["MODEL_MAX_POS"]  # base-model pretrain ceiling (262144 for Qwen3.5)
# Length this checkpoint was actually fine-tuned at, which is what RoPE is
# in-distribution for.  NOT max_position_embeddings: that is the base model's
# pretrain ceiling and is not narrowed by fine-tuning, so reading it from config
# would keep NTK dormant up to 262144 while the model degrades past 32768.
# The fine-tune length is not recoverable from the checkpoint — hence explicit.
TRAIN_LEN    = int(os.environ.get("TRAIN_LEN", "32768"))
MAX_LEN      = int(os.environ.get("MAX_LEN", "32768"))
PREFILL_CHUNK = 2048  # chunk long prefills to cap VRAM; streaming turns are typically << this

# MTP KV is *speculative-step* granular, not token granular: one entry per mtp_graph
# replay, i.e. ~3 per decode step plus 2 per prefill — about 26 per eval turn.  Sizing
# it at MAX_LEN wastes VRAM (0.47 GiB at 131072) and pushes flash-attn's num_splits
# heuristic, which reads k_cache.shape[1] and not cache_seqlens, into a regime tuned
# for a cache two orders of magnitude longer than the real fill.  16384 slots covers
# ~630 turns between resets; reset() and evict_oldest_turn() both zero mtp_seq, and
# _mtp_attn clamps rather than wrapping if a run ever exceeds it.  Raise for very long
# --cycle-images.
MTP_KV_LEN   = int(os.environ.get("MTP_KV_LEN", "16384"))

# Split count for the fused T=4 decode attention, baked into the CUDA graph at capture.
# A fixed value, not a tuned one: nsplit changes the accumulator reduction order and
# therefore the rounding, so a tuner that picks differently across restarts of the same
# binary makes a deployed configuration numerically non-reproducible, which is not
# acceptable for eval work.  16/32/64 measured within noise of each other.
FUSED_DECODE_NSPLIT = 32
DECODE_HOST_BATCH = os.environ.get("DECODE_HOST_BATCH", "0") == "1"
GDN_NORM_T4 = os.environ.get("GDN_NORM_T4", "0") == "1"
if GDN_NORM_T4:
    from gdn_norm_t4 import fused_rms_norm_gated_t4

# Shortlist vocabulary for the MTP draft head.  A decode step replays the MTP
# graph three times (d1, d2, and the next step's d0), each ending in an lm_head
# over the full 248320-row vocabulary -- 1017 MB apiece, 3.05 GB of the step's
# 11.72 GB.  The draft head only has to *propose*; the main model's lm_head stays
# full-vocab and does the verifying, so a token missing from the shortlist costs
# a missed acceleration, never a wrong output.
#
# K is the N dimension of that GEMM, so keep it a power of two: 4096 divides every
# BLOCK_N the fp8w_bf16a autotuner considers (16..256) and makes the gathered
# weight a square [4096, 4096], a shape the decode path already runs for attn o
# and gdn out.  Measured on this agent: 1038 distinct ids over 48k replies, so
# 4096 is ~4x headroom for 16.8 MB against 1017 MB.
#
# fp8_quant_w uses a per-tensor scale, so gathering rows out of lm_fp8 is exact --
# the shortlisted head produces bit-identical logits to the full head on the
# tokens it keeps.  Set DRAFT_VOCAB=0 to fall back to the full-vocab draft head.
DRAFT_VOCAB_PATH = os.environ.get("DRAFT_VOCAB", "draft_vocab.json")

# Stand-in for -inf in the dense q buffer handed to spec_sample_t4: exp() of it
# underflows to 0, giving q(x)=0 off the shortlist without any inf arithmetic.
_Q_NEG = -1.0e30

# Roll mtp_seq back over the MTP entries that were conditioned on rejected drafts,
# mirroring the main model's `kv_seq -= (3 - k)`.  Off by default pending the A/B in
# bench_decode_ab.py — it changes draft-head context and therefore sampling.
MTP_ROLLBACK = os.environ.get("MTP_ROLLBACK", "0") == "1"

IMAGE_TOKEN_ID   = 248056
VISION_START_ID  = 248053   # <|vision_start|> — always precedes image pads; its next-token logit is never sampled
VISION_END_ID    = 248054   # <|vision_end|>
VIT_THETA        = 10000.0  # vision RoPE theta (same across model sizes)

# ── FP8 quant ─────────────────────────────────────────────────────────────────
_FP8MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0

def fp8_quant_w(w):
    from decode_dequant import require_finite_weights
    require_finite_weights(w)
    amax    = w.float().abs().max().clamp(min=1e-12)
    scale_w = _FP8MAX / amax
    w_fp8   = (w.float() * scale_w).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
    scale_s = (1.0 / scale_w).to(torch.float32).view(1, 1).expand(1, w.shape[0]).contiguous()
    return w_fp8, scale_s

def fp8_quant_act(x):
    x2d    = x.reshape(-1, x.shape[-1])
    amax   = x2d.detach().abs().max(dim=-1, keepdim=True).values.clamp(min=1e-12)
    x_fp8  = (x2d.float() * (_FP8MAX / amax)).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
    return x_fp8.reshape(x.shape), (amax / _FP8MAX).to(torch.float32)

def fp8_quant_w_tensor(w):
    """Per-tensor weight quant — scalar scale for tensor-wise _scaled_mm."""
    amax    = w.float().abs().max().clamp(min=1e-12)
    w_fp8   = (w.float() * (_FP8MAX / amax)).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
    scale_s = (amax / _FP8MAX).to(torch.float32).view(1)
    return w_fp8, scale_s

def fp8_quant_act_tensor(x):
    """Per-tensor activation quant — scalar scale for tensor-wise _scaled_mm."""
    x2d    = x.reshape(-1, x.shape[-1])
    amax   = x2d.detach().abs().max().clamp(min=1e-12)
    x_fp8  = (x2d.float() * (_FP8MAX / amax)).clamp(-_FP8MAX, _FP8MAX).to(torch.float8_e4m3fn)
    scale  = (amax / _FP8MAX).to(torch.float32).view(1)
    return x_fp8.reshape(x.shape), scale

def fp8_linear_tensor(x_fp8, scale_a, w_fp8, scale_s):
    """Tensor-wise scaled_mm — uses cuBLAS FP8 path (2× faster than row-wise on Ada/Blackwell)."""
    shape = x_fp8.shape
    x2d   = x_fp8.reshape(-1, shape[-1])
    out   = torch._scaled_mm(x2d, w_fp8.t(), scale_a=scale_a, scale_b=scale_s, out_dtype=DTYPE)
    return out.reshape(*shape[:-1], w_fp8.shape[0])

def fp8_linear(x_fp8, scale_a, w_fp8, scale_s):
    shape = x_fp8.shape
    x2d   = x_fp8.reshape(-1, shape[-1])
    out   = torch._scaled_mm(x2d, w_fp8.t(), scale_a=scale_a, scale_b=scale_s, out_dtype=DTYPE)
    return out.reshape(*shape[:-1], w_fp8.shape[0])

# ── helpers ───────────────────────────────────────────────────────────────────
MROPE_SECTION = [11, 11, 10]   # splits ROT_DIMS//2=32 freqs for t/h/w

def _ntk_theta(max_pos: int) -> float:
    """Scale RoPE theta via NTK-aware extrapolation when max_pos exceeds training length.

    Only activates when MAX_LEN > TRAIN_LEN, i.e. the KV window is larger than the
    model's trained context. Within the training range spin-back keeps positions
    in-distribution; beyond it NTK scaling prevents attention score collapse.
    """
    if max_pos <= TRAIN_LEN:
        return ROPE_THETA
    scale = max_pos / TRAIN_LEN
    return ROPE_THETA * (scale ** (ROT_DIMS / (ROT_DIMS - 2)))


# Resolved once at import from the window ceiling, NOT per-call from the current
# position.  Dynamic (position-dependent) theta is incompatible with a persistent
# KV cache: cached K keeps the theta it was encoded with while fresh Q would use a
# larger one, and the spin-back rotation R(-d) is only a true inverse when it uses
# the encoding-time theta.  Eviction bounds every position by MAX_LEN, so sizing
# NTK to MAX_LEN is both sufficient and self-consistent.
RUNTIME_THETA = _ntk_theta(MAX_LEN)


def build_rope(T, offset=0):
    half     = ROT_DIMS // 2
    inv_freq = 1.0 / (RUNTIME_THETA ** (torch.arange(0, half, device=DEVICE).float() / half))
    t        = torch.arange(offset, offset + T, device=DEVICE).float()
    freqs    = torch.cat([torch.outer(t, inv_freq)] * 2, dim=-1)
    return freqs.cos().to(DTYPE), freqs.sin().to(DTYPE)


def build_rope_mrope(position_ids):
    half     = ROT_DIMS // 2
    inv_freq = 1.0 / (RUNTIME_THETA ** (torch.arange(0, half, device=DEVICE).float() / half))
    # freqs: [3, T, half]  each dim uses its own position
    freqs = position_ids.float().unsqueeze(-1) * inv_freq.unsqueeze(0).unsqueeze(0)
    # interleave: slots 0,3,6,... → T; 1,4,7,... → H; 2,5,8,... → W
    # freqs_t starts as T-dim frequencies, then overwrite interleaved H and W slots
    freqs_t = freqs[0].clone()
    for dim, offset in zip([1, 2], [1, 2]):
        length = MROPE_SECTION[dim] * 3
        idx = list(range(offset, length, 3))
        freqs_t[:, idx] = freqs[dim][:, idx]
    full = torch.cat([freqs_t, freqs_t], dim=-1)   # [T, ROT_DIMS]
    return full.cos().to(DTYPE), full.sin().to(DTYPE)

def compute_prefill_position_ids(input_ids, grid_thw, start_pos, spatial_merge_size=2):
    ids = input_ids[0]    # [T]
    T   = ids.shape[0]
    pos = torch.zeros(3, T, dtype=torch.long, device=DEVICE)
    img_iter = iter(grid_thw.tolist()) if grid_thw is not None else iter([])
    i, cur = 0, start_pos
    while i < T:
        if ids[i].item() == VISION_START_ID:
            pos[:, i] = cur; cur += 1; i += 1
            thw = next(img_iter)
            t_t, t_h, t_w = thw[0], thw[1] // spatial_merge_size, thw[2] // spatial_merge_size
            n_vis = t_t * t_h * t_w
            t_pos = torch.full((n_vis,), cur, dtype=torch.long, device=DEVICE)
            h_pos = torch.arange(t_h, device=DEVICE).repeat_interleave(t_w).repeat(t_t) + cur
            w_pos = torch.arange(t_w, device=DEVICE).repeat(t_h * t_t) + cur
            pos[0, i:i+n_vis] = t_pos
            pos[1, i:i+n_vis] = h_pos
            pos[2, i:i+n_vis] = w_pos
            i += n_vis
            cur += max(t_h, t_w)
        else:
            pos[:, i] = cur; cur += 1; i += 1
    return pos

def apply_rope(q, k, cos, sin):
    def _rot(x):
        h = ROT_DIMS // 2
        xr = x[..., :ROT_DIMS]
        xr_rot = torch.cat([-xr[..., h:], xr[..., :h]], dim=-1)
        c = cos.unsqueeze(0).unsqueeze(2)
        s = sin.unsqueeze(0).unsqueeze(2)
        return torch.cat([xr * c + xr_rot * s, x[..., ROT_DIMS:]], dim=-1)
    return _rot(q), _rot(k)

def _gumbel_argmax(logits):
    """Sample from categorical(logits) using Gumbel-max trick. Works inside CUDA graphs."""
    g = -torch.empty_like(logits).exponential_().log()
    return (logits + g).argmax(-1)

def gemma_norm(x, w):
    return (x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(DTYPE) * (1 + w)

def rms_norm(x, w):
    return (x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(DTYPE) * w

# ── weights ───────────────────────────────────────────────────────────────────
class W: pass   # plain namespace

def _load_draft_head(w):
    """Gather the MTP draft head's shortlist rows out of the full lm_head.

    Sets w.draft_ids [K] int64, w.draft_lm_fp8 [K, HIDDEN], w.draft_lm_s [1, K].
    Leaves draft_ids None (full-vocab draft head, the old behaviour) when the
    shortlist file is absent or disabled, so a checkout without one still runs.
    """
    w.draft_ids = None
    if DRAFT_VOCAB_PATH in ("0", "", "off"):
        return
    p = Path(DRAFT_VOCAB_PATH)
    if not p.is_absolute():
        p = Path(__file__).resolve().parent / p
    if not p.exists():
        print(f"[draft head] {p} not found — using the full {VOCAB}-row lm_head")
        return
    meta = json.load(open(p))
    ids  = meta["ids"]
    if meta.get("vocab") not in (None, VOCAB):
        print(f"[draft head] {p} built for vocab {meta['vocab']} != {VOCAB} — ignoring")
        return
    if len(ids) != meta.get("k", len(ids)) or max(ids) >= VOCAB or min(ids) < 0:
        print(f"[draft head] {p} malformed — ignoring")
        return
    idx = torch.tensor(ids, dtype=torch.long, device=DEVICE)
    w.draft_ids    = idx
    w.draft_lm_fp8 = w.lm_fp8[idx].contiguous()
    w.draft_lm_s   = w.lm_s[:, idx].contiguous()
    print(f"[draft head] shortlist K={len(ids)} "
          f"({w.draft_lm_fp8.numel()/1e6:.1f} MB vs {w.lm_fp8.numel()/1e6:.0f} MB full), "
          f"corpus coverage {meta.get('coverage', float('nan'))*100:.4f}%")

def load_weights(path):
    sd = {}
    for shard in sorted(Path(path).glob("*.safetensors")):
        sd.update(load_file(shard, device="cpu"))
    def t(key): return sd[key].to(DTYPE).to(DEVICE)
    def q(key): return fp8_quant_w(sd[key].to(DTYPE).to(DEVICE))

    w        = W()
    w.embed  = t("model.language_model.embed_tokens.weight")
    w.norm   = t("model.language_model.norm.weight")
    lm_key   = "lm_head.weight" if "lm_head.weight" in sd else "model.language_model.embed_tokens.weight"
    w.lm_fp8, w.lm_s = fp8_quant_w(sd[lm_key].to(DTYPE).to(DEVICE))
    _load_draft_head(w)

    w.layers = []
    for i in range(N_LAYERS):
        lp = f"model.language_model.layers.{i}."
        lw = W()
        lw.norm1 = t(lp + "input_layernorm.weight")
        lw.norm2 = t(lp + "post_attention_layernorm.weight")
        gate_fp8, gate_s = q(lp + "mlp.gate_proj.weight")
        up_fp8,   up_s   = q(lp + "mlp.up_proj.weight")
        lw.gateup_fp8 = torch.cat([gate_fp8, up_fp8], dim=0)
        lw.gateup_s   = torch.cat([gate_s,   up_s  ], dim=1)
        lw.down_fp8, lw.down_s = q(lp + "mlp.down_proj.weight")
        if i in ATTN_LAYERS:
            ap = lp + "self_attn."
            q_fp8, q_s = q(ap + "q_proj.weight")
            k_fp8, k_s = q(ap + "k_proj.weight")
            v_fp8, v_s = q(ap + "v_proj.weight")
            # Merge Q/K/V into one matmul; per-column scale_b preserves individual scales.
            lw.qkv_fp8 = torch.cat([q_fp8, k_fp8, v_fp8], dim=0)
            lw.qkv_s   = torch.cat([q_s,   k_s,   v_s  ], dim=1)
            lw.o_fp8, lw.o_s = q(ap + "o_proj.weight")
            lw.qn = t(ap + "q_norm.weight")
            lw.kn = t(ap + "k_norm.weight")
        else:
            dp = lp + "linear_attn."
            lw.conv_w   = t(dp + "conv1d.weight").squeeze(1)
            lw.A_log    = t(dp + "A_log")
            lw.dt       = t(dp + "dt_bias")
            lw.normw    = t(dp + "norm.weight")
            qkv_fp8, qkv_s = q(dp + "in_proj_qkv.weight")
            z_fp8,   z_s   = q(dp + "in_proj_z.weight")
            b_fp8,   b_s   = q(dp + "in_proj_b.weight")
            a_fp8,   a_s   = q(dp + "in_proj_a.weight")
            lw.in_fp8 = torch.cat([qkv_fp8, z_fp8, b_fp8, a_fp8], dim=0)
            lw.in_s   = torch.cat([qkv_s,   z_s,   b_s,   a_s  ], dim=1)
            lw.in_split = (qkv_fp8.shape[0], z_fp8.shape[0], b_fp8.shape[0])
            lw.out_fp8, lw.out_s  = q(dp + "out_proj.weight")
        w.layers.append(lw)

    # MTP head (FP8 projections, BF16 norms)
    mp = "mtp."
    ap = mp + "layers.0.self_attn."
    w.mtp = W()
    w.mtp.pre_fc_norm_h      = t(mp + "pre_fc_norm_hidden.weight")
    w.mtp.pre_fc_norm_e      = t(mp + "pre_fc_norm_embedding.weight")
    w.mtp.fc_fp8, w.mtp.fc_s = q(mp + "fc.weight")
    w.mtp.norm1              = t(mp + "layers.0.input_layernorm.weight")
    w.mtp.norm2              = t(mp + "layers.0.post_attention_layernorm.weight")
    mq_fp8, mq_s = q(ap + "q_proj.weight")
    mk_fp8, mk_s = q(ap + "k_proj.weight")
    mv_fp8, mv_s = q(ap + "v_proj.weight")
    w.mtp.qkv_fp8 = torch.cat([mq_fp8, mk_fp8, mv_fp8], dim=0)
    w.mtp.qkv_s   = torch.cat([mq_s,   mk_s,   mv_s  ], dim=1)
    w.mtp.o_fp8, w.mtp.o_s  = q(ap + "o_proj.weight")
    w.mtp.qn                 = t(ap + "q_norm.weight")
    w.mtp.kn                 = t(ap + "k_norm.weight")
    mgate_fp8, mgate_s = q(mp + "layers.0.mlp.gate_proj.weight")
    mup_fp8,   mup_s   = q(mp + "layers.0.mlp.up_proj.weight")
    w.mtp.gateup_fp8 = torch.cat([mgate_fp8, mup_fp8], dim=0)
    w.mtp.gateup_s   = torch.cat([mgate_s,   mup_s  ], dim=1)
    w.mtp.down_fp8, w.mtp.down_s = q(mp + "layers.0.mlp.down_proj.weight")
    w.mtp.norm               = t(mp + "norm.weight")

    # ── ViT weights (present when model has a vision encoder) ────────────────
    vp = "model.visual."
    if any(k.startswith(vp) for k in sd):
        import json
        vcfg         = json.load(open(Path(path) / "config.json")).get("vision_config", {})
        w.vit        = W()
        w.vit.hidden = vcfg["hidden_size"]        # 768 (0.8B) or 1152 (9B)
        w.vit.heads  = vcfg["num_heads"]          # 12 or 16
        w.vit.depth  = vcfg["depth"]              # 12 or 27
        w.vit.merge  = vcfg["spatial_merge_size"] # 2
        w.vit.patch_w = sd[vp+"patch_embed.proj.weight"].to(DTYPE).to(DEVICE).flatten(1)  # [hidden, 3*T*P*P]
        w.vit.patch_b = sd[vp+"patch_embed.proj.bias"].to(DTYPE).to(DEVICE)
        w.vit.pos_emb = sd[vp+"pos_embed.weight"].to(DTYPE).to(DEVICE)   # [2304, hidden]
        w.vit.blocks  = []
        qt = fp8_quant_w_tensor
        for i in range(w.vit.depth):
            bp = vp + f"blocks.{i}."; vb = W()
            vb.n1w = t(bp+"norm1.weight"); vb.n1b = t(bp+"norm1.bias")
            vb.n2w = t(bp+"norm2.weight"); vb.n2b = t(bp+"norm2.bias")
            vb.qkv_fp8, vb.qkv_s = qt(sd[bp+"attn.qkv.weight"].to(DEVICE)); vb.qkv_b = t(bp+"attn.qkv.bias")
            vb.proj_fp8, vb.proj_s = qt(sd[bp+"attn.proj.weight"].to(DEVICE)); vb.proj_b = t(bp+"attn.proj.bias")
            vb.fc1_fp8, vb.fc1_s = qt(sd[bp+"mlp.linear_fc1.weight"].to(DEVICE)); vb.fc1_b = t(bp+"mlp.linear_fc1.bias")
            vb.fc2_fp8, vb.fc2_s = qt(sd[bp+"mlp.linear_fc2.weight"].to(DEVICE)); vb.fc2_b = t(bp+"mlp.linear_fc2.bias")
            w.vit.blocks.append(vb)
        mp2 = vp + "merger."
        w.vit.mn_w   = t(mp2+"norm.weight");           w.vit.mn_b   = t(mp2+"norm.bias")
        w.vit.mfc1_fp8, w.vit.mfc1_s = qt(sd[mp2+"linear_fc1.weight"].to(DEVICE)); w.vit.mfc1_b = t(mp2+"linear_fc1.bias")
        w.vit.mfc2_fp8, w.vit.mfc2_s = qt(sd[mp2+"linear_fc2.weight"].to(DEVICE)); w.vit.mfc2_b = t(mp2+"linear_fc2.bias")
    else:
        w.vit = None

    del sd; gc.collect()
    return w

# ── per-request state ─────────────────────────────────────────────────────────
class Req:
    """Two cursors, because M-RoPE decouples them.

    `pos` counts KV slots: one per token, it is where the next token's K/V is written
    and what the capacity check bounds.

    `rope_pos` is the M-RoPE position the next token is *encoded* at.  An image
    advances it by max(grid_h, grid_w) — 40 for the 880-token frames here — not by its
    token count, so the two diverge by 840 per image.  Keeping one counter for both is
    the bug this splits apart: prefill compressed correctly (matching HF's
    get_rope_index) while decode read `pos`, so every generated token sat 840
    positions past the prompt it was continuing.
    """
    def __init__(self):
        self.pos      = 0
        self.rope_pos = 0

# ── prefill helpers ───────────────────────────────────────────────────────────
def attn_prefill(h_fp8, sa, lw, ex, i, rope_cos, rope_sin, kv_start):
    """kv_start: host-side cache offset for this chunk (== req.pos, prefill is eager)."""
    B, T, _ = h_fp8.shape
    qkv = fp8_linear(h_fp8, sa, lw.qkv_fp8, lw.qkv_s)
    v   = qkv[..., (Q_HEADS * 2 + KV_HEADS) * HEAD_DIM:].view(B, T, KV_HEADS, HEAD_DIM)
    ROT_HALF = ROT_DIMS // 2
    q, k, gate = fused_qk_norm_rope_prefill(
        qkv, lw.qn, lw.kn,
        rope_cos[:, :ROT_HALF], rope_sin[:, :ROT_HALF],
        Q_HEADS=Q_HEADS, KV_HEADS=KV_HEADS, HEAD_DIM=HEAD_DIM, ROT_HALF=ROT_HALF,
    )
    kc, vc = ex.kv[i]
    q4 = q.view(B, T, Q_HEADS, HEAD_DIM)
    k4 = k.view(B, T, KV_HEADS, HEAD_DIM)
    # Keep the explicit cache append + dense attention prefill path for both FA2
    # and FA3. The original FA2 benchmark favored this over its split-KV decode
    # kernel at T=880. kv_start is a host int; prefill is not graph-captured.
    # flash_attn_func aligns the causal mask bottom-right when
    # seqlen_q != seqlen_k, so query t still sees exactly [0, kv_start + t] — the same
    # mask the kvcache path applies.
    end = kv_start + T
    kc[:, kv_start:end] = k4
    vc[:, kv_start:end] = v
    out = flash_attn_func(q4, kc[:, :end], vc[:, :end], causal=True)
    out_fp8, sa2 = fused_sigmoid_mul_fp8(out.reshape(B, T, -1), gate.view(B, T, -1))
    return fp8_linear(out_fp8, sa2, lw.o_fp8, lw.o_s)

def dn_prefill(h_fp8, sa, lw, ex, i):
    B, T, _ = h_fp8.shape
    qk_inner = DN_KEY_HEADS * DN_DIM
    v_inner  = DN_VAL_HEADS * DN_DIM
    out = fp8_linear(h_fp8, sa, lw.in_fp8, lw.in_s)
    iqkv, iz, ib = lw.in_split
    qkv, z, b, a = out.split([iqkv, iz, ib, ib], dim=-1)
    conv, rec_in, *_ = ex.dn[i]
    qkv_t    = qkv.transpose(1, 2)
    qkv_conv = causal_conv1d_fn(qkv_t, lw.conv_w, bias=None, activation="silu",
                                initial_states=conv).transpose(1, 2)
    keep = DN_CONV - 1
    if T >= keep:
        conv.copy_(qkv_t[:, :, -keep:])
    else:
        conv.copy_(torch.cat([conv[:, :, T:], qkv_t], dim=-1))
    q_raw, k_raw, v_raw = qkv_conv.split([qk_inner, qk_inner, v_inner], dim=-1)
    v = v_raw.view(B, T, DN_VAL_HEADS, DN_DIM)
    ratio = DN_VAL_HEADS // DN_KEY_HEADS
    q, k, g, beta = gdn_prefill_preprocess(
        q_raw.reshape(B, T, DN_KEY_HEADS, DN_DIM),
        k_raw.reshape(B, T, DN_KEY_HEADS, DN_DIM),
        b, a, lw.A_log, lw.dt, ratio=ratio)
    out, state = chunk_gated_delta_rule(q, k, v, g=g, beta=beta,
                                        use_qk_l2norm_in_kernel=False,
                                        output_final_state=True, initial_state=rec_in)
    rec_in.copy_(state)
    z4d   = z.view(B, T, DN_VAL_HEADS, DN_DIM)
    gated_fp8, sa2 = fused_rms_norm_gated_fp8(out.reshape(B * T, DN_VAL_HEADS, DN_DIM),
                                               z4d.reshape(B * T, DN_VAL_HEADS, DN_DIM), lw.normw)
    return fp8_linear(gated_fp8.view(B, T, v_inner), sa2, lw.out_fp8, lw.out_s)

def layer_prefill(x, lw, ex, i, rope_cos, rope_sin, kv_start):
    h_fp8, sa = fused_rms_norm_fp8(x, lw.norm1)
    h = attn_prefill(h_fp8, sa, lw, ex, i, rope_cos, rope_sin, kv_start) if i in ATTN_LAYERS else dn_prefill(h_fp8, sa, lw, ex, i)
    x = x + h
    h_fp8, sa = fused_rms_norm_fp8(x, lw.norm2)
    gate, up = fp8_linear(h_fp8, sa, lw.gateup_fp8, lw.gateup_s).chunk(2, dim=-1)
    act_fp8, sa2 = fused_silu_mul_fp8(gate, up)
    return x + fp8_linear(act_fp8, sa2, lw.down_fp8, lw.down_s)

def _prefill(input_ids, ex, req, pixel_values=None, grid_thw=None):
    T = input_ids.shape[1]
    x = F.embedding(input_ids, ex.w.embed)
    if pixel_values is not None and ex.w.vit is not None:
        vis  = vit_forward(pixel_values, grid_thw, ex.w.vit)   # [N_vis, HIDDEN]
        mask = (input_ids[0] == IMAGE_TOKEN_ID)
        x[0, mask] = vis
        # M-RoPE: per-token 3D position ids for image+text, starting from the M-RoPE
        # cursor rather than the token count — see Req.
        pos_ids = compute_prefill_position_ids(input_ids, grid_thw, req.rope_pos)
        use_mrope = True
    else:
        use_mrope = False

    if T <= PREFILL_CHUNK:
        rope_cos, rope_sin = (build_rope_mrope(pos_ids) if use_mrope
                              else build_rope(T, offset=req.rope_pos))
        for i, lw in enumerate(ex.w.layers):
            x = layer_prefill(x, lw, ex, i, rope_cos, rope_sin, req.pos)
        ex.kv_seq += T
        req.pos   += T
        x_last = x
    else:
        start_pos = req.rope_pos
        x_last = None
        for c0 in range(0, T, PREFILL_CHUNK):
            c1   = min(c0 + PREFILL_CHUNK, T)
            x_c  = x[:, c0:c1].contiguous()
            rope_cos, rope_sin = (build_rope_mrope(pos_ids[:, c0:c1]) if use_mrope
                                  else build_rope(c1 - c0, offset=start_pos + c0))
            for i, lw in enumerate(ex.w.layers):
                # req.pos is advanced at the end of each chunk, so it is start_pos + c0 here.
                x_c = layer_prefill(x_c, lw, ex, i, rope_cos, rope_sin, req.pos)
            ex.kv_seq += (c1 - c0)
            req.pos   += (c1 - c0)
            x_last = x_c   # only the final chunk is needed downstream

    # Continue decoding from where the encoded positions actually ended.  For the text
    # path that is start + T; with an image it is far short of it.
    req.rope_pos = (int(pos_ids.max().item()) + 1) if use_mrope else (req.rope_pos + T)

    hidden_last = gemma_norm(x_last[:, -1:, :], ex.w.norm)   # [B, 1, HIDDEN]
    # Only compute lm_head for the last token — avoids [T, VOCAB] tensor at long context.
    return hidden_last, fp8w_bf16a_gemm(hidden_last, ex.w.lm_fp8, ex.w.lm_s)  # [B, 1, VOCAB]

# ── decode helpers ────────────────────────────────────────────────────────────
def attn_decode(h, lw, ex, i, cos, sin):
    B, T, _ = h.shape
    qkv  = fp8w_bf16a_gemm(h, lw.qkv_fp8, lw.qkv_s)
    gate = qkv[..., :Q_HEADS*2*HEAD_DIM].view(B*T, Q_HEADS, 2*HEAD_DIM)[..., HEAD_DIM:].reshape(B, T, -1)
    v    = qkv[..., (Q_HEADS*2 + KV_HEADS)*HEAD_DIM:].view(B, T, KV_HEADS, HEAD_DIM)
    q, k = fused_qk_norm_rope(qkv, lw.qn, lw.kn, cos, sin,
                               Q_HEADS=Q_HEADS, KV_HEADS=KV_HEADS)
    kc, vc = ex.kv[i]
    q4 = q.view(B, T, Q_HEADS, HEAD_DIM)
    k4 = k.view(B, T, KV_HEADS, HEAD_DIM)
    # One Triton kernel over the whole live range [0, kv_seq + T): the GQA group is
    # packed into the query tile so each K/V byte is read once per step, and a single
    # fp32 accumulator runs start to finish.  flash_attn_with_kvcache only applies that
    # packing at seqlen_q == 1, so it re-read the cache ~1.5-1.9x on a T=4 step.
    idx = ex.kv_seq.long() + ex._tok_arange[:T]
    kc.index_copy_(1, idx, k4)
    vc.index_copy_(1, idx, v)
    out = fused_decode_attn(q4, kc, vc, ex.kv_seq, KV_HEADS,
                            HEAD_DIM ** -0.5, nsplit=FUSED_DECODE_NSPLIT)
    gate_out = out.reshape(B, T, -1) * torch.sigmoid(gate)
    return fp8w_bf16a_gemm(gate_out, lw.o_fp8, lw.o_s)


GQA_GROUP = Q_HEADS // KV_HEADS
_NEG_INF  = -3.0e38   # finite-but-negligible stand-in for -inf; exp() of it underflows to 0


def dn_decode_spec_t4(h, lw, ex, i):
    """T4 conv/recurrence fusion; preserve all three speculative rollback states."""
    B = h.shape[0]
    assert B == 1, "GDN T4 kernel supports the single-session executor only"
    qk_inner = DN_KEY_HEADS * DN_DIM
    v_inner = DN_VAL_HEADS * DN_DIM
    conv, rec_in, _, _, _, _, mid0, mid1, mid2 = ex.dn[i]
    out = fp8w_bf16a_gemm(h, lw.in_fp8, lw.in_s)
    iqkv, iz, ib = lw.in_split
    qkv, z, b, a = out.split([iqkv, iz, ib, ib], dim=-1)
    qkv_all = causal_conv1d_t4(qkv, conv, mid0, mid1, mid2, lw.conv_w)
    q = qkv_all[..., :qk_inner].view(B, 4, DN_KEY_HEADS, DN_DIM)
    k = qkv_all[..., qk_inner:2*qk_inner].view(B, 4, DN_KEY_HEADS, DN_DIM)
    v = qkv_all[..., 2*qk_inner:].view(B, 4, DN_VAL_HEADS, DN_DIM)
    out4, rec0, rec1, rec2 = gdn_t4(lw.A_log, a, b, lw.dt, q, k, v,
                                  rec_in, scale=DN_DIM ** -0.5)
    if ex.capturing:
        ex.dn[i][2] = rec0
        ex.dn[i][3] = rec1
        ex.dn[i][4] = rec2
    gated = gdn_norm4_contiguous(out4, z, lw.normw)
    return fp8w_bf16a_gemm(gated.view(B, 4, v_inner), lw.out_fp8, lw.out_s)

def layer_decode(x, prev_down, lw, ex, i, cos, sin):
    # prev_down: down_proj output from previous layer (None only for layer 0).
    if prev_down is None:
        h = gemma_rms_norm(x, lw.norm1)
    else:
        x.add_(prev_down)
        h = gemma_rms_norm(x, lw.norm1)
    if i in ATTN_LAYERS:
        h = attn_decode(h, lw, ex, i, cos, sin)
    else:
        h = dn_decode_spec_t4(h, lw, ex, i)
    x.add_(h)
    h2 = gemma_rms_norm(x, lw.norm2)
    gate, up = fp8w_bf16a_gemm(h2, lw.gateup_fp8, lw.gateup_s).chunk(2, dim=-1)
    act = F.silu(gate) * up
    return x, fp8w_bf16a_gemm(act, lw.down_fp8, lw.down_s)  # return down un-added

# ── MTP helpers ───────────────────────────────────────────────────────────────
def _mtp_attn(h, ex, cos, sin):
    B, T, _ = h.shape
    w    = ex.w
    qkv  = fp8w_bf16a_gemm(h, w.mtp.qkv_fp8, w.mtp.qkv_s)
    gate = qkv[..., :Q_HEADS*2*HEAD_DIM].view(B*T, Q_HEADS, 2*HEAD_DIM)[..., HEAD_DIM:].reshape(B, T, -1)
    v    = qkv[..., (Q_HEADS*2 + KV_HEADS)*HEAD_DIM:].view(B, T, KV_HEADS, HEAD_DIM)
    q, k = fused_qk_norm_rope(qkv, w.mtp.qn, w.mtp.kn, cos, sin,
                               Q_HEADS=Q_HEADS, KV_HEADS=KV_HEADS)
    out = flash_attn_with_kvcache(q.view(B, T, Q_HEADS, HEAD_DIM), ex.mtp_kc, ex.mtp_vc,
                                  k=k.view(B, T, KV_HEADS, HEAD_DIM), v=v,
                                  cache_seqlens=ex.mtp_seq, causal=True)
    ex.mtp_seq.clamp_(max=ex.mtp_max_len - T)   # guard: saturate rather than run off the buffer
    ex.mtp_seq += T
    gate_out = out.reshape(B, T, -1) * torch.sigmoid(gate)
    return fp8w_bf16a_gemm(gate_out, w.mtp.o_fp8, w.mtp.o_s)

def _mtp_body(h, ex, cos, sin):
    w = ex.w
    h_n = gemma_rms_norm(h, w.mtp.norm1)
    attn_out = _mtp_attn(h_n, ex, cos, sin)
    h.add_(attn_out)
    h_n2 = gemma_rms_norm(h, w.mtp.norm2)
    gate, up = fp8w_bf16a_gemm(h_n2, w.mtp.gateup_fp8, w.mtp.gateup_s).chunk(2, dim=-1)
    h.add_(fp8w_bf16a_gemm(F.silu(gate) * up, w.mtp.down_fp8, w.mtp.down_s))
    # Draft logits over the shortlist (see DRAFT_VOCAB_PATH), or the full vocab
    # when no shortlist is loaded.  Either way these are proposals only.
    lm_w, lm_s = ((w.draft_lm_fp8, w.draft_lm_s) if w.draft_ids is not None
                  else (w.lm_fp8, w.lm_s))
    return h, fp8w_bf16a_gemm(gemma_rms_norm(h, w.mtp.norm), lm_w, lm_s)

def _draft_sample(draft_logits, w):
    """Gumbel-sample the draft head and return a real vocabulary id as [1, 1].

    draft_logits is [K] when a shortlist is loaded, so the argmax is a shortlist
    position and has to be mapped back through w.draft_ids.
    """
    idx = _gumbel_argmax(draft_logits)
    if w.draft_ids is not None:
        idx = w.draft_ids.gather(0, idx.reshape(-1)).reshape(idx.shape)
    return idx.view(1, 1)

def _mtp_fc(hidden, cur_id, ex):
    w = ex.w
    embed = F.embedding(cur_id, w.embed)
    cat = torch.cat([gemma_rms_norm(embed,  w.mtp.pre_fc_norm_e),
                     gemma_rms_norm(hidden, w.mtp.pre_fc_norm_h)], dim=-1)
    return fp8w_bf16a_gemm(cat, w.mtp.fc_fp8, w.mtp.fc_s)

def _mtp_prefill(hidden, logits, ex, last_pos: int):
    # Run MTP on the last token only — avoids [T, VOCAB] and T-length attention at long context.
    # last_pos: absolute RoPE position of the last prefilled token (req.pos - 1 after _prefill).
    # hidden is [B, 1, HIDDEN] — _prefill always trims to the last token.
    B, T, _ = hidden.shape
    last_id     = _gumbel_argmax(logits[:, -1, :].float()).unsqueeze(-1)   # [B, 1]
    last_hidden = hidden[:, -1:, :]               # [B, 1, HIDDEN]
    cos, sin    = build_rope(1, offset=last_pos)
    _, mtp_logits = _mtp_body(_mtp_fc(last_hidden, last_id, ex), ex, cos, sin)
    draft_logits = mtp_logits[:, -1:, :].detach().clone()   # [1, 1, K] (or VOCAB)
    draft_id = _draft_sample(draft_logits[0, 0].float(), ex.w)
    return draft_id, draft_logits

def _mtp_forward(hidden, cur_id, ex, cos, sin):
    return _mtp_body(_mtp_fc(hidden, cur_id, ex), ex, cos, sin)

# ── ViT forward (called only during prefill with images) ─────────────────────

# Vision position tables are pure functions of the patch grid, and every eval turn
# feeds the same resolution — cache them instead of rebuilding per request.  Bounded
# because _smart_resize maps arbitrary aspect ratios to many distinct grids and the
# pos_emb entry alone is ~8 MiB at 720p; the eval only ever populates one.
_VIT_CACHE_MAX = 4
_vit_rope_cache: dict = {}
_vit_pos_cache:  dict = {}


def _vit_cache_put(cache: dict, key, value):
    if len(cache) >= _VIT_CACHE_MAX:
        cache.clear()
    cache[key] = value
    return value


def _vit_rope(H, W, vit_w):
    hit = _vit_rope_cache.get((H, W))
    if hit is not None:
        return hit
    return _vit_cache_put(_vit_rope_cache, (H, W), _vit_rope_uncached(H, W, vit_w))


def _vit_pos_embed(H, W, vit_w):
    """Interpolated + merge-interleaved position embedding for an H x W patch grid."""
    hit = _vit_pos_cache.get((H, W))
    if hit is not None:
        return hit
    M       = vit_w.merge
    # bilinear-interpolate pos_emb (align_corners=True matches linspace(0, grid_sz-1, H))
    grid_sz = int(vit_w.pos_emb.shape[0] ** 0.5)
    pos = vit_w.pos_emb.reshape(1, grid_sz, grid_sz, vit_w.hidden).permute(0, 3, 1, 2)
    pos = F.interpolate(pos.float(), size=(H, W), mode='bilinear', align_corners=True).to(DTYPE)
    pos = pos.permute(0, 2, 3, 1).reshape(H * W, vit_w.hidden)
    # apply merge-size interleaving to pos_emb (matching fast_pos_embed_interpolate)
    pos = pos.reshape(H // M, M, W // M, M, vit_w.hidden).permute(0, 2, 1, 3, 4).reshape(H * W, vit_w.hidden)
    return _vit_cache_put(_vit_pos_cache, (H, W), pos)


def _vit_rope_uncached(H, W, vit_w):
    hdim  = vit_w.hidden // vit_w.heads
    M     = vit_w.merge
    # inv_freq: arange(0, hdim//2, 2) / (hdim//2) — matches VisionRotaryEmbedding
    half  = hdim // 2
    inv   = 1.0 / (VIT_THETA ** (torch.arange(0, half, 2, device=DEVICE).float() / half))

    # h pos_ids with spatial_merge_size interleaving
    hpos = torch.arange(H, device=DEVICE).unsqueeze(1).expand(H, W)
    hpos = hpos.reshape(H // M, M, W // M, M).permute(0, 2, 1, 3).flatten()
    wpos = torch.arange(W, device=DEVICE).unsqueeze(0).expand(H, W)
    wpos = wpos.reshape(H // M, M, W // M, M).permute(0, 2, 1, 3).flatten()

    # lookup: [N, len(inv)] each axis, cat → [N, 2*len(inv)], then duplicate → [N, hdim]
    fh    = torch.outer(hpos.float(), inv)               # [H*W, half//2]
    fw    = torch.outer(wpos.float(), inv)               # [H*W, half//2]
    freqs = torch.cat([fh, fw], dim=-1)                  # [H*W, half]  (=hdim//2)
    freqs = torch.cat([freqs, freqs], dim=-1)            # [H*W, hdim]  (duplicated)
    return freqs.cos().to(DTYPE), freqs.sin().to(DTYPE)

def _vit_apply_rope(q, k, cos, sin):
    # cos/sin are [N, hdim] with second half duplicated; only need first half
    half = q.shape[-1] // 2
    c = cos[:, :half].unsqueeze(1)   # [N, 1, half]
    s = sin[:, :half].unsqueeze(1)
    q1, q2 = q[..., :half], q[..., half:]
    k1, k2 = k[..., :half], k[..., half:]
    q_out = torch.empty_like(q)
    q_out[..., :half] = q1 * c - q2 * s
    q_out[..., half:] = q2 * c + q1 * s
    k_out = torch.empty_like(k)
    k_out[..., :half] = k1 * c - k2 * s
    k_out[..., half:] = k2 * c + k1 * s
    return q_out, k_out

def _vit_block(x, vb, cos, sin, vit_w):
    N    = x.shape[0]
    hdim = vit_w.hidden // vit_w.heads
    h_fp8, sa = fused_layer_norm_fp8_tensor(x, vb.n1w, vb.n1b)
    qkv  = (fp8_linear_tensor(h_fp8, sa, vb.qkv_fp8, vb.qkv_s) + vb.qkv_b).reshape(N, 3, vit_w.heads, hdim)
    q, k, v = qkv.unbind(dim=1)
    q, k    = vit_rope(q, k, cos, sin)
    attn = flash_attn_func(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0))  # [1,N,H,D]
    attn_fp8, sa2 = fp8_quant_tensor(attn.reshape(N, -1))
    fused_add_bias_(x, fp8_linear_tensor(attn_fp8, sa2, vb.proj_fp8, vb.proj_s), vb.proj_b)
    h_fp8, sa = fused_layer_norm_fp8_tensor(x, vb.n2w, vb.n2b)
    fc1_fp8, sa2 = fused_bias_gelu_fp8q(fp8_linear_tensor(h_fp8, sa, vb.fc1_fp8, vb.fc1_s), vb.fc1_b)
    fused_add_bias_(x, fp8_linear_tensor(fc1_fp8, sa2, vb.fc2_fp8, vb.fc2_s), vb.fc2_b)
    return x

def _vit_forward_eager(pixel_values, grid_thw, vit_w):
    M = vit_w.merge   # spatial_merge_size

    # patch embedding: pixel_values already flattened [N_patches, 3*T*P*P], weight pre-reshaped at load
    x = F.linear(pixel_values, vit_w.patch_w, vit_w.patch_b)  # [N_patches, hidden]

    outputs = []
    offset  = 0
    for (T, H, W) in grid_thw.tolist():
        n  = T * H * W
        xi = x[offset:offset + n]

        pos = _vit_pos_embed(H, W, vit_w)
        xi  = xi.reshape(T, H * W, vit_w.hidden) + pos.unsqueeze(0)
        xi  = xi.reshape(n, vit_w.hidden)

        cos, sin = _vit_rope(H, W, vit_w)
        cos = cos.repeat(T, 1); sin = sin.repeat(T, 1)
        for vb in vit_w.blocks:
            xi = _vit_block(xi, vb, cos, sin, vit_w)

        # spatial merge: patches already block-interleaved, so view(-1, M²·hidden) is correct
        xi = F.layer_norm(xi, [vit_w.hidden], vit_w.mn_w, vit_w.mn_b)
        xi = xi.view(T * (H // M) * (W // M), M * M * vit_w.hidden)
        xi_fp8, sa = fp8_quant_tensor(xi)
        xi = F.gelu(fp8_linear_tensor(xi_fp8, sa, vit_w.mfc1_fp8, vit_w.mfc1_s) + vit_w.mfc1_b, approximate='tanh')
        xi_fp8, sa = fp8_quant_tensor(xi)
        xi = fp8_linear_tensor(xi_fp8, sa, vit_w.mfc2_fp8, vit_w.mfc2_s) + vit_w.mfc2_b

        outputs.append(xi)
        offset += n

    return torch.cat(outputs, dim=0)


VIT_CUDA_GRAPH = os.environ.get("VIT_CUDA_GRAPH", "1") == "1"
VIT_GRAPH_MAX_SHAPES = 2


def vit_forward(pixel_values, grid_thw, vit_w):
    """Single-image graph cache for the serialized inference executor.

    Each replay copies fresh pixels and recomputes all visual layers. Multi-image
    inputs and shapes beyond the bounded cache use eager. The returned graph
    output is borrowed until the next call (prefill immediately copies it into
    its embedding tensor). Weights must remain immutable while graphs exist.
    """
    if not VIT_CUDA_GRAPH or torch.is_grad_enabled() or grid_thw.shape[0] != 1:
        return _vit_forward_eager(pixel_values, grid_thw, vit_w)
    grid = tuple(tuple(row) for row in grid_thw.tolist())
    key = (grid, tuple(pixel_values.shape), pixel_values.dtype, pixel_values.device,
           id(flash_attn_func))
    cache = getattr(vit_w, "_cuda_graph_cache", None)
    if cache is None:
        cache = vit_w._cuda_graph_cache = {}
    entry = cache.get(key)
    if entry is None:
        if len(cache) >= VIT_GRAPH_MAX_SHAPES:
            return _vit_forward_eager(pixel_values, grid_thw, vit_w)
        static_pixels = torch.empty_like(pixel_values)
        static_pixels.copy_(pixel_values)
        cpu_grid = torch.tensor(grid, dtype=torch.long)
        stream = torch.cuda.Stream(device=pixel_values.device)
        stream.wait_stream(torch.cuda.current_stream(pixel_values.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                _vit_forward_eager(static_pixels, cpu_grid, vit_w)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = _vit_forward_eager(static_pixels, cpu_grid, vit_w)
        entry = (graph, static_pixels, output)
        cache[key] = entry
        print(f"[ViT graph] captured grid={grid}, cached_shapes={len(cache)}", flush=True)
    graph, static_pixels, output = entry
    static_pixels.copy_(pixel_values)
    graph.replay()
    return output



# ── executor ──────────────────────────────────────────────────────────────────
class GraphExecutor:
    """Single-slot MTP inference engine. Owns weights, CUDA buffers, and the captured graph."""

    def __init__(self, w, max_len=MAX_LEN):
        self.max_len = max_len
        self.w = w
        self.reasoning_temperature = temperature_from_env("REASONING_TEMPERATURE")
        self.action_temperature = temperature_from_env("ACTION_TEMPERATURE")
        self.reasoning_top_p = top_p_from_env("REASONING_TOP_P")
        self.temperature_phase = torch.zeros((), dtype=torch.bool, device=DEVICE)
        self.kv_seq      = torch.zeros(1, dtype=torch.int32, device=DEVICE)  # shared across all attn layers
        self.kv, self.dn = {}, {}
        for i in range(N_LAYERS):
            if i in ATTN_LAYERS:
                self.kv[i] = [
                    torch.zeros(1, max_len, KV_HEADS, HEAD_DIM, dtype=DTYPE, device=DEVICE),
                    torch.zeros(1, max_len, KV_HEADS, HEAD_DIM, dtype=DTYPE, device=DEVICE),
                ]
            else:
                qkv_inner = (DN_KEY_HEADS * 2 + DN_VAL_HEADS) * DN_DIM
                conv      = torch.zeros(1, DN_CONV - 1, qkv_inner, dtype=DTYPE, device=DEVICE).permute(0, 2, 1)
                rec_in    = torch.zeros(1, DN_VAL_HEADS, DN_DIM, DN_DIM, dtype=torch.float32, device=DEVICE)
                conv_mid0 = torch.zeros_like(conv)
                conv_mid1 = torch.zeros_like(conv)
                conv_mid2 = torch.zeros_like(conv)
                # [0]=conv [1]=rec_in [2]=rec0 [3]=rec1 [4]=rec2 [5]=rec3 (set at capture)
                # [6]=conv_mid0  [7]=conv_mid1  [8]=conv_mid2
                self.dn[i] = [conv, rec_in, None, None, None, None, conv_mid0, conv_mid1, conv_mid2]
        rope_cos, rope_sin = build_rope(max_len)
        self.rope_cos  = rope_cos   # ring buffer: slot = pos % max_len
        self.rope_sin  = rope_sin
        self.mtp_max_len = min(max_len, MTP_KV_LEN)   # step-granular, not token-granular
        self.mtp_kc   = torch.zeros(1, self.mtp_max_len, KV_HEADS, HEAD_DIM, dtype=DTYPE, device=DEVICE)
        self.mtp_vc   = torch.zeros(1, self.mtp_max_len, KV_HEADS, HEAD_DIM, dtype=DTYPE, device=DEVICE)
        self.mtp_seq  = torch.zeros(1, dtype=torch.int32, device=DEVICE)
        self.tok           = torch.zeros(1, 4, dtype=torch.long, device=DEVICE)
        self.cos           = torch.zeros(4, ROT_DIMS, dtype=DTYPE, device=DEVICE)
        self.sin           = torch.zeros(4, ROT_DIMS, dtype=DTYPE, device=DEVICE)
        self.mtp_cos       = torch.zeros(1, ROT_DIMS, dtype=DTYPE, device=DEVICE)
        self.mtp_sin       = torch.zeros(1, ROT_DIMS, dtype=DTYPE, device=DEVICE)
        self.mtp_hidden_in = torch.zeros(1, 1, HIDDEN, dtype=DTYPE, device=DEVICE)
        self.mtp_tok_in    = torch.zeros(1, 1, dtype=torch.long, device=DEVICE)
        self.graph       = None
        self.capturing   = False
        self._close_ids  = None                  # lazily built by close_turn_ids()
        self._step_kv_rows  = 0                  # KV rows the last decode step kept
        self.tail_unbacked  = False              # last reply's final token lacks a row
        self._tok_arange = torch.arange(4, device=DEVICE)   # KV append offsets, graph-safe
        self.stream_copy = torch.cuda.Stream()   # side stream: async dn/kv copies between g1→g2
        # Dense view of the shortlisted draft distribution for spec_sample_t4.  Only
        # the shortlist columns are ever written after this; the rest stay _Q_NEG for
        # the process's life, which is what makes q(x)=0 off the shortlist free.
        self.q_dense = (torch.full((3, VOCAB), _Q_NEG, dtype=torch.float32, device=DEVICE)
                        if w.draft_ids is not None else None)
        self.setup_graph()

    def reset(self):
        """Clear all state for a new conversation."""
        self.stream_copy.synchronize()           # drain any pending async copies first
        self.kv_seq.zero_()
        for conv, rec_in, *_ in self.dn.values():
            conv.zero_()
            rec_in.zero_()
        self.mtp_seq.zero_()

    def _apply_rope_shift(self, rope_count: int, offset: int, new_seq: int):
        """Apply inverse RoPE rotation of rope_count positions to K entries [offset, new_seq).

        After shifting the KV buffer left, each retained K entry was encoded at absolute
        position p but should represent position p - δ.  Since R(p-δ) = R(-δ)·R(p), a
        single position-independent rotation R(-δ) corrects all entries — same rotation
        for every token, applied once per eviction.

        δ is the evicted region's span in *M-RoPE positions*, not tokens: an image
        occupies 880 KV slots but only max(grid_h, grid_w) positions, so rotating by the
        token count would over-rotate every retained key by 840 per evicted image.  All
        three M-RoPE sections shift by the same δ, so one scalar rotation still covers
        the interleaved layout.

        Inverse rotation uses cos(δ·freq) unchanged and negates sin(δ·freq).
        V vectors carry no positional encoding and are left untouched.
        """
        n = new_seq - offset
        if n <= 0:
            return
        cos_c, sin_c = self._spinback_factors(rope_count)
        for kc, _ in self.kv.values():
            self._spin_back(kc, offset, new_seq, cos_c, sin_c)

    @staticmethod
    def _spinback_factors(rope_count: int):
        """cos/sin of the inverse rotation by rope_count M-RoPE positions."""
        half     = ROT_DIMS // 2
        inv_freq = 1.0 / (RUNTIME_THETA ** (torch.arange(0, half, device=DEVICE).float() / half))
        angle    = (rope_count * inv_freq).to(DTYPE)
        return angle.cos().repeat(2), angle.sin().repeat(2)   # each [ROT_DIMS]

    @staticmethod
    def _spin_back(kc, offset: int, new_seq: int, cos_c, sin_c):
        """Rotate K entries [offset, new_seq) of one cache in place."""
        half  = ROT_DIMS // 2
        k     = kc[0, offset:new_seq, :, :ROT_DIMS]             # [n, KV_HEADS, ROT_DIMS]
        k_rot = torch.cat([-k[..., half:], k[..., :half]], dim=-1)
        kc[0, offset:new_seq, :, :ROT_DIMS] = k * cos_c - k_rot * sin_c

    def evict_mtp_span(self, offset: int, mtp_count: int, rope_count: int) -> bool:
        """Remove one MTP span and spin the surviving suffix back in place.

        Entries before offset retain both their values and their positions.  The
        suffix moves left by mtp_count entries and its keys rotate back by
        rope_count positions.  A turn can have no draft entries: mtp_count == 0
        still rotates the later entries when that turn's text/image span is
        removed from the main cache.
        """
        seq = self.mtp_seq.item()
        if (offset < 0 or mtp_count < 0 or offset + mtp_count > seq
                or rope_count < 0):
            return False
        new_seq = seq - mtp_count
        if new_seq > offset:
            if mtp_count:
                # The source and destination may overlap.
                self.mtp_kc[0, offset:new_seq].copy_(
                    self.mtp_kc[0, offset + mtp_count:seq].clone())
                self.mtp_vc[0, offset:new_seq].copy_(
                    self.mtp_vc[0, offset + mtp_count:seq].clone())
            if rope_count:
                cos_c, sin_c = self._spinback_factors(rope_count)
                self._spin_back(self.mtp_kc, offset, new_seq, cos_c, sin_c)
        self.mtp_seq -= mtp_count
        return True

    def evict_oldest_mtp(self, mtp_count: int, rope_count: int) -> None:
        """Drop the oldest mtp_count entries from the MTP draft cache.

        The speculative cache used to be zeroed outright on every eviction, on the
        grounds that its entries are decode-step granular and a token-unit
        evict_count means nothing to them.  That is true, but the *turn* boundary
        is still well defined — the server books the mtp_seq delta each turn takes
        the same way it books KV rows — and zeroing costs far more than it looked:
        under a sliding window eviction fires every turn, so the draft head never
        held more than the turn it was in, and acceptance sat at 0.41 against the
        0.57 the same build reaches warm (progress.md, *Headroom* item 2).

        So evict them the way the GQA caches are evicted: shift the survivors down
        and spin their keys back by the same M-RoPE span.  MTP keys carry RoPE at
        absolute positions too (_mtp_attn -> fused_qk_norm_rope), so without the
        rotation every retained entry would sit rope_count positions too far away.

        There is no system prefix to preserve here: the MTP cache summarises draft
        steps, not the prompt, so eviction starts at 0.
        """
        if mtp_count < 0:
            return
        seq = self.mtp_seq.item()
        self.evict_mtp_span(0, min(mtp_count, seq), rope_count)

    def evict_turn_span(self, req, evict_count: int, offset: int,
                        rope_count: int | None = None, mtp_count: int | None = None,
                        mtp_offset: int = 0) -> bool:
        """Remove a contiguous turn span without replaying retained history.

        KV rows before offset are preserved.  Rows after the removed span move
        left by evict_count and their K entries rotate back by rope_count M-RoPE
        positions.  This handles both an oldest turn after the system prefix and
        ordinary turns between a reasoning prefix and a newly decoded turn.

        MTP spans use their own decode-step offset/count.  Omit mtp_count only
        when that bookkeeping is unavailable, in which case its cache is cleared.
        Zero-sized spans are supported, including a turn with no MTP entries but
        a nonzero positional span.  Invalid bounds return False before any cache
        or cursor changes.  GDN recurrent/conv state is preserved, as in sliding.
        """
        seq = self.kv_seq.item()
        if rope_count is None:
            rope_count = evict_count
        invalid = (offset < 0 or evict_count < 0 or offset + evict_count > seq
                   or rope_count < 0 or req.pos < evict_count
                   or req.rope_pos < rope_count)
        if mtp_count is not None:
            invalid = invalid or (mtp_offset < 0 or mtp_count < 0
                                  or mtp_offset + mtp_count > self.mtp_seq.item())
        if invalid:
            print(f"[evict] skip: seq={seq} offset={offset} evict_count={evict_count}", flush=True)
            return False

        # Validate both spans before mutating either cache.  Draft entries are
        # step-granular, so neither their offset nor their count can be inferred
        # from the main attention cache's token-granular span.
        if mtp_count is None:
            self.mtp_seq.zero_()
        else:
            self.evict_mtp_span(mtp_offset, mtp_count, rope_count)

        new_seq = seq - evict_count
        if not evict_count:
            if rope_count:
                self._apply_rope_shift(rope_count, offset, new_seq)
        elif os.environ.get("FUSED_SLIDING", "0") == "2":
            from inplace_sliding import inplace_slide
            inplace_slide(self, offset, seq, evict_count, rope_count)
        elif os.environ.get("FUSED_SLIDING", "0") == "1":
            from sliding_kernels import fused_slide
            fused_slide(self, offset, seq, evict_count, rope_count)
        else:
            # The existing fused paths and this reference path accept arbitrary
            # offsets; only the suffix after the removed span is shifted.
            for kc, vc in self.kv.values():
                kc[0, offset:new_seq].copy_(kc[0, offset + evict_count:seq].clone())
                vc[0, offset:new_seq].copy_(vc[0, offset + evict_count:seq].clone())
            if rope_count:
                self._apply_rope_shift(rope_count, offset, new_seq)
        self.kv_seq  -= evict_count
        req.pos      -= evict_count
        req.rope_pos -= rope_count
        return True

    def evict_oldest_turn(self, req, evict_count: int, system_prefix_len: int,
                          rope_count: int | None = None, mtp_count: int | None = None):
        """Evict evict_count tokens from GQA KV caches, starting at system_prefix_len.

        The sliding window drops the oldest (user + assistant) turn by shifting
        the KV buffer contents left, then corrects RoPE encodings via an inverse
        rotation so that req.pos stays bounded by max_len.

        rope_count is that turn's span in M-RoPE positions, which is smaller than
        evict_count whenever the turn carried an image.  Defaults to evict_count for
        callers evicting pure text.

        mtp_count is that turn's span in MTP cache entries.  Omit it and the draft
        cache is dropped wholesale, which is what this did unconditionally before.

        GDN layers (self.dn) hold a fixed-size recurrent state that implicitly
        retains a compressed summary of all past tokens — they are not evictable
        and are left untouched.
        """
        if evict_count <= 0:
            print(f"[evict] skip: seq={self.kv_seq.item()} offset={system_prefix_len} "
                  f"evict_count={evict_count}", flush=True)
            return
        return self.evict_turn_span(req, evict_count, system_prefix_len,
                                    rope_count=rope_count, mtp_count=mtp_count)


    def setup_graph(self):
        """Warmup 3x on zeroed state then capture T=4 speculative decode CUDA graphs."""
        T   = 4
        pos = 0
        w   = self.w
        for _ in range(3):
            self.cos.copy_(self.rope_cos[pos:pos+T])
            self.sin.copy_(self.rope_sin[pos:pos+T])
            x = F.embedding(self.tok, w.embed)
            down = None
            for i, lw in enumerate(w.layers):
                x, down = layer_decode(x, down, lw, self, i, self.cos, self.sin)
            self.kv_seq += T   # external increment — not captured in graph
            x.add_(down)
            hidden = gemma_norm(x, w.norm)
            fp8w_bf16a_gemm(hidden, w.lm_fp8, w.lm_s)
            self.mtp_hidden_in.copy_(hidden[:, 0:1, :])
            self.mtp_cos.copy_(self.rope_cos[pos:pos+1])
            self.mtp_sin.copy_(self.rope_sin[pos:pos+1])
            _mtp_body(_mtp_fc(self.mtp_hidden_in, self.mtp_tok_in, self), self, self.mtp_cos, self.mtp_sin)
            pos += T
        torch.cuda.synchronize()
        self.reset()
        # Graph 1: T=4 main model decode
        g1 = torch.cuda.CUDAGraph()
        self.capturing = True
        with torch.cuda.graph(g1):
            x = F.embedding(self.tok, w.embed)
            down = None
            for i, lw in enumerate(w.layers):
                x, down = layer_decode(x, down, lw, self, i, self.cos, self.sin)
            x.add_(down)
            hidden = gemma_norm(x, w.norm)
            out = fp8w_bf16a_gemm(hidden, w.lm_fp8, w.lm_s)   # [1, T, VOCAB]
        self.capturing = False
        # Graph 2: MTP T=1 decode — exposes output hidden for T=4 draft chaining
        g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g2):
            mtp_h_out, mtp_logits = _mtp_body(
                _mtp_fc(self.mtp_hidden_in, self.mtp_tok_in, self),
                self, self.mtp_cos, self.mtp_sin)
        self.graph          = g1
        self.mtp_graph      = g2
        self.hidden         = hidden       # graph-internal [1, T, HIDDEN]; valid after g1 replay
        self.out_logits     = out          # graph-internal [1, T, VOCAB];  valid after g1 replay
        self.mtp_logits_out = mtp_logits   # graph-internal [1, 1, VOCAB];  valid after g2 replay
        self.mtp_h_out_     = mtp_h_out    # graph-internal [1, 1, HIDDEN]; valid after g2 replay
        self.draft_id       = torch.zeros(1, 1, dtype=torch.long, device=DEVICE)
        dn_vals = list(self.dn.values())
        self._rec_in_list    = [d[1] for d in dn_vals]
        self._rec0_list      = [d[2] for d in dn_vals]
        self._rec1_list      = [d[3] for d in dn_vals]
        self._rec2_list      = [d[4] for d in dn_vals]
        self._conv_list      = [d[0] for d in dn_vals]
        self._conv_mid0_list = [d[6] for d in dn_vals]
        self._conv_mid1_list = [d[7] for d in dn_vals]
        self._conv_mid2_list = [d[8] for d in dn_vals]
        # Snapshot sources indexed by slot: entry i is the GDN state after i+1 slots.
        self._rec_srcs  = [self._rec0_list, self._rec1_list, self._rec2_list]
        self._conv_srcs = [self._conv_mid0_list, self._conv_mid1_list, self._conv_mid2_list]
        if os.environ.get("DECODE_PREAMBLE_GRAPH", "0") == "1":
            from decode_preamble_graph import install
            install(self)

    def _restore_slot(self, i: int) -> None:
        """Roll the GDN conv and recurrent state back to the snapshot after slot i+1.

        Both are `_foreach_copy_`, not a Python loop: this runs on almost every decode
        step (any step that rejects a draft), and 24 individual `conv.copy_()` launches
        cost 0.19 ms of host time against 0.01 ms for the grouped call.  The conv
        tensors are permuted views, but `_foreach_copy_` handles non-contiguous
        operands correctly — dst and src share strides, since `conv_mid*` come from
        `zeros_like(conv)`.
        """
        torch._foreach_copy_(self._rec_in_list, self._rec_srcs[i])
        torch._foreach_copy_(self._conv_list,   self._conv_srcs[i])

    def _rope_at(self, pos, T):
        """Fetch T rows from the ring buffer starting at pos."""
        N   = self.rope_cos.shape[0]
        idx = pos % N
        if idx + T <= N:
            return self.rope_cos[idx:idx+T], self.rope_sin[idx:idx+T]
        # straddles ring boundary — rare (once per max_len steps), just cat
        tail = N - idx
        return (torch.cat([self.rope_cos[idx:], self.rope_cos[:T - tail]]),
                torch.cat([self.rope_sin[idx:], self.rope_sin[:T - tail]]))

    def truncate_step(self, req, keep: int) -> None:
        """Roll the step that just ran back to its first `keep` tokens.

        decode_step_spec4 commits every token it emits, but the caller only finds out
        that a stop token was among them afterwards, so the tokens sampled past it are
        already in the cache.  Dropping the KV rows is not enough: the GDN conv and
        recurrent state advanced through those slots too, and unlike a speculative
        rejection there is no later step to overwrite it.  The per-slot snapshots the
        rejection path uses cover this as well — index i holds the state after i+1
        slots — so roll both back together.
        """
        if keep >= self._step_kv_rows:
            return
        drop          = self._step_kv_rows - keep
        self.kv_seq  -= drop
        req.pos      -= drop
        req.rope_pos -= drop
        if keep < 4:
            self._restore_slot(keep - 1)
        self._step_kv_rows = keep

    def decode_step_spec4(self, req, confirm_id, draft_id):
        """T=4 speculative decode: 3 drafts, sequential rejection, emits 1–4 tokens."""
        if hasattr(self, "spec_preamble_graph"):
            c, rope_s = self._rope_at(req.rope_pos, 4)
            self.cos.copy_(c)
            self.sin.copy_(rope_s)
            self.spec_d0.copy_(draft_id)
            self.spec_q0.copy_(self._prev_mtp_logits)
            self.tok[:, 0:1].copy_(confirm_id)
            self.spec_seed.fill_(req.pos)
            self.spec_preamble_graph.replay()
            d0, d1, d2 = self.spec_d0, self.spec_d1, self.spec_d2
            accept_t, sampled_t = self.spec_accepts, self.spec_sampled
            draft_ids = self.spec_draft_ids
        else:
            d0 = draft_id
            q0_f = self._prev_mtp_logits[0, 0].float()   # [VOCAB] float32 — one allocation

            # ── Generate d1, d2 by chaining MTP before main model ─────────────
            self.mtp_hidden_in.copy_(self.mtp_h_out_)
            self.mtp_tok_in.copy_(d0)
            c, s = self._rope_at(req.rope_pos, 1)
            self.mtp_cos.copy_(c); self.mtp_sin.copy_(s)
            self.mtp_graph.replay()
            q1_f = self.mtp_logits_out[0, 0].float()
            d1 = _draft_sample(q1_f, self.w)

            self.mtp_hidden_in.copy_(self.mtp_h_out_)
            self.mtp_tok_in.copy_(d1)
            c, s = self._rope_at(req.rope_pos + 1, 1)
            self.mtp_cos.copy_(c); self.mtp_sin.copy_(s)
            self.mtp_graph.replay()
            q2_f = self.mtp_logits_out[0, 0].float()
            d2 = _draft_sample(q2_f, self.w)

            # ── Main model: verify [confirm, d0, d1, d2] in one T=4 pass ──────
            self.tok[:, 0:1].copy_(confirm_id)
            self.tok[:, 1:2].copy_(d0)
            self.tok[:, 2:3].copy_(d1)
            self.tok[:, 3:4].copy_(d2)
            c, s = self._rope_at(req.rope_pos, 4)
            self.cos.copy_(c); self.sin.copy_(s)
            self.graph.replay()
            self.kv_seq += 4

            # ── Fused speculative sampling: 2 passes over VOCAB, one sync ────────
            p_f, phases = scale_target(
                self.out_logits[0, :4].float(), self.tok, self.temperature_phase,
                self.reasoning_temperature, self.action_temperature, self.reasoning_top_p)
            # spec_sample_t4 wants q dense over the vocabulary.  With a shortlist, q is
            # zero off the shortlist, so scatter the K logits into a buffer whose other
            # columns were set to _Q_NEG once at init and never change: exp(_Q_NEG-lse)
            # underflows to 0, which is exactly q(x)=0.  The rejection test and the
            # max(0, p-q) residual are then computed against the true sparse q, so the
            # sampled distribution is still exactly p.  ~24 KB of writes per step
            # instead of the 3 MB stack this replaces.
            if self.w.draft_ids is not None:
                self.q_dense[:, self.w.draft_ids] = torch.stack([q0_f, q1_f, q2_f])
                q_f = self.q_dense
            else:
                q_f = torch.stack([q0_f, q1_f, q2_f])  # [3, VOCAB]
            # Build the draft-id vector on device.  This used to be
            # `torch.tensor([d0.item(), d1.item(), d2.item()])`, which forced three GPU→CPU
            # syncs *before* spec_sample_t4 could be launched — so the host blocked until g1
            # had finished, then launched, then blocked again on the `.tolist()` below.  A
            # device-side cat lets spec_sample_t4 queue up directly behind g1 and leaves the
            # step with a single sync.
            draft_ids    = torch.cat([d0, d1, d2]).view(3)
            log_rand_acc = torch.rand(3, device=DEVICE).log_()
            accept_t, sampled_t = spec_sample_t4(p_f, q_f, draft_ids, log_rand_acc, seed=req.pos)
            commit_verified_phase(self.temperature_phase, phases, accept_t)
        if DECODE_HOST_BATCH:
            # Collect emitted-token metadata in the same blocking transfer as acceptance.
            # Future MTP work can then remain asynchronous while run() checks stop IDs.
            metadata = torch.cat([accept_t, sampled_t, draft_ids.to(torch.int32)]).tolist()
            accepts, sampled, draft_cpu = metadata[:3], metadata[3:7], metadata[7:]
        else:
            accepts = accept_t.tolist()
            sampled = sampled_t.tolist()
        accept_count = accepts.index(0) if 0 in accepts else 3

        drafts  = [d0, d1, d2]
        emitted = drafts[:accept_count]
        # KV rows this step keeps: [confirm, d0 .. d(k-1)].  The token emitted last is
        # sampled from this step's logits and only gets a row when the next step writes
        # it as `confirm`, so it is always one ahead of the cache.
        self._step_kv_rows = accept_count + 1

        if accept_count == 3:
            bonus = sampled_t[3:4].view(1, 1) if DECODE_HOST_BATCH else torch.tensor([[sampled[3]]], dtype=torch.long, device=DEVICE)
            emitted = emitted + [bonus]
            req.pos      += 4
            req.rope_pos += 4
            next_tok         = bonus
            next_hidden_slot = 3
        else:
            k    = accept_count
            corr = sampled_t[k:k+1].view(1, 1) if DECODE_HOST_BATCH else torch.tensor([[sampled[k]]], dtype=torch.long, device=DEVICE)
            emitted = emitted + [corr]
            req.pos      += k + 1
            req.rope_pos += k + 1
            self.kv_seq -= (3 - k)
            next_tok         = corr
            next_hidden_slot = k
            self._restore_slot(k)

        if DECODE_HOST_BATCH:
            self._emitted_token_ids = draft_cpu[:accept_count] + [sampled[accept_count]]

        # The two MTP replays above were conditioned on d0 and d1 and wrote an entry each.
        # If those drafts were rejected the entries describe tokens that never made it
        # into the sequence, so drop them the way the main model drops its KV rows.
        if MTP_ROLLBACK and accept_count < 2:
            self.mtp_seq -= (2 - accept_count)

        # ── Prepare next step's d0 via MTP ────────────────────────────────
        mtp_pos = req.rope_pos - 1
        c, s = self._rope_at(mtp_pos, 1)
        self.mtp_hidden_in.copy_(self.hidden[:, next_hidden_slot:next_hidden_slot+1, :])
        self.mtp_tok_in.copy_(next_tok)
        self.mtp_cos.copy_(c); self.mtp_sin.copy_(s)
        self.mtp_graph.replay()

        self._prev_mtp_logits = self.mtp_logits_out.detach().clone()
        next_d0 = _draft_sample(self.mtp_logits_out[0, 0].float(), self.w)
        self.draft_id.copy_(next_d0)
        return emitted, accept_count, next_d0

    # Token IDs for the assistant-turn close sequence.
    _IM_END_ID  = 248046   # <|im_end|>
    _NEWLINE_ID = 198      # \n

    def turn_tail_ids(self, tail: int | None, already_closed: bool) -> torch.Tensor:
        """Ids the next prefill must write to finish the previous assistant turn.

        Three things can be owed, in order: the last generated token if the decode
        loop left it without a KV row (see run()), the <|im_end|> that terminates the
        turn, and the newline after it.

        The <|im_end|> is skipped when the reply already ended with one — it is a
        stop token, so a turn can end on it, and adding the close's copy on top would
        write it twice.

        These used to be written by replaying the T=4 decode graph, which cost a whole
        main-model forward pass per turn *and* corrupted the GDN state: dn_decode_spec_t4
        advances conv and rec_in through all four slots, so the two newline pad tokens in
        slots [2:4] were permanently folded into every linear-attention layer's recurrent
        state even though kv_seq only advanced by 2.  Carrying them into the next
        prefill costs ~0.2 ms and advances the recurrent state by exactly the real tokens.
        """
        ids = [] if tail is None else [tail]
        if not already_closed:
            ids.append(self._IM_END_ID)
        ids.append(self._NEWLINE_ID)
        return torch.tensor([ids], dtype=torch.long, device=DEVICE)

    @torch.inference_mode()
    def prefill(self, req, input_ids, pixel_values=None, grid_thw=None):
        kv_fill = req.pos
        assert kv_fill + input_ids.shape[1] <= self.max_len, \
            f"KV buffer full: {kv_fill} + {input_ids.shape[1]} exceeds max_len {self.max_len}"
        hidden, logits = _prefill(input_ids, self, req, pixel_values, grid_thw)
        init_draft, init_draft_logits = _mtp_prefill(hidden, logits, self, last_pos=req.rope_pos - 1)
        self._prev_mtp_logits = init_draft_logits
        # Prime mtp_h_out_ so decode_step_spec4 can chain d1/d2 from real hidden state.
        c, s = self._rope_at(req.rope_pos - 1, 1)
        self.mtp_cos.copy_(c); self.mtp_sin.copy_(s)
        self.mtp_graph.replay()
        return logits, init_draft

    @torch.inference_mode()
    def run(self, req, tok_id, init_draft, max_new_tokens=20):
        """Speculative decode loop. Returns (tokens, accept_rate, n_steps)."""
        ACTION_END_ID = 248078   # <|action_end|>
        IM_END_ID     = 248046   # <|im_end|>


        self.temperature_phase.zero_()
        generated = [tok_id.item()]
        confirm   = tok_id
        draft     = init_draft
        drafted   = accepted = 0
        slot_accepts = [0, 0, 0]
        # Between steps the cache is always exactly one token behind the text: the
        # freshly sampled token gets its row when the next step writes it as `confirm`.
        # The caller settles that debt by carrying the token into the next prefill.
        self.tail_unbacked = True

        def _done(tok):
            return tok in (ACTION_END_ID, IM_END_ID)

        def _store(d=drafted):
            n_steps = max(d // 3, 1)
            self._slot_accept_rates = [s / n_steps for s in slot_accepts]

        while len(generated) < max_new_tokens and not _done(generated[-1]):
            emitted, n_acc, next_draft = self.decode_step_spec4(req, confirm, draft)
            drafted  += 3
            accepted += n_acc
            for s in range(n_acc):
                slot_accepts[s] += 1
            for idx, tok in enumerate(emitted):
                generated.append(self._emitted_token_ids[idx] if DECODE_HOST_BATCH else tok.item())
                if _done(generated[-1]) or len(generated) >= max_new_tokens:
                    # Slots 0..idx+1 of this step back [confirm, e0..e_idx].  Anything
                    # emitted after e_idx was sampled past the stop and must not stay
                    # in the cache; e_idx itself is only backed if it is not the last
                    # entry, which is the one still awaiting its row.
                    if idx < len(emitted) - 1:
                        self.truncate_step(req, idx + 2)
                        self.tail_unbacked = False
                    _store(drafted)
                    return generated[:max_new_tokens], accepted / drafted, drafted
            confirm = emitted[-1]
            draft   = next_draft

        _store(drafted)
        return generated[:max_new_tokens], accepted / drafted if drafted else 0.0, drafted

    def run_streaming(self, req, tok_id, init_draft, max_new_tokens=20):
        """Speculative decode loop. Yields token ids one at a time for SSE streaming.
        Stores accept_rate, slot_accepts, n_steps as self._stream_* after completion."""
        ACTION_END_ID = 248078
        IM_END_ID     = 248046


        self.temperature_phase.zero_()
        n_generated = 1   # tok_id already emitted by caller before iterating
        confirm     = tok_id
        draft       = init_draft
        drafted = accepted = 0
        slot_accepts = [0, 0, 0]
        self.tail_unbacked = True   # see run(): the cache trails the text by one token

        def _done(tok):
            return tok in (ACTION_END_ID, IM_END_ID)

        def _store_stats():
            n_steps = drafted // 3 if drafted else 1
            self._stream_accept_rate  = accepted / drafted if drafted else 0.0
            self._stream_slot_accepts = [s / n_steps for s in slot_accepts]
            self._stream_n_steps      = drafted
            self._stream_n_generated  = n_generated

        while n_generated < max_new_tokens and not _done(confirm.item()):
            emitted, n_acc, next_draft = self.decode_step_spec4(req, confirm, draft)
            drafted  += 3
            accepted += n_acc
            for s in range(n_acc):
                slot_accepts[s] += 1
            for idx, tok in enumerate(emitted):
                tid = self._emitted_token_ids[idx] if DECODE_HOST_BATCH else tok.item()
                yield tid
                n_generated += 1
                if _done(tid) or n_generated >= max_new_tokens:
                    if idx < len(emitted) - 1:
                        self.truncate_step(req, idx + 2)
                        self.tail_unbacked = False
                    confirm = tok
                    _store_stats()
                    return
            confirm = emitted[-1]
            draft   = next_draft

        _store_stats()

# ── oracle collection ─────────────────────────────────────────────────────────
@torch.inference_mode()
def verify():
    # oracle.pt is the June gi_llava_bc700_mix_5epoch oracle and is only valid for
    # that checkpoint; point ORACLE_PT at one collected from the model under test
    # (collect_oracle.py).  Records may store prefill_logits as just the last row.
    oracle = os.environ.get("ORACLE_PT", "oracle.pt")
    print(f"oracle: {oracle}")
    records = torch.load(oracle, weights_only=False)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    print("loading weights...")
    w   = load_weights(MODEL_PATH)
    ex  = GraphExecutor(w)

    # Quality: prefill accuracy + MTP acceptance rate + token match
    top1s, kls, rates, matches = [], [], [], []
    for rec in records:
        ids = rec["input_ids"].unsqueeze(0).to(DEVICE)
        ref = rec["prefill_logits"].to(DEVICE).float()
        ex.reset(); req = Req()

        # oracle.pt may be text-only (no vision tensors); prefill without them then.
        pv  = rec["pixel_values"].to(DEVICE, dtype=DTYPE) if "pixel_values"   in rec else None
        thw = rec["image_grid_thw"].to(DEVICE)            if "image_grid_thw" in rec else None
        logits, init_draft = ex.prefill(req, ids, pixel_values=pv, grid_thw=thw)

        our      = logits[0, -1].float()   # [B,1,VOCAB] → [VOCAB]
        ref_last = ref[-1].float()
        # exclude vision boundary tokens — their next-token logit is never sampled
        ids_1d = rec["input_ids"]
        last_id = ids_1d[-1].item()
        if last_id in (IMAGE_TOKEN_ID, VISION_START_ID, VISION_END_ID):
            top1 = float('nan'); kl = float('nan')
        else:
            top1 = (our.argmax() == ref_last.argmax()).float().item()
            kl   = (ref_last.softmax(-1).clamp(1e-12) * (ref_last.log_softmax(-1) - our.log_softmax(-1))).sum().item()
        top1s.append(top1); kls.append(kl)

        tok_id = _gumbel_argmax(logits[0, -1].float()).view(1, 1)
        gen, rate, _ = ex.run(req, tok_id, init_draft, max_new_tokens=60)
        rates.append(rate)

        match = (gen == rec["generated_ids"])
        matches.append(match)
        decoded = tok.decode(gen, skip_special_tokens=False)
        print(f"{rec['prompt'][:44]!r}  top1={top1:.3f}  kl={kl:.5f}  acc={rate:.2%}  {'OK' if match else 'MISMATCH'}  {decoded[:80]!r}")

    print(f"mean top1={sum(top1s)/len(top1s):.3f}  kl={sum(kls)/len(kls):.5f}  "
          f"acc={sum(rates)/len(rates):.2%}  token match={sum(matches)}/{len(matches)}")

    # Latency: full MTP decode loop at game-agent seqlen ~23,480
    # Use a real image prefill, then pad KV to target seqlen with a repeated token sequence.
    RUNS = 100
    TARGET_SEQLEN = 23_480
    rec0 = records[0]
    base = rec0["input_ids"].unsqueeze(0).to(DEVICE)
    # Tiling the record wholesale also tiles its image placeholders, so the mask in
    # _prefill asks for N copies of the frame while pixel_values still holds one.
    # A 158-token caption record hid this; a real game turn carries 880 image
    # tokens and it fails outright.  Keep the record once -- one frame, correctly
    # placed -- and pad with a token that owns no vision embedding.
    # Skip added tokens as well as vision ones.  A forced-action oracle ends its
    # record with <|action_start|>, and padding 21k copies of that makes the model
    # stop on the first step -- the probe then reports 1 step for 100 tokens and a
    # 0.08 ms/step that is pure nonsense.  Base-vocab tokens are inert filler.
    filler_id = next(int(t) for t in base[0].tolist()[::-1]
                     if t < 248044 and t not in (IMAGE_TOKEN_ID, VISION_START_ID,
                                                 VISION_END_ID))
    n_pad   = max(TARGET_SEQLEN - base.shape[1], 0)
    pad_ids = torch.cat([base, torch.full((1, n_pad), filler_id,
                                          dtype=base.dtype, device=DEVICE)], dim=1)
    ex.reset(); req = Req()
    logits0, init_draft0 = ex.prefill(
        req, pad_ids,
        pixel_values=(rec0["pixel_values"].to(DEVICE, dtype=DTYPE)
                      if "pixel_values" in rec0 else None),
        grid_thw=(rec0["image_grid_thw"].to(DEVICE)
                  if "image_grid_thw" in rec0 else None))
    tok_id  = _gumbel_argmax(logits0[0, -1].float()).view(1, 1)
    warm_gen, _, _ = ex.run(req, tok_id, init_draft0, max_new_tokens=10)   # warmup
    # after run(), ex.draft_id holds the valid next draft; continue from last generated token
    warm_tok_id = torch.tensor([[warm_gen[-1]]], dtype=torch.long, device=DEVICE)
    warm_draft  = ex.draft_id.clone()
    torch.cuda.synchronize()
    t_start = torch.cuda.Event(enable_timing=True)
    t_end   = torch.cuda.Event(enable_timing=True)
    t_start.record()
    timed_gen, _, drafted = ex.run(req, warm_tok_id, warm_draft, max_new_tokens=RUNS)
    t_end.record()
    torch.cuda.synchronize()
    total_ms  = t_start.elapsed_time(t_end)
    # run() returns `drafted`, which is 3 per step, not the step count.  Quoting it as
    # steps is what put "0.88 tok/step" into circulation; the real figure is ~3x that.
    n_steps   = max(drafted // 3, 1)
    # run() stops at a stop token, so it does not always deliver max_new_tokens.  The
    # padded context is degenerate -- a filler token repeated ~21k times -- and some
    # checkpoints stop almost immediately on it.  Dividing by RUNS regardless is what
    # printed "50.00 tok/step" off a 2-step run.  Divide by what was generated.
    n_tokens  = len(timed_gen)
    ms_step   = total_ms / n_steps
    ms_token  = total_ms / max(n_tokens, 1)
    warn = "" if n_tokens >= RUNS else f"  [STOPPED EARLY — {n_tokens}/{RUNS}, ignore]"
    print(f"decode: {ms_step:.2f} ms/step  {ms_token:.2f} ms/tok  "
          f"{n_tokens/n_steps:.2f} tok/step  ({n_steps} steps, {n_tokens} tokens, "
          f"seqlen={pad_ids.shape[1]}){warn}")

_N_KEY_SLOTS = 6

def _parse_action(text: str):
    """Parse action string into (mouse_tuple, [slot_frozensets]) or None on failure."""
    try:
        inner = text.split("<|action_start|>")[1].split("<|action_end|>")[0]
    except IndexError:
        return None
    parts = inner.split("<|action_sep|>")
    if len(parts) < _N_KEY_SLOTS + 1:
        return None
    mouse_str = parts[0].strip().split()
    if len(mouse_str) != 3:
        return None
    try:
        mouse = (int(mouse_str[0]), int(mouse_str[1]), int(mouse_str[2]))
    except ValueError:
        return None
    slots = [frozenset(parts[k].split()) for k in range(1, _N_KEY_SLOTS + 1)]
    return mouse, slots


@torch.inference_mode()
def eval_genshin(data_dir: str, configs: list, max_traj: int | None = None):
    """
    Evaluate sliding-window KV eviction accuracy on the Genshin G.T. dataset.

    Scores two semantic fields per turn:
      mouse      — exact match on (dx, dy, wheel)
      key_slots  — per-slot set match across 6 time slots (out of 6 per turn)

    Args:
        data_dir:  path to the dataset directory containing train.jsonl and images/
        configs:   list of window sizes (int or math.inf for no eviction)
        max_traj:  cap number of trajectories evaluated (None = all)
    """
    import math, time

    jsonl_path = os.path.join(data_dir, "train.jsonl")
    with open(jsonl_path) as f:
        trajs = [json.loads(l) for l in f]
    if max_traj:
        trajs = trajs[:max_traj]

    proc = AutoProcessor.from_pretrained(MODEL_PATH)
    tok  = proc.tokenizer
    w    = load_weights(MODEL_PATH)
    ex   = GraphExecutor(w)

    def _system_prefix_len(system_text):
        with_sys    = proc.apply_chat_template(
            [{"role": "system", "content": system_text}, {"role": "user", "content": "x"}],
            tokenize=False, add_generation_prompt=False,
        )
        without_sys = proc.apply_chat_template(
            [{"role": "user", "content": "x"}],
            tokenize=False, add_generation_prompt=False,
        )
        return (tok(with_sys,    return_tensors="pt").input_ids.shape[1]
              - tok(without_sys, return_tensors="pt").input_ids.shape[1])

    def _run_traj(traj, window):
        msgs   = traj["messages"]
        images = traj["images"]
        system = msgs[0]["content"]
        sys_prefix = _system_prefix_len(system)

        # collect (turn_imgs_paths, gt_action) pairs
        turns = []
        img_idx = 0
        i = 1
        while i < len(msgs) - 1:
            u, a = msgs[i], msgs[i + 1]
            if u["role"] == "user" and a["role"] == "assistant":
                n_imgs = u["content"].count("<image>") if isinstance(u["content"], str) else 0
                turn_imgs = [os.path.join(data_dir, images[img_idx + k]) for k in range(n_imgs)]
                img_idx += n_imgs
                turns.append((turn_imgs, a["content"]))
            i += 2

        ex.reset()
        req = Req()
        turn_tok_counts  = []
        turn_rope_counts = []   # same turns in M-RoPE positions; see evict_oldest_turn
        n_cached = 0
        mouse_match = slot_matches = parse_fails = 0

        for turn_imgs, gt_action in turns:
            if not math.isinf(window) and n_cached >= window:
                evict_count = turn_tok_counts.pop(0)
                ex.evict_oldest_turn(req, evict_count, sys_prefix,
                                     rope_count=turn_rope_counts.pop(0))
                n_cached -= 1

            pil = Image.open(turn_imgs[0]).convert("RGB") if turn_imgs else None
            content = [{"type": "image", "image": pil}, {"type": "text", "text": ""}] if pil else ""
            delta_text = (
                proc.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False, add_generation_prompt=False,
                ) + "<|im_start|>assistant\n"
            )
            if pil:
                inp  = proc(text=delta_text, images=[pil], return_tensors="pt", padding=True)
                pv   = inp.pixel_values.to(DEVICE, dtype=DTYPE)
                thw  = inp.image_grid_thw.to(DEVICE)
                ids  = inp.input_ids.to(DEVICE)
            else:
                inp  = proc(text=delta_text, return_tensors="pt", padding=True)
                pv   = thw = None
                ids  = inp.input_ids.to(DEVICE)
            n_user = ids.shape[1]

            rope_before   = req.rope_pos
            logits, draft = ex.prefill(req, ids, pixel_values=pv, grid_thw=thw)
            rope_user     = req.rope_pos - rope_before   # compressed: image != token count
            first_tok = torch.tensor([[248077]], dtype=torch.long, device=DEVICE)  # <|action_start|>
            gen, _, _  = ex.run(req, first_tok, draft, max_new_tokens=40)

            # prefill GT to keep KV in sync
            close_ids = tok(gt_action + "<|im_end|>\n", return_tensors="pt",
                            add_special_tokens=False).input_ids.to(DEVICE)
            ex.prefill(req, close_ids)
            turn_tok_counts.append(n_user + close_ids.shape[1])
            turn_rope_counts.append(rope_user + close_ids.shape[1])
            n_cached += 1

            pred_text = tok.decode(gen, skip_special_tokens=False)
            # include the action_end delimiter so parse_action can find it
            if "<|action_end|>" not in pred_text:
                pred_text += "<|action_end|>"

            pred = _parse_action(pred_text)
            gt   = _parse_action(gt_action)
            if pred is None or gt is None:
                parse_fails += 1
                continue
            mouse_match  += int(pred[0] == gt[0])
            slot_matches += sum(p == g for p, g in zip(pred[1], gt[1]))

        n_turns = len(turns)
        return mouse_match, slot_matches, n_turns * _N_KEY_SLOTS, parse_fails, n_turns

    print(f"Loaded {len(trajs)} trajectories from {jsonl_path}\n")
    results = {}
    for window in configs:
        label = "inf" if math.isinf(window) else str(int(window))
        print(f"=== window={label} ===")
        agg_mouse = agg_slots = agg_slot_total = agg_fails = agg_turns = 0
        t0 = time.perf_counter()
        for i, traj in enumerate(trajs):
            mm, sm, st, pf, nt = _run_traj(traj, window)
            agg_mouse += mm; agg_slots += sm; agg_slot_total += st
            agg_fails += pf; agg_turns += nt
            if (i + 1) % 5 == 0 or (i + 1) == len(trajs):
                mouse = agg_mouse / max(agg_turns, 1) * 100
                keys  = agg_slots / max(agg_slot_total, 1) * 100
                print(f"  [{i+1}/{len(trajs)}]  mouse={mouse:.1f}%  key_slots={keys:.1f}%  parse_fails={agg_fails}")
        elapsed = time.perf_counter() - t0
        mouse = agg_mouse / max(agg_turns, 1) * 100
        keys  = agg_slots / max(agg_slot_total, 1) * 100
        print(f"  FINAL  mouse={mouse:.1f}%  key_slots={keys:.1f}%  ({elapsed:.0f}s)\n")
        results[label] = (round(mouse, 2), round(keys, 2))

    print("=== Summary ===")
    print(f"{'window':>8}  {'mouse_acc':>10}  {'key_slot_acc':>13}")
    base = results.get("inf")
    for label, (mouse, keys) in results.items():
        dm = dk = ""
        if base and label != "inf":
            dm = f" ({mouse - base[0]:+.1f}%)"
            dk = f" ({keys  - base[1]:+.1f}%)"
        print(f"  {label:>6}  {mouse:>8.1f}%{dm:<10}  {keys:>11.1f}%{dk}")


def compare_vs_hf(data_dir: str, n_traj: int = 3, max_turns: int = 10):
    """
    Run our engine and HF side-by-side on n_traj Genshin trajectories (no eviction).
    Prints per-turn agreement and flags any disagreements.
    Both engines use greedy decoding and prefill the GT reply after each turn so
    KV state stays in sync with ground truth.
    """
    import gc
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

    jsonl_path = os.path.join(data_dir, "train.jsonl")
    with open(jsonl_path) as f:
        trajs = [json.loads(f.readline()) for _ in range(n_traj)]

    proc = AutoProcessor.from_pretrained(MODEL_PATH)
    tok  = proc.tokenizer

    def _build_delta(msgs_so_far, pil):
        content   = [{"type": "image", "image": pil}, {"type": "text", "text": ""}]
        delta_text = (
            proc.apply_chat_template([{"role": "user", "content": content}],
                                     tokenize=False, add_generation_prompt=False)
            + "<|im_start|>assistant\n"
        )
        inp = proc(text=delta_text, images=[pil], return_tensors="pt", padding=True)
        return inp

    # ── HF pass ──────────────────────────────────────────────────────────────
    print("Loading HF model…")
    hf = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_PATH, torch_dtype=DTYPE, device_map=DEVICE).eval()

    hf_preds = []
    for traj in trajs:
        msgs   = traj["messages"]
        images = traj["images"]
        system = msgs[0]["content"]
        history  = [{"role": "system", "content": system}]
        all_pils = []   # one PIL per image token in history
        preds    = []
        img_idx  = 0
        turn_n   = 0
        i = 1
        while i < len(msgs) - 1 and turn_n < max_turns:
            u, a = msgs[i], msgs[i + 1]
            if u["role"] != "user":
                i += 1; continue
            pil = Image.open(os.path.join(data_dir, images[img_idx])).convert("RGB")
            img_idx += 1
            all_pils.append(pil)
            history.append({"role": "user",
                             "content": [{"type": "image", "image": pil},
                                         {"type": "text", "text": ""}]})
            full_text = proc.apply_chat_template(history, tokenize=False,
                                                 add_generation_prompt=False) + "<|im_start|>assistant\n"
            full_inp  = proc(text=full_text, images=list(all_pils),
                             return_tensors="pt", padding=True).to(DEVICE)
            full_inp["pixel_values"] = full_inp["pixel_values"].to(DTYPE)
            with torch.inference_mode():
                out = hf.generate(**full_inp, max_new_tokens=40, do_sample=False,
                                  pad_token_id=tok.eos_token_id)
            pred = tok.decode(out[0, full_inp.input_ids.shape[1]:], skip_special_tokens=False)
            pred = pred.split("<|im_end|>")[0].rstrip()
            # strip thinking block if present so comparison is on action only
            if "<|action_start|>" in pred:
                pred = pred[pred.index("<|action_start|>"):]
            preds.append((pred, a["content"]))
            history.append({"role": "assistant", "content": a["content"]})
            turn_n += 1
            i += 2
        hf_preds.append(preds)

    del hf; gc.collect(); torch.cuda.empty_cache()

    # ── our engine pass ───────────────────────────────────────────────────────
    print("Loading custom weights…")
    w  = load_weights(MODEL_PATH)
    ex = GraphExecutor(w)

    our_preds = []
    for traj in trajs:
        msgs   = traj["messages"]
        images = traj["images"]
        system = msgs[0]["content"]
        ex.reset(); req = Req()
        preds   = []
        img_idx = 0
        first   = True
        turn_n  = 0
        i = 1
        while i < len(msgs) - 1 and turn_n < max_turns:
            u, a = msgs[i], msgs[i + 1]
            if u["role"] != "user":
                i += 1; continue
            pil = Image.open(os.path.join(data_dir, images[img_idx])).convert("RGB")
            img_idx += 1

            if first:
                content   = [{"role": "system", "content": system},
                              {"role": "user",
                               "content": [{"type": "image", "image": pil},
                                           {"type": "text", "text": ""}]}]
                delta_text = (proc.apply_chat_template(content, tokenize=False,
                                                       add_generation_prompt=False)
                              + "<|im_start|>assistant\n")
                first = False
            else:
                content   = [{"role": "user",
                               "content": [{"type": "image", "image": pil},
                                           {"type": "text", "text": ""}]}]
                delta_text = (proc.apply_chat_template(content, tokenize=False,
                                                       add_generation_prompt=False)
                              + "<|im_start|>assistant\n")
            inp = proc(text=delta_text, images=[pil], return_tensors="pt", padding=True)
            ids = inp.input_ids.to(DEVICE)
            pv  = inp.pixel_values.to(DEVICE, dtype=DTYPE)
            thw = inp.image_grid_thw.to(DEVICE)

            logits, draft = ex.prefill(req, ids, pixel_values=pv, grid_thw=thw)
            first_tok = torch.tensor([[248077]], dtype=torch.long, device=DEVICE)
            gen, _, _  = ex.run(req, first_tok, draft, max_new_tokens=40)
            pred = tok.decode(gen, skip_special_tokens=False)
            if "<|action_end|>" in pred:
                pred = pred[:pred.index("<|action_end|>") + len("<|action_end|>")]

            close_ids = tok(a["content"] + "<|im_end|>\n", return_tensors="pt",
                            add_special_tokens=False).input_ids.to(DEVICE)
            ex.prefill(req, close_ids)

            preds.append((pred, a["content"]))
            turn_n += 1
            i += 2
        our_preds.append(preds)

    # ── compare ───────────────────────────────────────────────────────────────
    print()
    total_agree = total_our_gt = total_hf_gt = total = 0
    for t_idx, (hf_p, our_p) in enumerate(zip(hf_preds, our_preds)):
        agree = our_gt = hf_gt = 0
        for turn, ((our, gt), (hf, _)) in enumerate(zip(our_p, hf_p)):
            our_gt += int(our.strip() == gt.strip())
            hf_gt  += int(hf.strip()  == gt.strip())
            a       = our.strip() == hf.strip()
            agree  += int(a)
            if not a:
                print(f"  [traj {t_idx} turn {turn+1:02d}] DISAGREE")
                print(f"    ours: {our!r:.100}")
                print(f"    hf  : {hf!r:.100}")
        n = len(our_p)
        print(f"traj {t_idx}: ours_vs_gt={our_gt}/{n} ({our_gt/n:.0%})  "
              f"hf_vs_gt={hf_gt}/{n} ({hf_gt/n:.0%})  "
              f"agree={agree}/{n} ({agree/n:.0%})")
        total_agree += agree; total_our_gt += our_gt
        total_hf_gt += hf_gt; total += n

    print(f"\nTOTAL ({n_traj} traj, {total} turns): "
          f"ours_vs_gt={total_our_gt/total:.0%}  "
          f"hf_vs_gt={total_hf_gt/total:.0%}  "
          f"agree={total_agree/total:.0%}")


if __name__ == "__main__":
    if "--compare-hf" in sys.argv:
        data_dir  = sys.argv[sys.argv.index("--compare-hf") + 1]
        n         = int(sys.argv[sys.argv.index("--n-traj")    + 1]) if "--n-traj"    in sys.argv else 3
        max_turns = int(sys.argv[sys.argv.index("--max-turns") + 1]) if "--max-turns" in sys.argv else 10
        compare_vs_hf(data_dir, n, max_turns)
    elif "--eval" in sys.argv:
        import math as _math
        data_dir = sys.argv[sys.argv.index("--eval") + 1]
        cfgs_raw = sys.argv[sys.argv.index("--configs") + 1].split(",") if "--configs" in sys.argv else ["inf", "5"]
        cfgs     = [_math.inf if c.strip() == "inf" else int(c.strip()) for c in cfgs_raw]
        max_t    = int(sys.argv[sys.argv.index("--max-traj") + 1]) if "--max-traj" in sys.argv else None
        eval_genshin(data_dir, cfgs, max_t)
    else:
        verify()
