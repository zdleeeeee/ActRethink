"""Opt-in LLM prefill graph; dynamic GPU KV length, static input-shape buffers."""
import json
import os
import torch
from cpu_layout import insert_vision


def install(infer):
    if infer.ATTENTION_BACKEND != "fa3":
        raise ValueError("LLM_PREFILL_GRAPH requires ATTENTION_BACKEND=fa3")
    original = infer._prefill
    caches = {}
    limit = int(os.environ.get("LLM_PREFILL_GRAPH_MAX_SHAPES", "2"))
    splits = int(os.environ.get("LLM_PREFILL_GRAPH_SPLITS", "1"))
    pack = os.environ.get("LLM_PREFILL_GRAPH_PACK_GQA", "0") == "1"
    audit = os.environ.get("LLM_PREFILL_GRAPH_AUDIT", "0") == "1"

    def attn(h_fp8, sa, lw, ex, i, cos, sin):
        B, T, _ = h_fp8.shape
        qkv = infer.fp8_linear(h_fp8, sa, lw.qkv_fp8, lw.qkv_s)
        v = qkv[..., (infer.Q_HEADS * 2 + infer.KV_HEADS) * infer.HEAD_DIM:].view(B, T, infer.KV_HEADS, infer.HEAD_DIM)
        half = infer.ROT_DIMS // 2
        q, k, gate = infer.fused_qk_norm_rope_prefill(qkv, lw.qn, lw.kn, cos[:, :half], sin[:, :half],
            Q_HEADS=infer.Q_HEADS, KV_HEADS=infer.KV_HEADS, HEAD_DIM=infer.HEAD_DIM, ROT_HALF=half)
        kc, vc = ex.kv[i]
        out = infer.flash_attn_with_kvcache(q.view(B, T, infer.Q_HEADS, infer.HEAD_DIM), kc, vc,
            k=k.view(B, T, infer.KV_HEADS, infer.HEAD_DIM), v=v, cache_seqlens=ex.kv_seq,
            causal=True, num_splits=splits, pack_gqa=pack)
        out_fp8, sa2 = infer.fused_sigmoid_mul_fp8(out.reshape(B, T, -1), gate.view(B, T, -1))
        return infer.fp8_linear(out_fp8, sa2, lw.o_fp8, lw.o_s)

    def body(x, ex, cos, sin):
        for i, lw in enumerate(ex.w.layers):
            h_fp8, sa = infer.fused_rms_norm_fp8(x, lw.norm1)
            h = attn(h_fp8, sa, lw, ex, i, cos, sin) if i in infer.ATTN_LAYERS else infer.dn_prefill(h_fp8, sa, lw, ex, i)
            x = x + h
            h_fp8, sa = infer.fused_rms_norm_fp8(x, lw.norm2)
            gate, up = infer.fp8_linear(h_fp8, sa, lw.gateup_fp8, lw.gateup_s).chunk(2, dim=-1)
            act_fp8, sa2 = infer.fused_silu_mul_fp8(gate, up)
            x = x + infer.fp8_linear(act_fp8, sa2, lw.down_fp8, lw.down_s)
        hidden = infer.gemma_norm(x[:, -1:, :], ex.w.norm)
        return hidden, infer.fp8w_bf16a_gemm(hidden, ex.w.lm_fp8, ex.w.lm_s)

    @torch.inference_mode()
    def prefill(ids, ex, req, pixel_values=None, grid_thw=None):
        T = ids.shape[1]
        key = (id(ex), T, str(ids.device))
        if T > infer.PREFILL_CHUNK or (key not in caches and len(caches) >= limit):
            return original(ids, ex, req, pixel_values=pixel_values, grid_thw=grid_thw)
        x = torch.nn.functional.embedding(ids, ex.w.embed)
        if pixel_values is not None and ex.w.vit is not None:
            vis = infer.vit_forward(pixel_values, grid_thw, ex.w.vit)
            insert_vision(x, ids, vis, infer.IMAGE_TOKEN_ID)
            pos = infer.compute_prefill_position_ids(ids, grid_thw, req.rope_pos)
            cos, sin = infer.build_rope_mrope(pos)
            next_rope = pos._next_rope
        else:
            cos, sin = infer.build_rope(T, offset=req.rope_pos)
            next_rope = req.rope_pos + T
        if key not in caches:
            # Capture changes GDN recurrent/conv states: preserve and restore both.
            live = [t for values in ex.dn.values() for t in values[:2]]
            saved = [t.clone() for t in live]
            def restore():
                torch._foreach_copy_(live, saved)
            stream = None
            try:
                sx, sc, ss = x.clone(), cos.clone(), sin.clone()
                # Compare against the unchanged dense-attention LLM prefill body.
                ref = x
                for i, lw in enumerate(ex.w.layers):
                    ref = infer.layer_prefill(ref, lw, ex, i, cos, sin, req.pos)
                rh = infer.gemma_norm(ref[:, -1:, :], ex.w.norm)
                rl = infer.fp8w_bf16a_gemm(rh, ex.w.lm_fp8, ex.w.lm_s)
                ref_live = [t.clone() for t in live]
                restore()
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        body(sx, ex, sc, ss)
                        restore()
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = body(sx, ex, sc, ss)
                torch.cuda.current_stream().wait_stream(stream)
                restore()
                graph.replay()
                torch.cuda.synchronize()
                p = rl.float().softmax(-1)
                kl = (p * (rl.float().log_softmax(-1) - output[1].float().log_softmax(-1))).sum().item()
                print("LLM_PREFILL_GRAPH_CAPTURE " + json.dumps(dict(T=T, kv=req.pos, splits=splits, pack_gqa=pack,
                      logits_max_abs=(rl.float()-output[1].float()).abs().max().item(), kl=kl,
                      top1_equal=bool(torch.equal(rl.argmax(-1), output[1].argmax(-1))),
                      hidden_max_abs=(rh.float()-output[0].float()).abs().max().item(),
                      state_max_abs=max((a.float()-b.float()).abs().max().item() for a,b in zip(live,ref_live)))), flush=True)
                assert kl < .005, ("Prefill graph KL too large", kl)
            finally:
                # Warmup can fail after queuing work on the side stream. Order
                # restoration after that work, including exception paths.
                if stream is not None:
                    torch.cuda.current_stream().wait_stream(stream)
                restore()
            caches[key] = graph, sx, sc, ss, output
        graph, sx, sc, ss, output = caches[key]
        sx.copy_(x); sc.copy_(cos); ss.copy_(sin)
        before = None
        try:
            if audit:
                live = [t for values in ex.dn.values() for t in values[:2]]
                before = [t.clone() for t in live]
                ref = x
                for i, lw in enumerate(ex.w.layers):
                    ref = infer.layer_prefill(ref, lw, ex, i, cos, sin, req.pos)
                ref_hidden = infer.gemma_norm(ref[:, -1:, :], ex.w.norm)
                ref_logits = infer.fp8w_bf16a_gemm(ref_hidden, ex.w.lm_fp8, ex.w.lm_s)
                expected = [t.clone() for t in live]
                expected_kv = [t[:, req.pos:req.pos+T].clone() for pair in ex.kv.values() for t in pair]
                torch._foreach_copy_(live, before)
            graph.replay()
            if audit:
                torch.cuda.synchronize()
                got_kv = [t[:, req.pos:req.pos+T] for pair in ex.kv.values() for t in pair]
                record = dict(T=T, kv=req.pos, rope=req.rope_pos,
                    logits_equal=torch.equal(ref_logits, output[1]), hidden_equal=torch.equal(ref_hidden, output[0]),
                    state_equal=all(torch.equal(a,b) for a,b in zip(live,expected)),
                    kv_equal=all(torch.equal(a,b) for a,b in zip(got_kv,expected_kv)))
                print("LLM_PREFILL_GRAPH_AUDIT " + json.dumps(record), flush=True)
                assert all(record[k] for k in ("logits_equal","hidden_equal","state_equal","kv_equal")), record
        except BaseException:
            # Audit executes an extra eager forward. If its check fails, keep
            # the live session at its original GDN state and retryable cursor.
            if audit and before is not None:
                torch._foreach_copy_(live, before)
                caches.pop(key, None)
            raise
        ex.kv_seq += T
        req.pos += T
        req.rope_pos = next_rope
        return output

    infer._prefill = prefill
    infer._llm_prefill_graph_caches = caches
