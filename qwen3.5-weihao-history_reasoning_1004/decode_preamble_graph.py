"""Capture the CPU-independent speculative preamble without changing token policy."""
import os
import torch
from phase_temperature import scale_target, commit_verified_phase


def install(ex):
    # Startup only: capturing over an active session would discard recurrent state.
    assert ex.kv_seq.item() == 0 and not hasattr(ex, "spec_preamble_graph")
    assert os.environ.get("SPEC_SAMPLE_SPLIT") == "1", "Preamble requires split sampler"
    from infer import _draft_sample, _mtp_body, _mtp_fc, layer_decode, gemma_norm
    from infer import fp8w_bf16a_gemm
    import torch.nn.functional as F
    from spec_sampler_split import spec_sample_t4

    # Graph setup must not change the existing stale-primer state or the histories
    # saved by the benchmark. Preserve graph input/output tensors before warmup.
    saved = [(v, v.clone()) for v in vars(ex).values() if isinstance(v, torch.Tensor)]
    rng = torch.cuda.get_rng_state()
    k = ex.mtp_logits_out.shape[-1]
    ex.spec_q0 = torch.zeros((1, 1, k), dtype=ex.mtp_logits_out.dtype, device='cuda')
    ex.spec_d0 = torch.zeros((1, 1), dtype=torch.long, device='cuda')
    ex.spec_seed = torch.zeros((), dtype=torch.int64, device='cuda')

    def preamble():
        q0 = ex.spec_q0[0, 0].float()
        ex.mtp_hidden_in.copy_(ex.mtp_h_out_)
        ex.mtp_tok_in.copy_(ex.spec_d0)
        ex.mtp_cos.copy_(ex.cos[:1])
        ex.mtp_sin.copy_(ex.sin[:1])
        h1, logits1 = _mtp_body(_mtp_fc(ex.mtp_hidden_in, ex.mtp_tok_in, ex), ex, ex.mtp_cos, ex.mtp_sin)
        q1 = logits1[0, 0].float()
        d1 = _draft_sample(q1, ex.w)

        ex.mtp_hidden_in.copy_(h1)
        ex.mtp_tok_in.copy_(d1)
        ex.mtp_cos.copy_(ex.cos[1:2])
        ex.mtp_sin.copy_(ex.sin[1:2])
        h2, logits2 = _mtp_body(_mtp_fc(ex.mtp_hidden_in, ex.mtp_tok_in, ex), ex, ex.mtp_cos, ex.mtp_sin)
        ex.mtp_h_out_.copy_(h2)
        ex.mtp_logits_out.copy_(logits2)
        q2 = logits2[0, 0].float()
        d2 = _draft_sample(q2, ex.w)

        ex.tok[:, 1:2].copy_(ex.spec_d0)
        ex.tok[:, 2:3].copy_(d1)
        ex.tok[:, 3:4].copy_(d2)
        x = F.embedding(ex.tok, ex.w.embed)
        down = None
        for i, lw in enumerate(ex.w.layers):
            x, down = layer_decode(x, down, lw, ex, i, ex.cos, ex.sin)
        x.add_(down)
        hidden = gemma_norm(x, ex.w.norm)
        logits = fp8w_bf16a_gemm(hidden, ex.w.lm_fp8, ex.w.lm_s)
        ex.hidden.copy_(hidden)
        ex.out_logits.copy_(logits)
        ex.kv_seq += 4
        p, phases = scale_target(
            ex.out_logits[0, :4].float(), ex.tok, ex.temperature_phase,
            ex.reasoning_temperature, ex.action_temperature, ex.reasoning_top_p)
        if ex.w.draft_ids is not None:
            ex.q_dense[:, ex.w.draft_ids] = torch.stack([q0, q1, q2])
            q = ex.q_dense
        else:
            q = torch.stack([q0, q1, q2])
        drafts = torch.cat([ex.spec_d0, d1, d2]).view(3)
        acc_rand = torch.rand(3, device='cuda').log_()
        accepts, sampled = spec_sample_t4(p, q, drafts, acc_rand, seed=ex.spec_seed)
        commit_verified_phase(ex.temperature_phase, phases, accepts)
        return d1, d2, drafts, accepts, sampled

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            preamble()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    ex.capturing = True
    with torch.cuda.graph(graph):
        outputs = preamble()
    ex.capturing = False
    dn = list(ex.dn.values())
    ex._rec0_list = [d[2] for d in dn]
    ex._rec1_list = [d[3] for d in dn]
    ex._rec2_list = [d[4] for d in dn]
    ex._rec3_list = [d[5] for d in dn]
    ex._rec_srcs = [ex._rec0_list, ex._rec1_list, ex._rec2_list]
    ex.spec_preamble_graph = graph
    ex.spec_d1, ex.spec_d2, ex.spec_draft_ids, ex.spec_accepts, ex.spec_sampled = outputs
    ex.reset()
    for live, value in saved:
        live.copy_(value)
    torch.cuda.set_rng_state(rng)
    torch.cuda.synchronize()
    print('[Decode graph] captured MTP chain + main model + exact sampler', flush=True)
