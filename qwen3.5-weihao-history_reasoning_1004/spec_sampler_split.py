"""Preserve sequential LSE arithmetic, parallelize the vocabulary sampling pass."""
import torch
import triton
import triton.language as tl


@triton.jit
def _lse(P, Q, D, R, L, A, V: tl.constexpr, B: tl.constexpr):
    slot = tl.program_id(0)
    dk = tl.load(D + slot).to(tl.int32)
    pd = tl.load(P + slot * V + dk).to(tl.float32)
    qd = tl.load(Q + slot * V + dk).to(tl.float32)
    mp = tl.full([1], float('-inf'), tl.float32)
    mq = tl.full([1], float('-inf'), tl.float32)
    sp = tl.zeros([1], tl.float32)
    sq = tl.zeros([1], tl.float32)
    for start in range(0, V, B):
        ix = start + tl.arange(0, B)
        ok = ix < V
        p = tl.load(P + slot * V + ix, ok, other=float('-inf')).to(tl.float32)
        q = tl.load(Q + slot * V + ix, ok, other=float('-inf')).to(tl.float32)
        np = tl.maximum(mp, tl.max(tl.where(ok, p, float('-inf'))))
        nq = tl.maximum(mq, tl.max(tl.where(ok, q, float('-inf'))))
        sp = sp * tl.exp(mp - np) + tl.sum(tl.where(ok, tl.exp(p - np), 0.0))
        sq = sq * tl.exp(mq - nq) + tl.sum(tl.where(ok, tl.exp(q - nq), 0.0))
        mp, mq = np, nq
    lp = tl.sum(mp + tl.log(sp))
    lq = tl.sum(mq + tl.log(sq))
    tl.store(L + slot * 2, lp)
    tl.store(L + slot * 2 + 1, lq)
    tl.store(A + slot, (tl.load(R + slot) < (pd - lp) - (qd - lq)).to(tl.int32))


@triton.jit
def _candidates(P, Q, L, S, I, SEED, V: tl.constexpr, N: tl.constexpr, B: tl.constexpr, DYNAMIC_SEED: tl.constexpr):
    slot, block = tl.program_id(0), tl.program_id(1)
    ix = block * B + tl.arange(0, B)
    ok = ix < V
    p = tl.load(P + slot * V + ix, ok, other=float('-inf')).to(tl.float32)
    if slot < 3:
        q = tl.load(Q + slot * V + ix, ok, other=float('-inf')).to(tl.float32)
        lp = tl.load(L + slot * 2)
        lq = tl.load(L + slot * 2 + 1)
        diff = tl.maximum(0.0, tl.exp(p - lp) - tl.exp(q - lq))
        score_base = tl.where(diff > 1e-30, tl.log(diff), float('-inf'))
    else:
        score_base = p
    seed_value = tl.load(SEED) if DYNAMIC_SEED else SEED
    g = -tl.log(-tl.log(tl.rand((seed_value + slot).to(tl.uint32), ix.to(tl.uint32))))
    score = tl.where(ok, score_base + g, float('-inf'))
    best, at = tl.max(score, 0, return_indices=True)
    tl.store(S + slot * N + block, best)
    tl.store(I + slot * N + block, block * B + at)


@triton.jit
def _reduce(S, I, O, N: tl.constexpr, BN: tl.constexpr):
    slot = tl.program_id(0)
    ix = tl.arange(0, BN)
    s = tl.load(S + slot * N + ix, ix < N, other=float('-inf'))
    best, at = tl.max(s, 0, return_indices=True)
    token = tl.load(I + slot * N + at)
    # Original sequential reducer initializes best_score=-inf, best_v=0.
    token = tl.where(best == float('-inf'), 0, token)
    tl.store(O + slot, token)


def spec_sample_t4(p_f, q_f, draft_ids, log_rand_accept, seed):
    v, b = p_f.shape[1], 4096
    n = triton.cdiv(v, b)
    l = torch.empty((3, 2), dtype=torch.float32, device=p_f.device)
    a = torch.empty(3, dtype=torch.int32, device=p_f.device)
    o = torch.empty(4, dtype=torch.int32, device=p_f.device)
    scores = torch.empty((4, n), dtype=torch.float32, device=p_f.device)
    ids = torch.empty((4, n), dtype=torch.int32, device=p_f.device)
    _lse[(3,)](p_f, q_f, draft_ids, log_rand_accept, l, a, V=v, B=b, num_warps=4)
    _candidates[(4, n)](p_f, q_f, l, scores, ids, seed, V=v, N=n, B=b, DYNAMIC_SEED=isinstance(seed, torch.Tensor), num_warps=4)
    _reduce[(4,)](scores, ids, o, N=n, BN=triton.next_power_of_2(n), num_warps=4)
    return a, o
