"""Target temperatures for speculative decoding; draft proposals stay at T=1.

State describes the prefix BEFORE the confirm token. Only verified input rows
are committed, so a rejected draft containing a delimiter cannot change state.
All operations are CUDA-graph compatible.
"""
import math
import os
import torch


def temperature_from_env(name):
    value = float(os.environ.get(name, '1.0'))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return value


def top_p_from_env(name):
    value = temperature_from_env(name)
    if value > 1:
        raise ValueError(f'{name} must be in (0, 1]')
    return value


def scale_target(logits, tokens, state, reasoning_temperature, action_temperature,
                 reasoning_top_p=1.0):
    phase = state.reshape(())
    phases = []
    for token in tokens.reshape(4).unbind():
        phase = (phase | (token == 248080)) & ~(
            (token == 248081) | (token == 248077) |
            (token == 248078) | (token == 248046))
        phases.append(phase)
    phases = torch.stack(phases)
    temperatures = torch.where(phases, reasoning_temperature, action_temperature)
    scaled = logits / temperatures[:, None]
    if reasoning_top_p < 1.0:
        # Retain the first token crossing p, with at least one token per row.
        # Filter AFTER temperature scaling. Action rows remain bit-for-bit intact.
        ordered, indices = scaled.sort(dim=-1, descending=True)
        probabilities = ordered.softmax(dim=-1)
        remove_sorted = (probabilities.cumsum(dim=-1) - probabilities) >= reasoning_top_p
        remove_sorted[:, 0] = False
        remove = torch.zeros_like(remove_sorted).scatter(1, indices, remove_sorted)
        # Finite sentinel avoids all--inf chunks in the exact sampler's prefix
        # logsumexp. Its float32 probability underflows to exactly zero.
        scaled = scaled.masked_fill(remove & phases[:, None], -1e30)
    return scaled, phases


def commit_verified_phase(state, phases, accepts):
    # Slot k follows confirm + k accepted drafts. The sampled correction/bonus
    # becomes next step's confirm and is processed exactly once on that step.
    count = accepts.to(torch.int64).cumprod(0).sum().reshape(1)
    state.copy_(phases.gather(0, count).reshape_as(state))
