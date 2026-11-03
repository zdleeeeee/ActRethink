"""Portable defaults for the validated single-GPU sliding135 server."""
import os
from pathlib import Path

DEFAULTS = {
    "ATTENTION_BACKEND": "fa3", "VIT_CUDA_GRAPH": "1",
    "MAX_LEN": "131072", "TRAIN_LEN": "131072", "MAX_CONTEXT_IMAGES": "135",
    "FUSED_SLIDING": "2", "LLM_PREFILL_GRAPH": "1",
    "LLM_PREFILL_GRAPH_MAX_SHAPES": "4", "SPEC_SAMPLE_SPLIT": "1",
    "DECODE_HOST_BATCH": "1", "DECODE_GEMM_BK": "1", "GDN_NORM_T4": "1",
    "OMP_NUM_THREADS": "8",
}


def apply_defaults():
    for key, value in DEFAULTS.items():
        os.environ.setdefault(key, value)
    for key in ("DECODE_PREAMBLE_GRAPH", "SPEC_SAMPLE_EXACT_PARALLEL"):
        os.environ.setdefault(key, "1" if os.environ["SPEC_SAMPLE_SPLIT"] == "1" else "0")
    for key in ("DECODE_GEMM_TP4_BK256", "DECODE_GEMM_TP4_M1"):
        os.environ.setdefault(key, "1" if os.environ["DECODE_GEMM_BK"] == "1" else "0")
    os.environ.setdefault("DRAFT_VOCAB", str(Path(__file__).resolve().with_name("draft_vocab.json")))


def settings():
    keys = list(DEFAULTS) + ["DECODE_PREAMBLE_GRAPH", "SPEC_SAMPLE_EXACT_PARALLEL",
                            "DECODE_GEMM_TP4_BK256", "DECODE_GEMM_TP4_M1", "DRAFT_VOCAB"]
    return {key: os.environ.get(key) for key in keys}
