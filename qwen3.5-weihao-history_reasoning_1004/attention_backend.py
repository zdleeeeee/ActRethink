"""Select the attention implementation explicitly; never silently fall back."""
import os

ATTENTION_BACKEND = os.environ.get("ATTENTION_BACKEND", "fa3").lower()

if ATTENTION_BACKEND == "fa3":
    import torch
    if torch.cuda.is_available() and torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError(
            "The default FA3 build targets Hopper SM90 (H20/H100/H200/GH200). "
            "RTX 5090/SM120 needs a different backend/build; no silent FA2 fallback."
        )
    try:
        from flash_attn_interface import flash_attn_func, flash_attn_with_kvcache
    except ImportError as exc:
        raise ImportError(
            "FA3 is the default. Run bash install_inference.sh and use the resulting "
            ".venv (see INSTALL.md). FA2 comparison requires an explicit "
            "ATTENTION_BACKEND=fa2 and a separately installed flash-attn package."
        ) from exc
elif ATTENTION_BACKEND == "fa2":
    from flash_attn import flash_attn_func, flash_attn_with_kvcache
else:
    raise ValueError(f"Unsupported ATTENTION_BACKEND={ATTENTION_BACKEND!r}; use fa2 or fa3")
