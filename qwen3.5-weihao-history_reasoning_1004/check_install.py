"""Dependency and Hopper smoke checks without loading model weights."""
import argparse
import importlib
import importlib.metadata
import json
import platform
import sys

from runtime_defaults import apply_defaults, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--imports-only', action='store_true', help='No CUDA device required; for image builds')
    parser.add_argument('--smoke', action='store_true', help='Execute BF16 attention and causal-conv on a Hopper GPU')
    args = parser.parse_args()
    if args.imports_only and args.smoke:
        parser.error('--imports-only and --smoke are mutually exclusive')
    apply_defaults()
    import torch
    from attention_backend import ATTENTION_BACKEND, flash_attn_func, flash_attn_with_kvcache
    for name in ('torchvision', 'transformers', 'fla', 'causal_conv1d', 'fastapi', 'uvicorn'):
        importlib.import_module(name)
    from transformers import AutoProcessor, AutoTokenizer
    from transformers.image_processing_utils_fast import SizeDict
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
    packages = ('torch', 'torchvision', 'triton', 'transformers', 'flash-linear-attention',
                'causal-conv1d', 'flash_attn_3')
    versions = {p: importlib.metadata.version(p) for p in packages if p != 'flash_attn_3' or ATTENTION_BACKEND == 'fa3'}
    result = dict(python=sys.version.split()[0], machine=platform.machine(), packages=versions,
                  attention_module=flash_attn_func.__module__, defaults=settings())
    if not args.imports_only:
        if not torch.cuda.is_available():
            raise RuntimeError('No CUDA GPU visible. Run on a GPU node; --imports-only is build-time validation only.')
        capability = torch.cuda.get_device_capability()
        if ATTENTION_BACKEND == 'fa3' and capability != (9, 0):
            raise RuntimeError(f'This FA3 build requires Hopper SM90; found {capability}. RTX 5090/SM120 needs a different backend/build; no silent fallback.')
        result.update(gpu=torch.cuda.get_device_name(), capability=capability)
        for name in ('decode_dequant', 'gdn_t4_candidate', 'decode_gemm_tp4', 'spec_sampler_exact_parallel'):
            importlib.import_module(name)
    if args.smoke:
        with torch.inference_mode():
            for dim in (72, 256):
                q, k, v = [torch.randn(1, 16, 4, dim, device='cuda', dtype=torch.bfloat16) for _ in range(3)]
                actual = flash_attn_func(q, k, v, causal=False)
                reference = torch.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float()).transpose(1, 2)
                torch.testing.assert_close(actual.float(), reference, atol=0.01, rtol=0.02)
            q, k, v = [torch.randn(1, 2, 2, 256, device='cuda', dtype=torch.bfloat16) for _ in range(3)]
            kc, vc = [torch.zeros(1, 64, 2, 256, device='cuda', dtype=torch.bfloat16) for _ in range(2)]
            length = torch.tensor([8], device='cuda', dtype=torch.int32)
            output = flash_attn_with_kvcache(q, kc, vc, k=k, v=v, cache_seqlens=length, causal=True)
            assert torch.isfinite(output).all()
            assert torch.equal(kc[:, 8:10], k) and torch.equal(vc[:, 8:10], v)
            x = torch.randn(1, 16, 8, device='cuda', dtype=torch.bfloat16)
            weight = torch.randn(16, 4, device='cuda', dtype=torch.bfloat16)
            assert torch.isfinite(causal_conv1d_fn(x, weight, activation='silu')).all()
            torch.cuda.synchronize()
        result['gpu_smoke'] = 'passed'
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
