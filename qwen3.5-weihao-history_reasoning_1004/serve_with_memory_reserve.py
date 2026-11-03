"""Start server.py after warming PyTorch's reusable CUDA memory cache."""
import argparse
import sys


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.90)
    args, server_args = parser.parse_known_args()
    if not 0 < args.gpu_memory_utilization < 1:
        parser.error('--gpu-memory-utilization must be between 0 and 1 (exclusive)')
    sys.argv = [sys.argv[0], *server_args]

    import server
    import torch

    reserve_memory(torch, args.gpu_memory_utilization)

    @server.app.middleware('http')
    async def replenish_memory(request, call_next):
        response = await call_next(request)
        reserve_memory(torch, args.gpu_memory_utilization)
        return response

    server.main()


def reserve_memory(torch, utilization):
    free, total = torch.cuda.mem_get_info()
    # Keep runtime headroom. Cached blocks remain available to model allocations;
    # this is a startup reservation, not a hard GPU exclusivity mechanism.
    headroom = max(2 * 1024**3, int(total * (1 - utilization)))
    if free <= headroom + 64 * 1024**2:
        return
    blocks = []
    try:
        while True:
            free, _ = torch.cuda.mem_get_info()
            available = free - headroom
            if available <= 64 * 1024**2:
                break
            size = min(256 * 1024**2, available - 2 * 1024**2)
            blocks.append(torch.empty(size, dtype=torch.uint8, device='cuda'))
    except torch.OutOfMemoryError:
        print('[memory reserve] Stopped early as available memory changed.', flush=True)
    finally:
        blocks.clear()
    free, total = torch.cuda.mem_get_info()
    print(f'[memory reserve] GPU used={(total-free)/1024**3:.2f} GiB, '
          f'free={free/1024**3:.2f} GiB, '
          f'PyTorch reserved={torch.cuda.memory_reserved()/1024**3:.2f} GiB', flush=True)


if __name__ == '__main__':
    main()
