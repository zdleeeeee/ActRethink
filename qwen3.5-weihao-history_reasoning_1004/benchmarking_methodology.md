# GPU Kernel Benchmarking Methodology

Reference: "How we (try to) benchmark GPU kernels accurately", Menlo Research, April 2026.

## Rules

### 1. CUDA events, not perf_counter
`time.perf_counter()` measures CPU wall time. GPU kernels launch asynchronously, so CPU time includes Python dispatch overhead and does not reflect GPU execution time. Use `torch.cuda.Event.elapsed_time()` which records timestamps on the GPU stream.

### 2. Flush L2 cache between iterations
Repeated runs of the same kernel warm up the L2 cache, making later iterations faster than a cold production call. Flush by zeroing a buffer equal to the full L2 size before each timed iteration:

```python
l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
cache = torch.empty(l2_bytes, dtype=torch.uint8, device="cuda")
cache.zero_()  # inside timing loop
```

**This is the cause of >100% SOL readings.** Without the flush, the small input vector (e.g. 2 KB hidden state) stays cached across iterations, artificially inflating BW efficiency above the theoretical roofline.

### 3. Dummy matmul for short-lived kernels
For kernels faster than ~10 μs, the kernel can complete before the CPU has enqueued the CUDA end-event, producing near-zero measurements. Insert a dummy FP32 matmul after the kernel under test to keep the GPU busy while the CPU catches up:

```python
start.record()
fn()
dummy_a @ dummy_b   # untimed; keeps GPU busy so end-event lands correctly
end.record()
```

### 4. Warmup
First launches pay cuBLAS/cuBLASLt kernel-selection overhead. Discard `n_warmup` iterations before recording any events.

### 5. Report median, not mean
GPU clocks boost stochastically. The median is more robust to outliers from thermal throttling or clock transitions.

### 6. Clock speed
`ncu` by default locks clocks to base frequency; set `--clock-control none` to measure at boosted clocks matching real workload conditions. Discrepancies between `ncu` and Python timings on the same shape are often entirely explained by differing SM frequencies: `t1/t2 ≈ freq2/freq1`.

## Template

```python
def do_bench(fn, n_warmup=20, n_repeats=50):
    l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
    cache    = torch.empty(l2_bytes, dtype=torch.uint8, device="cuda")
    dummy_a  = torch.randn(512, 512, dtype=torch.float32, device="cuda")
    dummy_b  = torch.randn(512, 512, dtype=torch.float32, device="cuda")

    for _ in range(n_warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(n_repeats)]
    ends   = [torch.cuda.Event(enable_timing=True) for _ in range(n_repeats)]

    for start, end in zip(starts, ends):
        cache.zero_()
        start.record()
        fn()
        dummy_a @ dummy_b
        end.record()

    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) for s, e in zip(starts, ends))
```
