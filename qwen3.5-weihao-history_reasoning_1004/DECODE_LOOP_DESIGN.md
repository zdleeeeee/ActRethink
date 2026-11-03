# Async Speculative Decode Loop — Design Doc

## Goal
Eliminate all CPU-GPU syncs during speculative decode. Single sync only after full generation ends (EOS or max_new_tokens).

## Root Cause of Current Syncs
`verify_val = self.verify_id.item()` — one sync per step (~0.5 ms each).
For 50 steps → ~25 ms wasted. Current gap: 8.80 ms/step vs 7.208 ms g1+g2 replay.

---

## Solution: CUDA WHILE Conditional Node (CUDA 12.4+)

The entire decode loop (g1 + accept/reject + g2 + EOS check) runs as a single
CUDA graph with a WHILE conditional node. GPU sets the loop-continue flag to 0
when EOS is detected or token budget exhausted. CPU syncs exactly once at end.

### Hardware / Software
- RTX 5090, CUDA 13.0, sm_120
- WHILE nodes: CUDA 12.4+  ✓
- IF/ELSE nodes: CUDA 12.8+ ✓
- `cudaStreamBeginCaptureToGraph`: CUDA 12.3+ ✓

---

## Graph Structure

```
Outer graph:
  [WHILE node, handle default=1]
    body graph:
      ─── Stage rope ──────────────────────────────────────
      torch.add(gpu_pos, [0,1], out=pos_idx_buf)           ← GPU pos → [pos, pos+1]
      rope_cos.index_select(0, pos_idx_buf, out=cos)
      rope_sin.index_select(0, pos_idx_buf, out=sin)
      rope_cos.index_select(0, pos_idx_buf, out=mtp_cos_cand)
      rope_sin.index_select(0, pos_idx_buf, out=mtp_sin_cand)

      ─── g1 forward (main model, T=2) ───────────────────
      F.embedding(tok, embed)
      28 × layer_decode(...)
      gemma_norm → fp8w_bf16a_gemm → argmax → verify_id, bonus_id

      ─── Accept/reject (GPU-only, no branch) ─────────────
      eq(verify_id, tok[:,1], out=accepted)
      accepted_f/i32/i64 casts
      foreach ops / lerp for rec_in: lerp(rec0, rec1, accepted_f, out=rec_in)
      where(accepted, conv, conv_mid, out=conv)         [24 DN layers each]
      where(accepted, hidden[:,1], hidden[:,0], out=mtp_hidden_in)
      where(accepted, bonus_id, verify_id, out=mtp_tok_in)
      where(accepted, mtp_cos_cand[1], mtp_cos_cand[0], out=mtp_cos)
      where(accepted, mtp_sin_cand[1], mtp_sin_cand[0], out=mtp_sin)
      where(accepted, bonus_id, verify_id, out=tok[:,0])
      kv_seq.add_(1); kv_seq.add_(accepted_i32)
      gpu_pos.add_(1); gpu_pos.add_(accepted_i64)

      ─── g2 forward (MTP, T=1) ───────────────────────────
      _mtp_fc + _mtp_body → mtp_logits → argmax → draft_id
      tok[:,1].copy_(draft_id)

      ─── Loop control kernel (custom CUDA) ───────────────
      loop_control_kernel<<<1,1>>>(while_handle, verify_id, bonus_id,
                                   accepted, token_buf, write_ptr,
                                   tokens_left, EOS_ID)
        → writes token(s) to token_buf[write_ptr]
        → decrements tokens_left
        → cudaGraphSetConditional(handle, 0) if EOS or tokens_left==0

run():
  setup initial tok, gpu_pos, write_ptr=0, tokens_left=max_new_tokens
  cudaGraphLaunch(exec, stream)
  torch.cuda.synchronize()              ← ONE sync
  tokens = token_buf[:write_ptr].tolist()
  req.pos = gpu_pos.item()
```

---

## Key Design Decisions

### Why WHILE node, not batched steps?
- Fixed batch (e.g. 15 steps) cannot guarantee N tokens (accept rate varies)
- WHILE node: loop terminates on GPU exactly at EOS/budget — no overshoot, no underrun

### Accept/reject: torch.where not torch.cond
- `torch.where` (elementwise select) achieves the same conditional state update
  inside the captured graph without needing an IF conditional node
- Simpler, less CUDA API surface required
- `torch.lerp(rec0, rec1, accepted_f, out=rec_in)` for rec_in (24 layers, 2 foreach kernels)
- Individual `torch.where` for conv (24 layers, small tensors, non-contiguous ok)

### GPU-side position tracking
- `self.gpu_pos [1, int64]` — updated inside graph: `gpu_pos += 1 + accepted_i64`
- Rope tables indexed via `index_select(0, pos_idx_buf)` — no CPU pos needed
- `req.pos = gpu_pos.item()` — one sync at end only

---

## Implementation: Mixed CUDA + PyTorch

### Part 1: Custom CUDA extension (`loop_graph.cu`)

**Kernels:**
```cuda
// Sets WHILE handle; writes token(s) to output buffer
__global__ void loop_control_kernel(
    cudaGraphConditionalHandle while_handle,
    const int64_t* verify_id,   // scalar
    const int64_t* bonus_id,    // scalar
    const bool*    accepted,    // scalar
    int64_t*       token_buf,   // [max_tokens]
    int32_t*       write_ptr,   // scalar counter (current position)
    int32_t*       tokens_left, // countdown
    int64_t        eos_id
) {
    bool acc  = *accepted;
    int  ptr  = *write_ptr;
    int  left = *tokens_left;

    token_buf[ptr++] = *verify_id;
    left--;
    bool eos = (*verify_id == eos_id);

    if (acc && left > 0 && !eos) {
        token_buf[ptr++] = *bonus_id;
        left--;
        eos = (*bonus_id == eos_id);
    }

    *write_ptr   = ptr;
    *tokens_left = left;
    cudaGraphSetConditional(while_handle, (left > 0 && !eos) ? 1u : 0u);
}
```

**Python-callable C++ functions (pybind11):**
```cpp
// Creates outer CUDA graph + WHILE conditional node
// Returns [outer_graph_ptr, body_graph_ptr, while_handle]
std::vector<int64_t> build_while_graph();

// Begin stream capture into an existing graph (the WHILE body)
// Must be called before PyTorch ops on capture_stream
void begin_capture_to_graph(int64_t stream_ptr, int64_t body_graph_ptr);

// End stream capture
void end_capture_to_graph(int64_t stream_ptr);

// Launch loop_control_kernel on stream during capture
void launch_loop_control(int64_t stream_ptr, int64_t handle,
    Tensor verify_id, Tensor bonus_id, Tensor accepted,
    Tensor token_buf, Tensor write_ptr, Tensor tokens_left, int64_t eos_id);

// Instantiate outer graph → returns exec handle
int64_t instantiate_graph(int64_t outer_graph_ptr);

// Launch exec graph on stream
void launch_graph(int64_t exec_ptr, int64_t stream_ptr);
```

### Part 2: Memory pool concern

The body graph is captured via `cudaStreamBeginCaptureToGraph`. PyTorch's caching
allocator normally uses a private pool during `torch.cuda.CUDAGraph` captures.
Without this, intermediate tensor allocations during capture may conflict.

**Solution**: Warm up ALL ops 3× first (as we already do). Then during capture, 
use `torch._C._cuda_setCheckpointPoolState` or capture with PyTorch's private pool:

```python
# Option A: use torch.cuda.graph() context as a shim for memory pool,
#   then inject our body_graph as the capture target via internal API.
#   Requires accessing torch.cuda.CUDAGraph._graph_ptr (C extension).

# Option B (simpler): Pre-allocate ALL intermediate tensors explicitly.
#   Run warmup once, record all tensor addresses, capture with no new allocs.
#   Feasible since the model runs with fixed-shape T=2 inputs.

# Option C: Use cudaStreamBeginCaptureToGraph with the pool from an existing
#   torch.cuda.CUDAGraph capture (share the pool via cudaGraphMemcpyNodeSetParams
#   or the CUDA 12.4 graph pool API).
```

**Recommended**: Option B for initial implementation. Pre-allocate:
- `self.lm_out = zeros(1, 2, VOCAB)` — output of fp8w_bf16a_gemm
- `self.mtp_logits = zeros(1, 1, VOCAB)` — output of MTP head
- `self.verify_id, self.bonus_id, self.draft_id` — already separate tensors
- All layer intermediates — large but doable for fixed T=2

### Part 3: New GraphExecutor buffers

```python
# In __init__, additional tensors:
self.gpu_pos      = zeros(1, int64)
self.pos_offsets  = tensor([0, 1], int64)
self.pos_idx_buf  = zeros(2, int64)
self.accepted     = zeros([], bool)
self.accepted_f   = zeros([], float32)
self.accepted_i32 = zeros([], int32)
self.accepted_i64 = zeros([], int64)
self.mtp_cos_cand = zeros(2, ROT_DIMS, DTYPE)
self.mtp_sin_cand = zeros(2, ROT_DIMS, DTYPE)

# Output buffers (sized for full generation)
MAX_GEN = 512
self.token_buf    = zeros(MAX_GEN, int64)
self.write_ptr    = zeros(1, int32)
self.tokens_left  = zeros(1, int32)
```

### Part 4: setup_decode_loop() — builds the WHILE graph

```python
def setup_decode_loop(self, eos_id):
    import loop_graph_ext  # compiled C extension
    
    outer_ptr, body_ptr, while_handle = loop_graph_ext.build_while_graph()
    
    cap_stream = torch.cuda.Stream()
    loop_graph_ext.begin_capture_to_graph(cap_stream.cuda_stream, body_ptr)
    
    with torch.cuda.stream(cap_stream):
        # (all ops on cap_stream → recorded into body graph)
        
        # Rope staging
        torch.add(self.gpu_pos, self.pos_offsets, out=self.pos_idx_buf)
        self.cos.copy_(self.rope_cos.index_select(0, self.pos_idx_buf))
        self.sin.copy_(self.rope_sin.index_select(0, self.pos_idx_buf))
        self.mtp_cos_cand.copy_(self.rope_cos.index_select(0, self.pos_idx_buf))
        self.mtp_sin_cand.copy_(self.rope_sin.index_select(0, self.pos_idx_buf))
        
        # g1 forward
        self.capturing = True
        x = F.embedding(self.tok, self.w.embed)
        down = None
        for i, lw in enumerate(self.w.layers):
            x, down = layer_decode(x, down, lw, self, i, self.cos, self.sin)
        x.add_(down)
        hidden = gemma_norm(x, self.w.norm)
        out = fp8w_bf16a_gemm(hidden, self.w.lm_fp8, self.w.lm_s)
        torch.argmax(out[:, 0:1, :], dim=-1, out=self.verify_id)
        torch.argmax(out[:, 1:2, :], dim=-1, out=self.bonus_id)
        self.capturing = False
        
        # Accept/reject state updates (all GPU-side)
        torch.eq(self.verify_id.view([]), self.tok[0, 1], out=self.accepted)
        self.accepted_f.copy_(self.accepted.to(torch.float32))
        self.accepted_i32.copy_(self.accepted.to(torch.int32))
        self.accepted_i64.copy_(self.accepted.to(torch.int64))
        for rec_in, rec0, rec1 in zip(self._rec_in_list, self._rec0_list, self._rec1_list):
            torch.lerp(rec0, rec1, self.accepted_f, out=rec_in)
        for d in self.dn.values():
            torch.where(self.accepted.view(1,1,1), d[0], d[4], out=d[0])
        torch.where(self.accepted.view(1,1,1),
                    hidden[:,1:2,:], hidden[:,0:1,:], out=self.mtp_hidden_in)
        torch.where(self.accepted.view(1,1), self.bonus_id, self.verify_id,
                    out=self.mtp_tok_in)
        torch.where(self.accepted.view(1,1),
                    self.mtp_cos_cand[1:2], self.mtp_cos_cand[0:1], out=self.mtp_cos)
        torch.where(self.accepted.view(1,1),
                    self.mtp_sin_cand[1:2], self.mtp_sin_cand[0:1], out=self.mtp_sin)
        torch.where(self.accepted.view(1,1), self.bonus_id, self.verify_id,
                    out=self.tok[:,0:1])
        self.kv_seq.add_(1); self.kv_seq.add_(self.accepted_i32)
        self.gpu_pos.add_(1); self.gpu_pos.add_(self.accepted_i64)
        
        # g2 MTP forward
        _, mtp_logits = _mtp_body(
            _mtp_fc(self.mtp_hidden_in, self.mtp_tok_in, self),
            self, self.mtp_cos, self.mtp_sin)
        torch.argmax(mtp_logits, dim=-1, out=self.draft_id)
        self.tok[:,1:2].copy_(self.draft_id)
        
        # Loop control kernel: writes tokens, sets WHILE handle
        loop_graph_ext.launch_loop_control(
            cap_stream.cuda_stream, while_handle,
            self.verify_id.view([]), self.bonus_id.view([]), self.accepted,
            self.token_buf, self.write_ptr, self.tokens_left, eos_id)
    
    loop_graph_ext.end_capture_to_graph(cap_stream.cuda_stream)
    
    self._while_exec = loop_graph_ext.instantiate_graph(outer_ptr)
    self._launch_stream = torch.cuda.default_stream().cuda_stream
```

### Part 5: run() — one sync

```python
def run(self, req, tok_id, init_draft, max_new_tokens=100):
    self.tok[:,0:1].copy_(tok_id)
    self.tok[:,1:2].copy_(init_draft)
    self.gpu_pos.fill_(req.pos)
    self.write_ptr.zero_()
    self.tokens_left.fill_(max_new_tokens)
    
    loop_graph_ext.launch_graph(self._while_exec, self._launch_stream)
    torch.cuda.synchronize()      # ← ONLY sync in entire generation
    
    n = self.write_ptr.item()
    tokens = self.token_buf[:n].tolist()
    req.pos = self.gpu_pos.item()
    return tokens[:max_new_tokens], ...
```

---

## Open Questions / Risks

1. **Memory pool during capture**: biggest risk. If intermediate tensors allocate 
   during `cudaStreamBeginCaptureToGraph` and conflict with live tensors, captures 
   will be corrupted. Mitigation: pre-allocate ALL intermediates (Option B above) 
   or use PyTorch internal pool API.

2. **`gdn_spec_fused` / `causal_conv1d_spec` allocations**: these Triton/CUDA 
   kernels likely allocate workspace internally. Need to verify they work with 
   `out=` parameter or pre-allocate workspace buffers.

3. **`self.capturing` flag**: during WHILE body capture, `dn_decode_spec` needs 
   `capturing=True` to store rec0/rec1 as named tensors (for later lerp). Must 
   set and clear correctly around the layer loop.

4. **`mtp_seq` increment inside g2**: `_mtp_attn` has `ex.mtp_seq += T` which 
   is an in-place add on a pre-allocated tensor. This should capture correctly 
   (each iteration increments mtp_seq by 1). ✓

5. **Triton kernel re-entry**: Triton kernels called inside the WHILE body are 
   captured as regular CUDA kernel launches. Re-entrant calls across iterations 
   should be fine (same kernel, same addresses, different values). ✓

6. **Init node for handle**: `cudaGraphCondAssignDefault` resets handle to 1 at 
   each outer graph launch — this means the WHILE loop starts fresh every call 
   to `run()`. ✓

---

## Files to Create/Modify

- `loop_graph.cu` — new C++/CUDA extension (build with torch.utils.cpp_extension)
- `infer.py` — add GPU buffers to `__init__`, add `setup_decode_loop()`, 
  replace `decode_step_spec` + `run()` with async versions
- `kernels.py` — no changes needed (existing Triton kernels captured as-is)

## Implementation Order

1. Write and compile `loop_graph.cu` (kernel + pybind11 bindings)
2. Verify `build_while_graph` + `begin/end_capture_to_graph` work standalone
3. Add GPU buffers to `__init__`
4. Implement `setup_decode_loop()` — debug memory pool issues first
5. Implement async `run()`
6. Benchmark vs current 8.80 ms/step baseline
