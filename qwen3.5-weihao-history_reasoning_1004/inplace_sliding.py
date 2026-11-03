"""Overlap-safe in-place KV shift + BF16 RoPE spin-back.

Each CTA exclusively owns one (K/V layer tensor, attention head, 64-column block).
For ROT_DIMS=64, both halves of every RoPE pair belong to column block zero.
There are no cross-CTA reads from columns written by another CTA. The CTA walks
rows forwards in tiles <= drop, so a tile never overwrites its own source. A
CTA barrier after each tile prevents faster warps from overwriting source rows
needed by slower warps in an earlier iteration.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _inplace_slide_kernel(P,C,S,n,offset,drop,WIDTH:tl.constexpr,HD:tl.constexpr,
                          RD:tl.constexpr,LAYERS:tl.constexpr,HEADS:tl.constexpr,
                          TILE_ROWS:tl.constexpr,COLS:tl.constexpr):
    group=tl.program_id(0)
    column_owner=tl.program_id(1)
    ptr=tl.load(P+group).to(tl.pointer_type(tl.bfloat16))
    head=column_owner//(HD//COLS)
    column_block=column_owner%(HD//COLS)
    d=column_block*COLS+tl.arange(0,COLS)
    local_rows=tl.arange(0,TILE_ROWS)
    # Runtime branch is uniform for every thread in this CTA.
    rotate=(group<LAYERS)&(column_block==0)
    paired=tl.where(d<RD//2,d+RD//2,d-RD//2)
    cos=tl.load(C+d,mask=d<RD,other=0.0).to(tl.float32)
    sin=tl.load(S+d,mask=d<RD,other=0.0).to(tl.float32)
    for start in range(0,n,TILE_ROWS):
        rows=start+local_rows
        src=(offset+drop+rows[:,None])*WIDTH+head*HD+d[None,:]
        valid=rows[:,None]<n
        value=tl.load(ptr+src,mask=valid,other=0.0)
        if rotate:
            other=tl.load(ptr+(offset+drop+rows[:,None])*WIDTH+head*HD+paired[None,:],
                          mask=valid&(d[None,:]<RD),other=0.0).to(tl.float32)
            # Triton unary minus uses 0-x; flip the sign bit to preserve -0 like torch.neg.
            sign_flipped=(other.to(tl.uint32,bitcast=True)^0x80000000).to(tl.float32,bitcast=True)
            other=tl.where(d[None,:]<RD//2,sign_flipped,other)
            left=(value.to(tl.float32)*cos[None,:]).to(tl.bfloat16).to(tl.float32)
            right=(other*sin[None,:]).to(tl.bfloat16).to(tl.float32)
            value=tl.where(d[None,:]<RD,left-right,value.to(tl.float32)).to(tl.bfloat16)
        tl.store(ptr+(offset+rows[:,None])*WIDTH+head*HD+d[None,:],value,mask=valid)
        tl.debug_barrier()


def inplace_slide(ex,offset,seq,drop,rope_count,tile_rows=128,num_warps=8):
    if drop<=0 or offset+drop>seq:
        return
    n=seq-drop-offset
    if n<=0:return
    layers=list(ex.kv.values())
    first=layers[0][0]
    capacity,heads,dim=first.shape[1:]
    assert first.dtype==torch.bfloat16 and first.shape[0]==1
    assert dim%64==0
    assert offset>=0 and seq<=capacity
    if not hasattr(ex,'_inplace_slide_ptrs'):
        tensors=[pair[0] for pair in layers]+[pair[1] for pair in layers]
        assert all(t.shape==first.shape and t.dtype==first.dtype and t.is_contiguous() for t in tensors)
        ex._inplace_slide_ptrs=torch.tensor([t.data_ptr() for t in tensors],device=first.device,dtype=torch.int64)
    cos,sin=ex._spinback_factors(rope_count)
    assert cos.numel()==64 and sin.numel()==64, 'All RoPE pairs must belong to one CTA'
    tile=min(tile_rows,2**(drop.bit_length()-1))
    assert tile>0 and tile&(tile-1)==0 and tile<=drop
    _inplace_slide_kernel[(len(layers)*2,heads*(dim//64))](ex._inplace_slide_ptrs,cos,sin,n,offset,drop,
        heads*dim,dim,64,len(layers),heads,tile,64,num_warps=num_warps,num_stages=1,enable_fp_fusion=False)
