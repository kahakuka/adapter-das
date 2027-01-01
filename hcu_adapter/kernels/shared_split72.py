"""Split the INT8 reduction into exact INT32 partials before applying scales once."""
from contextvars import ContextVar
import torch
import triton
import triton.language as tl

pending_gate = ContextVar("pending_gate", default=None)
pending_combine = ContextVar("pending_combine", default=None)

@triton.jit
def _split(A,W,P,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
           BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,S:tl.constexpr,
           Y=None,Pos=None,Addresses=None,EP:tl.constexpr=0,START:tl.constexpr=0,
           Mail=None,Packed=None,Scales=None,Index=None,Counters=None,Rank=0,R:tl.constexpr=8,SHIFT:tl.constexpr=0):
    r=tl.program_id(1)*BM+tl.arange(0,BM)
    pid=tl.program_id(0)
    if Mail is not None:
        tl.static_assert(N==4096 and BM==64 and M<=45)
        if (pid<SHIFT)|(pid>=SHIFT+256):
            task=tl.where(pid<SHIFT,pid,pid-256)
            src=task%R
            base=tl.cast(Mail,tl.pointer_type(tl.uint32))
            step=tl.load(base+R)
            got=tl.load(base+src,volatile=True)
            spins=0
            while got<step:
                spins+=1
                if spins==1000000000:
                    got=tl.inline_asm_elementwise("s_trap 2; v_mov_b32 $0, $1",constraints="=v,v",dtype=tl.uint32,is_pure=False,pack=1,args=[got])
                got=tl.load(base+src,volatile=True)
            rows=tl.load(base+R+1+src).to(tl.int32)
            if task<R:
                tl.store(Index+R*720+src,rows)
            # Mail uses 32-bit words, with Route aligned to 16 bytes after signals, step and active.
            start:tl.constexpr=2*R+4
            for row in tl.range(task//R,rows,45):
                idx=src*90+row
                route=tl.arange(0,8)
                expert=tl.load(base+start+idx*8+route).to(tl.int32)-Rank*(256//R)
                valid=(expert>=0)&(expert<256//R)
                scale=tl.load(base+start+R*720+idx).to(tl.float32,bitcast=True)
                ticket=tl.atomic_add(Counters+expert,1,mask=valid,sem="relaxed")
                slot=tl.where(valid,expert*(R*90)+ticket,-1)
                tl.store(Index+idx*8+route,slot)
                tl.store(Scales+slot,scale,mask=valid)
                last=tl.max(slot,0)
                while last>=0:
                    data=tl.cast(base+start+R*810,tl.pointer_type(tl.int8))
                    for j in tl.static_range(3):
                        h=j*2048+tl.arange(0,2048)
                        v=tl.load(tl.multiple_of(data,16)+idx*6144+h)
                        tl.store(Packed+last*6144+h,v)
                    last=tl.max(tl.where(slot<last,slot,-1),0)
            return
        pid-=SHIFT
    if EP:
        tl.static_assert(N==6144 and BN==64 and S==2 and BM==64 and M<=45)
        if (pid<START)|(pid>=START+192):
            # One send per expert choice. The 192 middle blocks run the projection.
            idx=tl.where(pid<START,pid,pid-192)
            src=idx%EP
            row=idx//(8*EP)
            route=idx//EP%8
            rows=tl.load(Pos+EP*720+src)
            for token in tl.range(row,rows,45):
                slot=tl.load(Pos+(src*90+token)*8+route)
                if slot>=0:
                    dst=tl.load(Addresses+src).to(tl.pointer_type(tl.bfloat16))
                    for k in tl.static_range(3):
                        col=k*2048+tl.arange(0,2048)
                        data=tl.load(Y+slot*6144+col)
                        tl.store(tl.multiple_of(dst,16)+(token*8+route)*6144+col,data)
            return
        pid=pid-START
    c=pid%(N//BN)*BN+tl.arange(0,BN)
    s=pid//(N//BN)
    i=s*(K//S)+tl.arange(0,BK)
    a=A+tl.where(r<M,r,0)[:,None]*K+i[None,:]
    w=W+s*(K//S)*N+c[:,None]*BK+tl.arange(0,BK)[None,:]
    acc=tl.full((BM,BN),0,tl.int32)
    for k in range(K//S//BK):
        acc=tl.dot(tl.load(a+k*BK),tl.trans(tl.load(w+k*BK*N)),acc,out_dtype=tl.int32)
    tl.store(P+(s*M+r[:,None])*N+c[None,:],acc,(r[:,None]<M)&(c[None,:]<N))

@triton.jit
def _reduce(P,U,T,Y,M:tl.constexpr,N:tl.constexpr,S:tl.constexpr,B:tl.constexpr):
    r=tl.program_id(1)
    c=tl.program_id(0)*B+tl.arange(0,B)
    i=r*N+c
    x=tl.load(P+i,c<N,0)
    for s in tl.static_range(1,S):
        x+=tl.load(P+i+s*M*N,c<N,0)
    t=tl.load(T+c,c<N,0.)
    tl.store(Y+i,(tl.load(U+r)*x.to(tl.float32))*t,c<N)

def run_packed(a,w,u,t,bm,bn,bk,warps,stages,instr,s):
    m,k=a.shape
    n=w.shape[1]
    assert n%bn==0 and w.shape==(k//bk,n,bk) and k%(bk*s)==0 and k<=8192 and a.dtype==w.dtype==torch.int8
    assert u.numel()==m and t.numel()==n and u.dtype==t.dtype==torch.float32
    assert a.is_cuda and all(x.is_contiguous() and x.device==a.device for x in [a,w,u,t])
    p=a.new_empty((s,m,n),dtype=torch.int32)
    y=a.new_empty((m,n),dtype=torch.bfloat16)
    blocks = n//bn*s
    pending = pending_combine.get() if n == 6144 else None
    args = ()
    if pending is not None:
        rows, ep, values, pos, addresses, notify = pending
        assert rows == m and (bm,bn,bk,s) == (64,64,128,2)
        # One pipeline stage leaves more room for concurrent peer sends.
        stages = 1
        blocks += ep*8*45
        args = (values,pos,addresses,ep,ep*192)
    gate = pending_gate.get() if n == 4096 else None
    extra = {}
    if gate is not None:
        rows, rank, ranks, mail, packed, scales, pos, counts, finished = gate
        assert rows == m and (bm,bn,bk,s)==(64,64,128,4) and ranks in (8,16)
        blocks += ranks*45
        extra = dict(Mail=mail,Packed=packed,Scales=scales,Index=pos,Counters=counts,Rank=rank,R=ranks,SHIFT=128)
    _split[(blocks,triton.cdiv(m,bm))](a,w,p,m,n,k,bm,bn,bk,s,*args,
            num_warps=warps,num_stages=stages,matrix_instr_nonkdim=instr,
            misched_regpressure=False,max_memory_cluster_dwords=32,
            schedule_hint="memory-bound-attention",**extra)
    if gate is not None:
        finished()
    if pending is not None:
        notify()
    block = 2048 if n == 6144 and s == 2 else 512
    _reduce[(triton.cdiv(n,block),m)](p,u,t,y,m,n,s,block,num_warps=block//256)
    return y
