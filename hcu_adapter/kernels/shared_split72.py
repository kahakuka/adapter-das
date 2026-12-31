"""Split the INT8 reduction into exact INT32 partials before applying scales once."""
import torch
import triton
import triton.language as tl

@triton.jit
def _split(A,W,P,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,
           BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,S:tl.constexpr):
    r=tl.program_id(1)*BM+tl.arange(0,BM)
    pid=tl.program_id(0)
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
    _split[(n//bn*s,triton.cdiv(m,bm))](a,w,p,m,n,k,bm,bn,bk,s,
            num_warps=warps,num_stages=stages,matrix_instr_nonkdim=instr,
            misched_regpressure=False,max_memory_cluster_dwords=32,
            schedule_hint="memory-bound-attention")
    block = 2048 if n == 6144 and s == 2 else 512
    _reduce[(triton.cdiv(n,block),m)](p,u,t,y,m,n,s,block,num_warps=block//256)
    return y
