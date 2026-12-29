"""Frozen incremental equivalence, FP64 error and warm synchronous decode."""
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import mlx.core as mx
from mlx.utils import tree_flatten
from nanochat.cfn_incremental import reset,step
from scripts.cfn107_audit import cfn,load,validation,restore
from scripts.cfn_quality import prompts


def main(data):
    mx.set_cache_limit(48<<20)
    cfn.check(*cfn.config("r115"))
    p=load(data,"r115","a9d61e3e55c53bc4dcc1fc029829c27cfc49ae18948d73ae3bde1b230ec311dc",cfn.initial())
    w=cfn.expand(p,"walsh")
    mx.eval(w)
    run=mx.compile(step)
    dense=mx.compile(cfn.predict)
    def replay(x):
        state=reset(x.shape[1])
        rows=[]
        for ids in x:
            prob,state=run(w,ids,state)
            rows.append(prob)
        return mx.stack(rows,1)

    x=cfn.fixture()[0]
    a=replay(x)
    cfn.compare(a,dense(w,x),2e-5,2e-4)
    alt=mx.concatenate([x[:29],(x[29:]+83)%1015])
    cfn.compare(a[:,:29],replay(alt)[:,:29],1e-7,0)
    first=step(cfn.expand(cfn.initial(),"walsh"),x[0],reset(2))[0]
    assert mx.abs(a[:,0]-first).max().item()>1e-4
    print("PASS incremental prefix, shifted dense equivalence, weight intervention",flush=True)
    val,lengths=validation(data)
    x=cfn.shifted(val[:8])[0]
    ref=cfn.oracle(p,np.asarray(x.T),"walsh")
    for name,prob in (("dense",dense(w,x)),("cached",replay(x))):
        z=np.asarray(prob)
        tv=.5*np.abs(z-ref).sum(-1)
        assert tv.max()<1e-4
        print(name,"FP64 mean/max TV",tv.mean(),tv.max(),"flips",(z.argmax(-1)!=ref.argmax(-1)).sum())
    bits=np.zeros(2)
    flips=0
    worst=0.
    for batch in val.split(32):
        x,_,y=cfn.shifted(batch)
        orig,cached=dense(w,x),replay(x)
        cfn.compare(cached.sum(-1),mx.ones_like(cached[...,0]),1e-5,0)
        tv=.5*mx.abs(orig-cached).sum(-1).max().item()
        assert tv<1e-4
        worst=max(worst,tv)
        flips+=(orig.argmax(-1)!=cached.argmax(-1)).sum().item()
        for i,prob in enumerate((orig,cached)):
            bits[i]+=np.asarray(-mx.log2(mx.take_along_axis(prob,y.T[...,None],-1))).sum(dtype=float)
    bpb=bits/lengths.sum()
    assert abs(bpb[0]-2.0957686724)<2e-6 and abs(bpb[1]-bpb[0])<2e-6
    print("dense/cached BPB",bpb,"delta",bpb[1]-bpb[0],"max TV",worst,"flips",flips,lengths.size,flush=True)
    print(mx.default_device(),"state bytes",sum(t.nbytes for _,t in tree_flatten(reset(1))))
    tok=restore(data/"r95full/bpe.json")
    @mx.compile
    def greedy(w,ids,state):
        pr,state=step(w,ids,state)
        return pr.argmax(-1).astype(mx.int32),state
    @mx.compile
    def full(w,x,t):
        return cfn.predict(w,x)[0,t].argmax()
    def generate(prefix,cache):
        seq=prefix.copy()
        assert len(seq)+24<=64
        if cache:
            state=reset(1)
            for i in prefix[:-1]:
                _,state=run(w,mx.array([i]),state)
            mx.eval(state)
        start=perf_counter()
        for j in range(24):
            if cache:
                token,state=greedy(w,mx.array([seq[-1]]),state)
            else:
                token=full(w,mx.array(seq+[0]*(64-len(seq)))[:,None],mx.array(len(seq)-1))
            seq.append(token.item())
            if j==0:
                start=perf_counter()
        return seq,23/(perf_counter()-start)
    for text in prompts:
        prefix=[1015]+tok.encode(text)
        assert generate(prefix,False)[0]==generate(prefix,True)[0]
    print("PASS greedy replay",len(prompts),"prompts x 24 tokens")
    prefix=[1015]+tok.encode(prompts[0])
    samples=[[],[]]
    for i in range(63):
        for j in (i%2,1-i%2):
            seq,tps=generate(prefix,j)
            if i>=3:
                samples[j].append(tps)
    print("dense/cached tok/s p10 p50 p90",np.percentile(samples,[10,50,90],axis=1).T)


if __name__=="__main__":
    main(Path(sys.argv[1]))
