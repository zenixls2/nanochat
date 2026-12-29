"""CFN frozen interventions and finite-precision replay; no fitting."""
import sys
from pathlib import Path
import numpy as np
import mlx.core as mx
import torch
from scripts.cfn_r103 import model,check,compare,shifted,predict
from scripts.srn_r102_audit import validation,report,graphs,restore,evaluate,digest
from nanochat.cfn_stream import stream
from nanochat.cfn import heads


def replay(p,x):
    baseline=predict(p,x)[0]
    for width in (1,13,16):
        carry=None
        rows=[]
        for t in range(0,len(x),width):
            mode="ngram" if t==0 else "field" if t==width else "auto"
            pr,carry=stream(p,x[t:t+width].T,carry,mode)
            mx.eval(pr,carry)
            rows.append(pr)
            assert sum(a.nbytes for a in carry)==519*4*x.shape[1]
            if mode!="auto":
                compare(pr,predict(p,x,mode)[0][:,t:t+width],8e-5,1e-3)
        compare(mx.concatenate(rows,1)[:,2*width:],baseline[:,2*width:],8e-5,1e-3)
    print("PASS streaming force, resume, carry bytes/sequence",519*4,flush=True)


def stress(p,val):
    ids=mx.array(val[:64].numpy().astype("i").reshape(1,-1))
    for width in (16,64):
        run=mx.compile(lambda x,s:stream(p,x,s))
        rows=[]
        a,s=stream(p,ids[:,:width])
        rows.append(np.asarray(a[:,-1]))
        for t in range(width,4096,width):
            a,s=run(ids[:,t:t+width],s)
            rows.append(np.asarray(a[:,-1]))
        assert np.isfinite(rows).all()
        if width==16:
            ref=np.concatenate(rows)[3::4]
        else:
            print("4096 boundary max TV (16 vs 64)",abs(ref-np.concatenate(rows)).sum(-1).max()/2)


def main(data,pin):
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    check()
    path=data/"r103full/exits.npz"
    assert digest(path)==pin
    p=mx.load(str(path))
    assert {k:v.shape for k,v in p.items()}=={k:v.shape for k,v in model().params.items()}
    val,lengths=validation(data)
    fixture=graphs(restore(data/"r95full/bpe.json"))
    x=shifted(val[:3])[0]
    replay(p,x)
    compare(predict(p,x)[0],predict(p,x,"dense")[0],1e-4,2e-3)
    def read(x,mode):
        if mode in ("memoryless","equal"):
            ab,z=heads(p,x)
            r=.5*(1+ab[...,:1]-ab[...,1:]) if mode=="memoryless" else .5
            pr=mx.softmax(z,-1)
            return (1-r)*pr[:,:,0]+r*pr[:,:,1]
        return predict(p,x,mode)[0]
    base=evaluate("CFN",lambda x:read(x,"phase"),val,fixture)
    for mode in ("ngram","field","static","memoryless","equal"):
        result=evaluate(mode,lambda x:read(x,mode),val,fixture)
        report(result-base,lengths)
    stress(p,val)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
