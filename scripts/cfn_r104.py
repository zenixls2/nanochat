from pathlib import Path
import sys
import torch
import mlx.core as mx
from scripts.srn_r96 import shifted,compare,train
from nanochat.cfn_wide import Trainer,predict,loss,initial


def check():
    x,_,y=shifted(torch.randint(1015,(2,64),generator=torch.Generator().manual_seed(104)))
    p=initial()
    mx.random.seed(104)
    for k in ("out","other"):
        p[k]=.04*mx.random.normal((96,96))
    pr=predict(p,x)
    compare(pr.sum(-1),mx.ones_like(pr[...,0]),5e-6,0)
    compare(pr,predict(p,x,"scan"),5e-6,1e-4)
    compare(pr,mx.compile(lambda z:predict(p,z))(x),5e-6,1e-4)
    for cut in (1,7,29,51):
        change=mx.concatenate([x[:cut],(x[cut:]+47)%1015])
        compare(pr[:,:cut],predict(p,change)[:,:cut],4e-6,0)
    assert mx.max(mx.abs(pr-predict(p,x,"static"))).item()>1e-7
    def ref(w):
        return -mx.log(mx.take_along_axis(predict(w,x,"scan"),y.T[...,None],-1)).mean()
    a,g=mx.value_and_grad(loss)(p,x,y)
    b,h=mx.value_and_grad(ref)(p)
    compare(a,b,2e-5,0)
    for k in g:
        compare(g[k],h[k],8e-6,3e-3)
        assert mx.abs(g[k]).max().item()>0,k
    print("PASS CFN-wide causal, scan, phase, Metal gradients",flush=True)


def score(p,val,d,n):
    @mx.compile
    def bits(x,y):
        return -mx.log2(mx.take_along_axis(predict(p,x),y.T[...,None],-1)).sum()
    return sum(bits(x,y).item() for x,_,y in map(shifted,val.split(32)))/262007,None


if __name__=="__main__":
    data,out=map(Path,sys.argv[1:])
    train(data,out,Trainer,check,48000,score)
