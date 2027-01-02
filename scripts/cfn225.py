"""Six independent CFN layers with the local Gemma4Compare FFN budget."""
import math
from pathlib import Path
import sys
from time import monotonic
import mlx.core as mx
import numpy as np
import torch
from nanochat.cfn import switch, reference, _observed
from nanochat.cfn_exact import optimizer
from scripts.srn_r93_control import blocks, digest, shifted, schedule, telemetry

WIDTHS=(360,360,360,360,360,368)


def initial():
    rng=np.random.default_rng(107)
    def matrix(a,b):
        return mx.array(rng.normal(0,.02,(a,b)).astype("f"))
    p={"E":matrix(1024,96)}
    for i,f in enumerate(WIDTHS):
        s=str(i)
        d,v=(8,32) if i<5 else (16,40)
        for k in ("pre","post","before","after"):
            p[k+s]=mx.ones(96)
        p["src"+s]=matrix(96,4*d+v)
        p["read"+s]=matrix(v,96)
        p["gate_up"+s]=matrix(96,2*f)
        p["down"+s]=matrix(f,96)
    p["route"]=matrix(96,2)
    p["clock"]=mx.linspace(-4.,1.,16)
    return p


def norm(x):
    return x*mx.rsqrt(mx.mean(mx.square(x),-1,keepdims=True)+1e-6)


def field(z,clock,slow=False):
    d=clock.size
    q,k,dt,offset,v=mx.split(z,[d,2*d,3*d,4*d],-1)
    q,k=mx.softmax(q,-1),mx.sigmoid(k)
    theta=mx.cumsum(3.12*mx.sigmoid(dt+clock),1)
    phi=theta+math.pi*mx.tanh(offset)
    age=mx.arange(z.shape[1])[:,None]-mx.arange(z.shape[1])
    mask=(age>=0)&(age<(16 if d==8 else 64))
    if slow:
        delta=phi[:,:,None,:]-theta[:,None,:,:]
        w=(q[:,:,None,:]*k[:,None,:,:]*mx.cos(delta)).sum(-1)
    else:
        a=mx.concatenate([q*mx.cos(phi),q*mx.sin(phi)],-1)
        b=mx.concatenate([k*mx.cos(theta),k*mx.sin(theta)],-1)
        w=a@b.swapaxes(-1,-2)
    return mx.where(mask,w,0.)@v


def heads(p,x,slow=False):
    h=p["E"][x.T]*math.sqrt(96)
    for i in range(6):
        s=str(i)
        z=(norm(h)*p["pre"+s])@p["src"+s]
        a=field(z,p["clock"] if i==5 else mx.linspace(-4.,1.,8),slow)
        h=h+norm(a@p["read"+s])*p["post"+s]
        g,u=mx.split((norm(h)*p["before"+s])@p["gate_up"+s],2,-1)
        gelu=.5*g*(1+mx.tanh(math.sqrt(2/math.pi)*(g+.044715*g*g*g)))
        h=h+norm((gelu*u)@p["down"+s])*p["after"+s]
        if i==0:
            local=norm(h)
    f=norm(h)
    ab=.0001+.9998*mx.sigmoid(f@p["route"])
    return ab,30*mx.tanh((mx.stack([local,f],-2)@p["E"].T)/30)


def predict(p,x,slow=False):
    ab,z=heads(p,x,slow)
    prev=z[:,:-1]
    ll=mx.take_along_axis(prev,x[1:].T[...,None,None],-1)[...,0]-mx.logsumexp(prev,-1)
    packed=mx.concatenate([ab,mx.pad(ll,[(0,0),(0,1),(0,0)])],-1)
    r=(reference(packed) if slow else switch(packed)[0])[...,None]
    pr=mx.softmax(z,-1)
    return (1-r)*pr[:,:,0]+r*pr[:,:,1]


def loss(p,x,y):
    ab,z=heads(p,x)
    ll=_observed(z,y.T)[0]
    r=switch(mx.concatenate([ab,ll],-1))[0]
    return -mx.logaddexp(mx.log(1-r)+ll[...,0],mx.log(r)+ll[...,1]).mean()


def check(p):
    assert sum(a.size for a in p.values())==785104
    assert sum(a.size for k,a in p.items() if k.startswith(("gate_up","down")))==624384
    assert all(a.dtype==mx.float32 for a in p.values())
    x,_,y=shifted(torch.randint(1015,(2,64),generator=torch.Generator().manual_seed(107)))
    assert mx.all(x[0]==1015).item() and mx.array_equal(x[1:],y[:-1]).item()
    run=mx.compile(predict)
    pr=run(p,x)
    def close(a,b,atol=1e-5,rtol=1e-4):
        np.testing.assert_allclose(np.asarray(a),np.asarray(b),atol=atol,rtol=rtol)
    close(pr.sum(-1),mx.ones_like(pr[...,0]))
    close(pr,predict(p,x,True))
    for t in (1,15,16,17,37,61):
        alt=mx.concatenate([x[:t],(x[t:]+47)%1015])
        close(pr[:,:t],run(p,alt)[:,:t],1e-6,0)
    z=mx.ones((1,64,64))
    alt=mx.concatenate([z[:,:1]*2,z[:,1:]],1)
    a,b=[field(v,mx.linspace(-4.,1.,8)) for v in (z,alt)]
    close(a[:,16:],b[:,16:],2e-4)
    assert mx.abs(a[:,15]-b[:,15]).max().item()>1e-4
    def ref(w):
        return -mx.log(mx.take_along_axis(predict(w,x,True),y.T[...,None],-1)).mean()
    l,g=mx.value_and_grad(loss)(p,x,y)
    r,h=mx.value_and_grad(ref)(p)
    close(l,r)
    for k in p:
        close(g[k],h[k],3e-5,3e-3)
        assert 0<mx.abs(g[k]).max().item()<math.inf,k
    close(run(dict(p,E=mx.zeros_like(p["E"])),x),mx.full(pr.shape,1/1024))
    print("PASS 785104 FP32, 624384 FFN, 5x16 + 1x64, shifted CE, causal cuts, direct phase and filter gradients, zero E",flush=True)


def train(data,out,initial=initial,check=check,loss=loss):
    cache=data/"r93control/train.u16"
    assert digest(data/"r95full/bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    p=initial()
    check(p)
    update,_,_=optimizer(p)
    @mx.compile
    def step(w,m,v,x,y,lr,c1,c2):
        l,g=mx.value_and_grad(loss)(w,x,y)
        return l,*update(w,m,v,g,lr,c1,c2)
    out.mkdir()
    m=v=mx.zeros(785104)
    mx.eval(p,m,v)
    start=monotonic()
    for i,(x,_,y) in enumerate(blocks(cache,0,48000,torch.Generator().manual_seed(83)),1):
        l,p,m,v=step(p,m,v,x,y,mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i))
        mx.async_eval(l,p,m,v)
        if i==64 or i%1024==0 or i==48000:
            mx.eval(p,m,v)
            assert math.isfinite(l.item())
            elapsed=monotonic()-start
            print(i,"nll",l.item(),"seconds",elapsed,"tok/s",round(i*2048/elapsed),"MiB",telemetry(),flush=True)
    assert i==48000
    path=out/"exits.npz"
    mx.savez(str(path),**p)
    back=mx.load(str(path))
    assert p.keys()==back.keys() and all(mx.array_equal(a,back[k]).item() for k,a in p.items())
    print("48000 replay",digest(path),flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    train(*map(Path,sys.argv[1:]))
