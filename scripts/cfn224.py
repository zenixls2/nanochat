"""R216–224: reject any changed FP32 bit before held-out testing."""
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import mlx.core as mx
import torch
from nanochat import cfn_exact as ex,cfn_incremental as inc,cfn_lossless as old
from nanochat.cfn_wide import predict,read
from scripts import cfn212_full as full
from scripts.cfn107_audit import load,cfn,validation,restore
from scripts.cfn_quality import prompts
from scripts.srn_r93_control import blocks,digest,schedule


def diff(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype==mx.float32
    return (a.view(mx.uint32)!=b.view(mx.uint32)).sum().item()


def replay(p,x,width,short=True):
    state=()
    rows=[]
    for t in range(0,64,width):
        y,state=ex.tile(p,x,state,t,t+width,short)
        rows.append(y)
    return mx.concatenate(rows,1)


def training(cache):
    net=full.Free()
    f=net.unpack
    opt,flat,view=ex.optimizer(net.params)
    @mx.compile
    def reference(p,m,v,g,lr,c1,c2):
        return ex.adam_update(p,m,v,g,ex.rate(lr,True),c1,c2)
    @mx.compile
    def grads(p,x,y):
        return mx.value_and_grad(lambda w:ex.loss(f(w),x,y))(p)
    steps=[reference,opt]
    a=(net.params,net.m,net.v)
    states=[a,(net.params,flat(net.m),flat(net.v))]
    mx.eval(states)
    it=blocks(cache,0,192,torch.Generator().manual_seed(83))
    times=[]
    for j in range(24):
        pair=np.zeros(2)
        for i in range(8*j+1,8*j+9):
            x,_,y=next(it)
            l,g=grads(states[0][0],x,y)
            if i==2:
                _,other=grads(states[0][0],x,y)
                print("repeat gradient differences",{k:n for k in g if (n:=diff(g[k],other[k]))},flush=True)
            args=(g,mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i))
            mx.eval(args,l)
            assert np.isfinite(l.item())
            for k in (i%2,1-i%2):
                start=perf_counter()
                states[k]=steps[k](*states[k],*args)
                mx.eval(states[k])
                pair[k]+=(perf_counter()-start)/8
        for idx,(u,v) in enumerate(zip(*states)):
            merged=u
            if idx:
                v=view(v)
            assert merged.keys()==v.keys()
            for key in v:
                assert not diff(merged[key],v[key]),(j,key)
        if j>=4:
            times.append(pair)
    report("Adam only ms/step",times)
    print("PASS 192 shared-gradient steps, weights + both moments every 8 updates",flush=True)


def throughput(cache):
    nets=[full.Free(),ex.PackedAdam()]
    steps=[n.build(4) for n in nets]
    it=blocks(cache,0,36*16,torch.Generator().manual_seed(83))
    times=[]
    for j in range(36):
        args=[(*next(it),mx.array(schedule(i)),mx.array(1-.9**i),mx.array(1-.999**i))
              for i in range(16*j+1,16*j+17)]
        mx.eval(args)
        pair=[0.,0.]
        for k in (j%2,1-j%2):
            n=nets[k]
            start=perf_counter()
            for batch in args:
                value,n.params,n.m,n.v=steps[k](n.params,n.m,n.v,*batch)
                mx.async_eval(value,n.params,n.m,n.v)
            mx.eval(value,n.params,n.m,n.v)
            pair[k]=(perf_counter()-start)/16
            assert np.isfinite(value.item())
        if j>=4:
            times.append(pair)
    report("end to end GPU ms/step",times)


def check_bias(cache,p):
    from nanochat.srn_mix_fast import _observed
    x,_,y=next(blocks(cache,0,1,torch.Generator().manual_seed(83)))
    _,z,bias=ex.heads(p,x,split_bias=True)
    a,b=_observed(z+bias[...,None,:],y.T)
    c,d=ex.biased(z,bias,y.T)
    assert not diff(a,c) and not diff(b,d)
    def base(z,bias):
        return _observed(z+bias[...,None,:],y.T)[0].mean()
    def new(z,bias):
        return ex.biased(z,bias,y.T)[0].mean()
    u,v=[mx.grad(fn,argnums=(0,1))(z,bias) for fn in (base,new)]
    assert all(not diff(i,j) for i,j in zip(u,v))
    l,g=mx.compile(mx.value_and_grad(ex.loss))(p,x,y)
    r,h=mx.compile(mx.value_and_grad(ex.objective))(p,x,y)
    assert not diff(l,r)
    for k in g:
        if k in ("gate","E"):
            cfn.compare(g[k],h[k],1e-6,1e-4)
        else:
            assert not diff(g[k],h[k]),k
    print("PASS Metal bias: ll, delta, logits and bias VJP bits; loss and all non-scatter gradients",flush=True)


def decode_times(data,p,w,label="R215/R224"):
    bpe=data/"r95full/bpe.json"
    assert digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    tok=restore(bpe)
    prefixes=[[1015]+tok.encode(q) for q in prompts]
    methods=[lambda a:old.greedy(p,a,24),lambda a:ex.greedy(w,a,24)]
    for a in prefixes:
        assert methods[0](a)==methods[1](a)
    times=[]
    for i in range(-4,60):
        pair=[0.,0.]
        for k in (i%2,1-i%2):
            start=perf_counter()
            seq=methods[k](prefixes[i%7])
            pair[k]=(perf_counter()-start)/24
            if k==i%2:
                first=seq
            else:
                assert first==seq
        if i>=0:
            times.append(pair)
    report(label+" ms/token",times)
    print("tok/s",np.median(1/np.array(times),0),flush=True)


def report(tag,times):
    a,b=np.array(times).T
    ratio=a/b
    ci=np.median(np.random.default_rng(224).choice(ratio,(5000,len(a))),1)
    print(tag,1000*np.median(times,0),"speed ratio",np.median(ratio),
          "paired CI",np.quantile(ci,[.025,.975]),"wins",sum(a>b),"/",len(a),flush=True)


def setup(data):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    full.screen.check()
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    template,f=full.setup()
    raw=load(data,"r212full","ffbeb12adbcc19a6bac8695e19e5849bfe62f243c9bfa6bc911576211a4b6ea8",template)
    blob=ex.archive(raw)
    try:
        ex.unpack(blob[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError("corrupt archive accepted")
    back=ex.unpack(blob)
    assert raw.keys()==back.keys() and all(not diff(v,back[k]) for k,v in raw.items())
    print("R223 joint bytes",len(blob),"method",blob[41],"R222 GPU restore PASS",flush=True)
    p=f(raw)
    w=ex.prepare(f(back))
    mx.eval(w,p)
    return cache,p,w,blob


def screen(data):
    cache,p,w,blob=setup(data)
    x=next(blocks(cache,0,1,torch.Generator().manual_seed(83)))[0][:,:2]
    h=p["E"][x.T]
    n=ex.norm(h)
    print("R217 table mismatches",diff(n@p["lag0"],w["lookup"][x.T]))
    for s in "0123":
        y=ex.ffn(p,h,s)
        z=ex.fused(p,h,s)
        err=mx.abs(y-z).max().item()
        print("R221 max abs, scale",err,mx.abs(y).max().item(),flush=True)
        if err>=1e-3:
            a,b=np.split(np.asarray(n).astype(float)@np.asarray(p["glu"+s]),2,-1)
            oracle=(a/(1+np.exp(-a))*b)@np.asarray(p["down"+s])
            print("REJECT R221 FP64 errors",*[np.abs(np.asarray(t)-oracle).max() for t in (y,z)],flush=True)
        g=ex.pack_gemv(p["glu"+s])
        v=ex.gemv(n[0,0],g)
        base=n[0,0]@p["glu"+s]
        assert mx.abs(v-base).max().item()<1e-3
        print(s,"R221 fused mismatches",diff(y,z),"R222 inline GEMV mismatches",diff(v,base),
              "packed bytes",sum(a.nbytes for a in g),flush=True)
    ref=mx.compile(predict)(p,x)
    z=n[:1]@p["src1"]
    y=read(z,p["clock1"],"phase")
    one=mx.concatenate([ex.field(z,p["clock1"],t,t+1) for t in range(64)],1)
    print("R219 single row vs full field diff",diff(y,one),flush=True)
    for batch in (1,2,32):
        ids=mx.broadcast_to(x[:,:1],(64,batch))
        inp=ex.local(w,ids)
        for size in (16,32):
            sub=inp[:,:size]
            pre=ex.norm(inp)
            z=pre@p["src1"]
            print("batch/tile",batch,size,"diff FFN, src, short, lag, decoder, prob",
                  diff(ex.ffn(p,inp,"0")[:,:size],ex.ffn(p,sub,"0")),
                  diff(z[:,:size],ex.norm(sub)@p["src1"]),
                  diff(read(z,p["clock1"],"phase")[:,:size],ex.field(z,p["clock1"],0,size)),
                  diff((inp@p["lag1"])[:,:size],sub@p["lag1"]),
                  diff((inp@p["decoder"].T)[:,:size],sub@p["decoder"].T),
                  diff(mx.compile(predict)(p,ids),mx.compile(lambda q,i:replay(q,i,size))(w,ids)),flush=True)
    for width in (64,32,16):
        for short in (False,True):
            f=mx.compile(lambda w,x:replay(w,x,width,short))
            a=f(w,x)
            print("R216/218/219",width,short,"diff",diff(a,ref),"max",mx.abs(a-ref).max().item(),flush=True)
            assert mx.abs(a-ref).max().item()<1e-4
    carry=inc.reset(2)
    rows=[]
    run=mx.compile(inc.step)
    for ids in x:
        pr,carry=run(p,ids,carry)
        rows.append(pr)
    a=mx.stack(rows,1)
    tv=.5*mx.abs(a-ref).sum(-1).max().item()
    assert tv<1e-4
    print("R220 recurrent diff",diff(a,ref),"TV",tv,flush=True)
    check_bias(cache,p)
    training(cache)
    throughput(cache)
    decode_times(data,p,w)


if __name__=="__main__":
    screen(Path(sys.argv[1]))
