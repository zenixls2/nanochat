"""Reallocate 18432 FFN coefficients to phase projections; fixed ClimbMix budget."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
from nanochat.cfn_exact import objective
from nanochat.cfn_wide import predict, read


def setup(name,base=None):
    if base is None:
        from scripts.cfn212_full import setup as base
    heads={"r226":1,"r227":4,"r228":4}[name]
    p,decode=base()
    rng=np.random.default_rng(226)
    for s in "0123":
        a,b=mx.split(p["glu"+s],2,-1)
        p["glu"+s]=mx.concatenate([a[:,:368],b[:,:368]],1)
        p["down"+s]=p["down"+s][:368]
        if s!="0":
            src=p["src"+s]
            assert src.shape==(96,160)
            parts=[]
            for w in mx.split(src[:,:64],4,1):
                parts.extend([w,mx.array(rng.normal(0,float(np.asarray(w).std()),(96,16)).astype("f"))])
            p["src"+s]=mx.concatenate(parts+[src[:,64:]],1)
    def unpack(w):
        z=decode(w)
        if name=="r228":
            z["selective"]=mx.array(1.)
        for s in "123":
            clock=mx.tile(w["clock"+s].reshape(-1),2)
            z["clock"+s]=clock if heads==1 else clock.reshape(heads,-1)
        return z
    return p,unpack


def check(p,unpack):
    assert sum(a.size for a in p.values())==785104 and all(a.dtype==mx.float32 for a in p.values())
    width=p["down0"].shape[0]
    deep="src4" in p
    ffn_count=sum(a.size for k,a in p.items() if k.startswith(("glu","down")))
    assert ffn_count==(359424 if deep else 1152*width)
    if deep:
        assert p["clocks"].shape==(4,12)
        for s in "1234":
            assert p["down"+s].shape==(256,96)
            assert p["src"+s].shape==(96,288)
        for key in ("src","read","lag","glu","down"):
            assert not mx.array_equal(p[key+"3"],p[key+"4"]).item()
    rng=np.random.default_rng(2261)
    w=dict(p)
    for k in ("out","other","extra_out","extra_other"):
        w[k]=mx.array(rng.normal(0,.03,w[k].shape).astype("f"))
    y=mx.array(np.random.default_rng(107).integers(1015,size=(64,2),dtype=np.int32))
    x=mx.concatenate([mx.full((1,2),1015,mx.int32),y[:-1]])
    assert mx.all(x[0]==1015).item() and mx.array_equal(x[1:],y[:-1]).item()
    z=unpack(w)
    clock=z["clock1"].reshape(1,-1) if z["clock1"].ndim==1 else z["clock1"]
    d=clock.size
    variant=next((k for k in ("forget","times","unit","residual","orthogonal","centered","content","octaves") if k in z),None)
    assert (d,width)==((48,224 if deep else 352) if d==48 else (32,360 if variant=="forget" else 368))
    # Explicit per-head signed kernel independent of the packed phase implementation.
    t=mx.array(rng.normal(size=(2,64,p["src1"].shape[1])).astype("f"))
    parts=[mx.split(a,len(clock),-1) for a in mx.split(t,[d,2*d,3*d,4*d],-1)]
    truth=[]
    selective="selective" in z
    for j,(c,(q,k,d,o,v)) in enumerate(zip(clock,zip(*parts))):
        if variant=="times":
            c=c+j-2
        if variant=="unit":
            q=q/mx.sqrt((q*q).mean(-1,keepdims=True)+1e-5)
        if variant=="content":
            cq=q/mx.sqrt((q*q).mean(-1,keepdims=True)+1e-5)
            ck=k/mx.sqrt((k*k).mean(-1,keepdims=True)+1e-5)
        k=mx.sigmoid(k)
        f=k
        if variant=="forget":
            f=mx.sigmoid(v[...,24:])
            v=v[...,:24]
        speed=3.12/(2**j) if variant=="octaves" else 3.12
        angle=mx.cumsum(speed*mx.sigmoid(d+c),1)
        if selective:
            state=mx.zeros((2,len(c),2,v.shape[-1]))
            raw=state
            # Only past writes decay. The stabilizing 1 is added at read time.
            energy=mx.zeros((2,len(c)))
            rows=[]
            for i in range(64):
                r=mx.exp(-.5*f[:,i]**4)
                energy=energy*r*r+k[:,i]**2
                a=angle[:,i]
                basis=mx.stack([mx.cos(a),mx.sin(a)],-1)
                b=a+np.pi*mx.tanh(o[:,i])
                query=mx.softmax(q[:,i],-1)/mx.sqrt(1+energy)
                vec=query[...,None]*mx.stack([mx.cos(b),mx.sin(b)],-1)
                val=v[:,i]
                if variant=="centered" and i:
                    val=val-.5*v[:,:i].mean(1)
                if variant=="orthogonal" and i:
                    prev=v[:,i-1]
                    unit=prev/mx.sqrt(mx.maximum((prev**2).sum(-1,keepdims=True),1e-8))
                    val=val-unit*(unit*val).sum(-1,keepdims=True)
                    assert mx.abs((unit*val).sum(-1)).max().item()<3e-6
                write=(k[:,i,:,None]*basis)[...,None]
                if variant=="residual":
                    raw=r[...,None,None]*raw
                    val=val-.25*(vec[...,None]*raw).sum((1,2))
                    raw=raw+write*v[:,i,None,None,:]
                state=r[...,None,None]*state+write*val[:,None,None,:]
                rows.append((vec[...,None]*state).sum((1,2)))
                if variant=="content":
                    logits=(cq[:,i:i+1]*ck[:,:i+1]).sum(-1)
                    rows[-1]=rows[-1]+.5*(mx.softmax(logits,-1)[...,None]*v[:,:i+1]).sum(1)
            truth.append(mx.stack(rows,1))
            continue
        delta=(angle+np.pi*mx.tanh(o))[:,:,None,:]-angle[:,None,:,:]
        q=mx.softmax(q,-1)/mx.sqrt(1+mx.cumsum(k*k,1))
        truth.append(mx.tril((q[:,:,None,:]*k[:,None,:,:]*mx.cos(delta)).sum(-1))@v)
    def close(a,b,atol=1e-5,rtol=1e-4):
        np.testing.assert_allclose(np.asarray(a),np.asarray(b),atol=atol,rtol=rtol)
    actual=read(t,z["clock1"],"phase","selective" if selective else None,variant=variant)
    close(actual,mx.concatenate(truth,-1),3e-5)
    if clock.shape==(6,8):
        assert selective and variant is None and v.shape[-1]==16
        assert mx.abs(actual-read(t,clock.reshape(4,12),"phase","selective")).max().item()>.01
        trace=[]
        read(t,clock,"phase","selective",trace=trace)
        values=mx.stack(parts[-1],1).reshape(12,64,16)
        close(actual,(trace[0]@values).reshape(2,6,64,16).swapaxes(1,2).reshape(2,64,96),3e-5)
    if variant in ("orthogonal","residual","unit","centered","content","octaves"):
        assert mx.abs(actual-read(t,z["clock1"],"phase","selective")).max().item()>1e-4
        trace=[]
        read(t,z["clock1"],"phase","selective",variant=variant,trace=trace)
        values=mx.stack(parts[-1],1).reshape(8,64,24)
        close(actual,(trace[0]@values).reshape(2,4,64,24).swapaxes(1,2).reshape(2,64,96),3e-5)
    if selective:
        assert mx.abs(actual-read(t,z["clock1"],"phase",variant=variant)).max().item()>.01
        print("PASS selective recurrence, squared retention energy, intervention",flush=True)
    run=mx.compile(predict)
    pr=run(z,x)
    if deep:
        for key in ("read4","lag4","down4"):
            assert mx.abs(pr-run(dict(z,**{key:mx.zeros_like(z[key])}),x)).max().item()>1e-7
        print("PASS independent fourth Field read, lag and FFN interventions",flush=True)
    if "context_bias" in z:
        from nanochat.cfn_wide import heads
        from nanochat.cfn_exact import prepare,local,block_ffn,norm
        stem=local(prepare(z),x)
        a=norm(stem+block_ffn(z,stem,"0"))
        table=mx.array(rng.normal(0,.1,(16,1024)).astype("f"))
        probe=dict(z,gate=table)
        _,raw,bias=heads(probe,x,split_bias=True)
        close(bias,.25*(table[0]+a[...,:15]@table[1:]),3e-5)
        close(heads(probe,x)[1],raw+bias[...,None,:])
        assert mx.abs(run(probe,x)-run(dict(probe,gate=table*0),x)).max().item()>1e-6
        print("PASS local context bias, both branches and weight intervention",flush=True)
    for key in ("branch_norm","phase_norm","stem_gain","serial_lag"):
        if key in z:
            plain={k:v for k,v in z.items() if k!=key}
            assert mx.abs(pr-run(plain,x)).max().item()>1e-6
            print("PASS normalization intervention",key,flush=True)
    if "serial_lag" in z:
        removed=run(dict(z,lag3=mx.zeros_like(z["lag3"])),x)
        close(pr[:,0],removed[:,0],1e-6,0)
        assert mx.abs(pr[:,1:]-removed[:,1:]).max().item()>1e-6
    close(pr.sum(-1),mx.ones_like(pr[...,0]))
    close(pr,predict(z,x,"scan"))
    for cut in (1,7,16,33,63):
        alt=mx.concatenate([x[:cut],(x[cut:]+47)%1015])
        close(pr[:,:cut],run(z,alt)[:,:cut],1e-6,0)
    def slow(a):
        return -mx.log(mx.take_along_axis(predict(unpack(a),x,"scan"),y.T[...,None],-1)).mean()
    l,g=mx.value_and_grad(lambda a:objective(unpack(a),x,y))(w)
    r,h=mx.value_and_grad(slow)(w)
    close(l,r)
    if deep:
        assert mx.all(mx.abs(g["clocks"]).max(-1)>0).item()
    for k in w:
        close(g[k],h[k],3e-5,3e-3)
        assert 0<mx.abs(g[k]).max().item()<float("inf"),k
    assert mx.max(mx.abs(pr-run(dict(z,read1=mx.zeros_like(z["read1"])),x))).item()>1e-7
    print("PASS 785104 FP32 FFN",ffn_count,"M",clock.size,"V96 heads",len(clock),variant,"direct phase, scan, causal, shifted CE gradients and read intervention",flush=True)


if __name__=="__main__":
    import torch
    from scripts.cfn225 import train
    torch.set_num_threads(4)
    mx.set_cache_limit(48<<20)
    data,out=map(Path,sys.argv[1:])
    p,unpack=setup(out.name)
    train(data,out,lambda:p,lambda w:check(w,unpack),lambda w,x,y:objective(unpack(w),x,y))
