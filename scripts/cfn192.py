"""Cross-document FFN response and first-order NLL decrease. No updates."""
from scripts.cfn189 import suffix,load,cf,mx,np,torch,Path,sys,predict,operators
from nanochat.cfn_wide import loss


def measure(data,name,pin,rows):
    mode=cf.partition(data,"r161" if name=="r190" else name)
    cf.check(mode,True,False)
    p=load(data,name,pin,cf.initial(mode))
    z=cf.expand(p,mode)
    y=mx.array(rows.T)
    x=mx.concatenate([mx.full((1,64),1015),y[:-1]])
    xs=[]
    ref=cf.oracle(p,np.asarray(x.T),mode,inputs=xs)
    prob=predict(z,x)
    assert abs(ref-np.asarray(prob)).sum(-1).max()<2e-4
    zero=mx.zeros((4,64,64,96))
    val,r=mx.value_and_grad(lambda delta:64*loss(z,x,y,ffn_delta=delta))(zero)
    nll=-mx.log(mx.take_along_axis(prob,y.T[...,None],-1)).mean()
    cf.compare(val/64,nll,2e-5,0)
    rng=np.random.default_rng(192)
    signs=mx.array(rng.choice([-1.,1.],(32,64,64,1)).astype("f"))
    results=[]
    for i,s in enumerate("0123"):
        w,forward,tangent=operators(p,mode,s)
        @mx.compile
        def run(a,b,ra,rb,flips):
            def one(mask):
                g=mx.grad(lambda q:(forward(q,a)*ra*mask).sum())(w)
                v=-g/mx.sqrt((g*g).sum())
                response=tangent(v,b)
                return mx.stack([mx.sqrt((response*response).sum()),-(response*rb).sum()])
            # Paired +/- controls cancel the mean signed gain exactly.
            out=mx.vmap(one)(mx.concatenate([mx.ones((1,64,1)),flips]))
            return out[0],out[1:,0].mean()
        inp=mx.array(xs[i].astype("f"))
        pairs=[]
        for j in range(32):
            a,b=inp[2*j],inp[2*j+1]
            ra,rb=r[i,2*j],r[i,2*j+1]
            if j==0:
                keys=[k+s for k in ("global","cross","glu","down") if k+s in p]
                g=mx.grad(lambda q:loss(cf.expand({**p,**q},mode),x[:,:1],y[:,:1]))({k:p[k] for k in keys})
                full=mx.concatenate([g[k].reshape(-1) for k in keys])
                local=mx.grad(lambda q:(forward(q,a)*ra).sum())(w)
                assert (mx.square(full-local).sum()/mx.square(full).sum()).item()<1e-6
            obs,base=run(a,b,ra,rb,signs[j])
            pairs.append(mx.stack([obs[0]-base,obs[1]]))
        results.append(np.asarray(mx.stack(pairs),float))
    out=np.stack(results,1)
    assert np.isfinite(out).all()
    print("PASS zero intervention, full gradient parity",name,flush=True)
    return out


def main(data):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    rows=suffix(data,1,32).reshape(64,64)
    rng=np.random.default_rng(192)
    rows=rows[rng.permutation(64)]
    idx=rng.integers(32,size=(10000,32))
    for name,pin in [("r161","beed239ec647ee1625cd1514010ca8c932da07295104e6371f41c8c359da9471"),
                     ("r188","cfc7eac4c713dc58f6c6b58fe71b198564b7a9e1cbffd038eebae509759466b2"),
                     ("r190","39a0dd6dcc4207997c91fad9cee082c76a84fe4fe1c675a86309c9176758252e")]:
        a=measure(data,name,pin,rows)
        if name=="r161":
            ref=a
        for label,t in [(name,a)]+([] if name=="r161" else [(name+"-r161",a-ref)]):
            print(label,"response excess and gain, mean, marginal 95% lower, upper",
                  np.hstack([t.mean(0),*np.quantile(t[idx].mean(1),[.025,.975],axis=0)]),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
