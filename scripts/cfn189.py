"""Paired Hutchinson trace measurements on frozen FFNs, no target inputs."""
from scripts.cfn182 import suffix,load,cf,mx,np,torch,Path,sys,predict


def operators(p,mode,s):
    keys=[k+s for k in ("global","cross","glu","down") if k+s in p]
    cuts=np.cumsum([p[k].size for k in keys])
    assert cuts[-1]==13824
    def matrices(w):
        args={k:a.reshape(p[k].shape) for k,a in zip(keys,mx.split(w,cuts[:-1].tolist()))}
        m=cf.expand({**p,**args},mode)
        return m["glu"+s],m["down"+s]
    w=mx.concatenate([p[k].reshape(-1) for k in keys])
    u,d=matrices(w)
    u0,d0=matrices(mx.zeros_like(w))
    def forward(q,x):
        a,b=matrices(q)
        g,v=mx.split(x@a,2,-1)
        return (g*mx.sigmoid(g)*v)@b
    def tangent(q,x):
        a,b=matrices(q)
        g,v=mx.split(x@u,2,-1)
        dg,dv=mx.split(x@(a-u0),2,-1)
        r=mx.sigmoid(g)
        return ((r*(1+g*(1-r))*dg*v+g*r*dv)@d+(g*r*v)@(b-d0))
    return w,forward,tangent


def trace(p,mode,s,inputs):
    w,forward,tangent=operators(p,mode,s)
    @mx.compile
    def gram(v,x):
        y=tangent(v,x)
        return mx.grad(lambda q:(forward(q,x)*y).sum())(w)/len(x)
    rng=np.random.default_rng(189)
    probes=rng.choice([-1.,1.],(128,13824)).astype("f")
    for name,rows in inputs.items():
        x=mx.array(rows[int(s)].reshape(-1,96).astype("f"))
        assert x.shape==(4096,96)
        v=mx.array(probes[0])
        tiny=x[:32]
        dy=tangent(v,tiny)
        diff=(forward(w+.001*v,tiny)-forward(w-.001*v,tiny))/.002
        assert (mx.square(diff-dy).sum()/(dy*dy).sum()).item()<1e-6
        np.testing.assert_allclose((gram(v,tiny)*v).sum().item(),(dy*dy).sum().item()/32,rtol=1e-5)
        gv=np.stack([np.asarray(gram(mx.array(a),x)) for a in probes]).astype(float)
        t=(probes*gv).sum(1)
        t2=(gv*gv).sum(1)
        assert np.isfinite(t2).all() and min(t)>0
        # Exclude same-probe pairs from the squared trace estimate.
        def pr(a,b):
            return (a.sum()**2-a@a)/((len(a)-1)*b.sum())
        print("layer",s,"input",name,"participation 64/128",pr(t[:64],t2[:64]),pr(t,t2),flush=True)


def main(data):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    rows=suffix(data,1,32).reshape(64,64)
    x=np.concatenate([np.full((64,1),1015,"i"),rows[:,:-1]],1)
    models={}
    inputs={}
    for name,pin in [("r161","beed239ec647ee1625cd1514010ca8c932da07295104e6371f41c8c359da9471"),
                     ("r188","cfc7eac4c713dc58f6c6b58fe71b198564b7a9e1cbffd038eebae509759466b2")]:
        mode=cf.partition(data,name)
        cf.check(mode,True,False)
        p=load(data,name,pin,cf.initial(mode))
        models[name]=(p,mode)
        inputs[name]=[]
        ref=cf.oracle(p,x,mode,inputs=inputs[name])
        prob=np.asarray(predict(cf.expand(p,mode),mx.array(x.T)))
        assert len(inputs[name])==4 and abs(ref-prob).sum(-1).max()<2e-4
    for name,(p,mode) in models.items():
        print("FFN",name,flush=True)
        for s in "0123":
            trace(p,mode,s,inputs)
    print("PASS finite differences and Gram quadratic form, frozen train suffix only")


if __name__=="__main__":
    main(Path(sys.argv[1]))
