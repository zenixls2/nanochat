"""Cross-pair Jacobian coupling via two independent output sketches."""
from scripts.cfn189 import suffix,load,cf,mx,np,torch,Path,sys,predict


def layer(p,mode,s):
    left,right=np.triu_indices(8,1)
    masks=mx.array(np.eye(8,dtype="f").repeat(12,1))
    i,j=mx.array(left.astype("i")),mx.array(right.astype("i"))
    w={k:p[k] for k in ("glu"+s,"down"+s)}
    assert sum(a.size for a in w.values())==13824
    def pair(q,x):
        z=cf.expand({**p,**q},mode)
        g,v=mx.split((x[None]*masks[:,None])@z["glu"+s],2,-1)
        return .5*(g[i]*v[j]+g[j]*v[i])@z["down"+s]
    def rows(x,noise):
        def one(a,b):
            def scalar(q):
                z=cf.expand({**p,**q},mode)
                g,v=mx.split((x*mx.stack([a,b])[:,None])@z["glu"+s],2,-1)
                return (.5*((g[0]*v[1]+g[1]*v[0])@z["down"+s])*noise).sum()
            g=mx.grad(scalar)(w)
            return mx.concatenate([a.reshape(-1) for a in g.values()])
        return mx.vmap(one)(masks[i],masks[j])
    compiled=mx.compile(rows)
    def gram(u,v):
        assert u.dtype==v.dtype==np.float64
        return np.square(u@v.T)
    def score(x,a,b):
        return gram(*(np.asarray(compiled(x,r)).astype(np.float64) for r in (a,b)))
    def check(x):
        z=cf.expand(p,mode)
        def even(h):
            g,v=mx.split(h@z["glu"+s],2,-1)
            return .5*(g*v)@z["down"+s]
        a,b=x*masks[0],x*masks[1]
        cf.compare(pair(w,x)[0],even(a+b)-even(a)-even(b),2e-5,1e-4)
        r=mx.ones_like(x)
        u=rows(x,r)
        grad=mx.grad(lambda q:pair(q,x)[0].sum())(w)
        cf.compare(u[0],mx.concatenate([a.reshape(-1) for a in grad.values()]),2e-4,1e-4)
        cf.compare(compiled(x,r),u,2e-4,1e-4)
        t=np.asarray(compiled(x,r)).astype(np.float64)
        t2=np.asarray(compiled(x,r)).astype(np.float64)
        np.testing.assert_allclose(t,t2,rtol=1e-4,atol=2e-4)
        np.testing.assert_allclose(gram(t,t2),np.einsum("ik,jk->ij",t,t2)**2,rtol=1e-8,atol=1e-6)
    return score,check


def main(data):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    rows=suffix(data,1,8).reshape(16,64)
    x=np.concatenate([np.full((16,1),1015,"i"),rows[:,:-1]],1)
    pairs=list(zip(*np.triu_indices(8,1)))
    overlap=np.array([[len(set(a)&set(b)) for b in pairs] for a in pairs])
    results=[]
    for name,pin in [("r161","beed239ec647ee1625cd1514010ca8c932da07295104e6371f41c8c359da9471"),
                     ("r194","8291500dc4dd9f8ee6e951e1d02159bb6039d5f3b47f84bf88bd9174998538a7")]:
        mode=cf.partition(data,name)
        cf.check(mode,True,False)
        p=load(data,name,pin,cf.initial(mode))
        inputs=[]
        ref=cf.oracle(p,x,mode,inputs=inputs)
        assert abs(ref-np.asarray(predict(cf.expand(p,mode),mx.array(x.T)))).sum(-1).max()<2e-4
        rng=np.random.default_rng(195)
        layers=[]
        for s,h in zip("0123",inputs,strict=True):
            run,check=layer(p,mode,s)
            check(mx.array(h[0].astype("f")))
            docs=[]
            for row in h:
                a=mx.array(row.astype("f"))
                total=np.zeros((28,28))
                for _ in range(64):
                    noise=mx.array((2*rng.integers(2,size=(2,64,96))-1).astype("f"))
                    total+=np.asarray(run(a,noise[0],noise[1]))
                docs.append([total[overlap==k].sum()/total.sum() for k in (0,1,2)])
            layers.append(docs)
        r=np.asarray(layers)
        assert np.isfinite(r).all()
        print(name,"disjoint, one shared, diagonal",r.mean(1),flush=True)
        results.append(1-r[:,:,2].mean(0))
    diff=results[1]-results[0]
    idx=rng.integers(len(diff),size=(10000,len(diff)))
    print("R194-R161 off-diagonal",diff.mean(),"95%",np.quantile(diff[idx].mean(1),[.025,.975]))


if __name__=="__main__":
    main(Path(sys.argv[1]))
