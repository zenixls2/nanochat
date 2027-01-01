"""Matched fitting: last FFN versus its fixed tangent on unused train documents."""
from scripts.cfn189 import suffix,load,cf,mx,np,torch,Path,sys,predict,operators
from nanochat.cfn_wide import loss


def main(data):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    mode=cf.partition(data,"r161")
    cf.check(mode,True,False)
    p=load(data,"r161","beed239ec647ee1625cd1514010ca8c932da07295104e6371f41c8c359da9471",cf.initial(mode))
    z=cf.expand(p,mode)
    w,_,tangent=operators(p,mode,"3")
    def actual(d,x,y,h):
        a,b=mx.split(w+d,[p["glu3"].size])
        return loss(cf.expand({**p,"glu3":a.reshape(p["glu3"].shape),
                               "down3":b.reshape(p["down3"].shape)},mode),x,y)
    def linear(d,x,y,h):
        return loss(z,x,y,ffn_delta=[0,0,0,tangent(d,h)])
    arms=[(mx.compile(f),mx.compile(mx.value_and_grad(f))) for f in (actual,linear)]
    zero=mx.zeros_like(w)
    step=.001*mx.sqrt((w*w).sum())
    def fit(f,vg,a,target):
        d=zero
        for i in range(1,65):
            _,g=vg(d,*a)
            move=-step*g/mx.sqrt((g*g).sum())
            if f(d+move,*a).item()<=target:
                lo,hi=0.,1.
                for _ in range(24):
                    mid=(lo+hi)/2
                    q=d+mid*move
                    err=f(q,*a).item()-target
                    if abs(err)<1e-5:
                        return q,i,err
                    if err>0:
                        lo=mid
                    else:
                        hi=mid
                raise ArithmeticError("bisection failed")
            d=d+move
        return None
    results=[]
    for j,rows in enumerate(suffix(data,32,10).reshape(32,20,64)):
        y=mx.array(rows.T)
        x=mx.concatenate([mx.full((1,20),1015),y[:-1]])
        inputs=[]
        ref=cf.oracle(p,np.asarray(x.T),mode,inputs=inputs)
        prob=predict(z,x)
        assert abs(ref-np.asarray(prob)).sum(-1).max()<2e-4
        h=mx.array(inputs[3].astype("f"))
        a=x[:,:16],y[:,:16],h[:16]
        b=x[:,16:],y[:,16:],h[16:]
        base=-mx.log(mx.take_along_axis(prob[:16],a[1].T[...,None],-1)).mean()
        (u,g),(v,k)=[vg(zero,*a) for _,vg in arms]
        for t in (u,v):
            cf.compare(t,base,2e-5,0)
        assert (mx.square(g-k).sum()/(g*g).sum()).item()<1e-6
        if not j:
            print("PASS FP64 inputs, shifted prediction, loss and initial gradient",flush=True)
        fits=[fit(f,vg,a,base.item()-.05) for f,vg in arms]
        if None in fits:
            print("INCONCLUSIVE unmatched group",j,flush=True)
            return
        scores=[f(q,*b).item() for (f,_),(q,_,_) in zip(arms,fits)]
        results.append(scores+[t[1] for t in fits]+[abs(t[2]) for t in fits])
    r=np.array(results)
    assert np.isfinite(r).all()
    diff=r[:,0]-r[:,1]
    idx=np.random.default_rng(193).integers(32,size=(10000,32))
    print("groups",len(r),"B NLL and steps actual/tangent",r[:,:4].mean(0),
          "max match error",r[:,4:].max(),"delta",diff.mean(),
          "95%",np.quantile(diff[idx].mean(1),[.025,.975]),"wins",sum(diff<0))


if __name__=="__main__":
    main(Path(sys.argv[1]))
