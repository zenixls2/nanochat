"""One-step collateral effects on training documents only."""
from scripts.cfn178 import windows,dense,load,cf,loss,mx,np,torch,Path,sys
from scripts.cfn135 import pull
from nanochat.cfn_wide import predict


def batch(rows):
    y=mx.array(rows.T)
    x=mx.concatenate([mx.full((1,32),1015),y[:-1]])
    assert mx.array_equal(x[1:],y[:-1]).item()
    return x,y


def main(data):
    torch.set_num_threads(1)
    mx.set_cache_limit(48<<20)
    mode=cf.partition(data,"r161")
    assert mode==(data/"r161/head.bits").read_bytes()
    cf.check(mode,True,False)
    p=load(data,"r161","beed239ec647ee1625cd1514010ca8c932da07295104e6371f41c8c359da9471",cf.initial(mode))
    assert sum(a.size for a in p.values())==122144
    z=cf.expand(p,mode)
    w=p["down0"]
    d=z["down0"]
    a,b=windows(data,paired=True).reshape(2,32,32,64)
    stats=[]
    for i in range(32):
        x,y=batch(a[i])
        mask=(mx.arange(96)//12==i%8)
        grad=mx.grad(lambda v:loss(dict(z,down0=v),x,y))(d)*mask
        g=pull(p,mode,{"down0":grad})["down0"]
        assert mx.linalg.norm(g).item()>0
        step=-.001*mx.linalg.norm(w)/mx.linalg.norm(g)*g
        new=cf.expand(dict(p,down0=w+step),mode)["down0"]
        np.testing.assert_allclose(np.asarray(new),dense(np.asarray(w+step).reshape(384,12)),atol=1e-7)
        control=mx.where(mask,new,d)
        assert mx.array_equal(control*mask,new*mask).item()
        assert mx.array_equal(control*(~mask),d*(~mask)).item()
        x,y=batch(b[i])
        def nll(v):
            pr=predict(dict(z,down0=v),x)
            prob=mx.take_along_axis(pr,y.T[...,None],-1)
            return -np.log(np.asarray(prob).astype(float)).mean()
        base=nll(d)
        if i==0:
            assert nll(mx.where(mask,d,d))==base
            assert abs(loss(z,x,y).item()-base)<2e-5
        c,s=nll(control),nll(new)
        stats.append([c-base,s-c,s-base])
    m=np.array(stats).reshape(4,8,3)
    assert np.isfinite(m).all()
    np.testing.assert_allclose(m[:,:,0]+m[:,:,1],m[:,:,2],atol=1e-12)
    ix=np.random.default_rng(179).integers(4,size=(10000,4,8))
    boot=m[ix,np.arange(8)].mean((1,2))
    print("PASS frozen one-step, zero step, source and collateral masks")
    print("C-base S-C S-base nats/token",m.mean((0,1)),"97.5%",np.quantile(boot,[.0125,.9875],axis=0))


if __name__=="__main__":
    main(Path(sys.argv[1]))
