"""Local FFN transfer probe. Only the unused end of the training shard."""
from scripts.cfn178 import (TRAIN,VAL,documents,digest,restore,sha256,load,cf,
                            loss,mx,np,torch,Path,sys)
from nanochat.cfn_wide import predict


def suffix(data,count,width):
    train,val=(data/f"climbmix_{i:05d}.parquet" for i in (0,6542))
    assert digest(train)==TRAIN and digest(val)==VAL
    cache=data/"r93control/train.u16"
    bpe=data/"r95full/bpe.json"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    tok=restore(bpe)
    def key(text):
        return sha256(text.strip().encode()).digest()
    held=set()
    size=0
    for text in documents(val):
        held.add(key(text))
        size+=len(text)
        if size>=300000:
            break
    # Replay backwards from the known cache end, byte-checking each document.
    tail=[]
    seen=set()
    for text in documents(train):
        k=key(text)
        if k not in held:
            tail.append((k,k not in seen,text))
            seen.add(k)
            if len(tail)>2048:
                del tail[:256]
    ids=np.fromfile(cache,dtype="<u2",offset=2*98304000)
    end=len(ids)+98304000
    rows={}
    for k,unique,text in reversed(tail):
        seq=tok.encode("\n"+text)
        start=end-len(seq)
        if start<98304000:
            break
        assert np.array_equal(ids[start-98304000:end-98304000],seq)
        pos=start+1+(-(start+1))%64
        if unique and pos+64<=end:
            rows[k]=ids[pos-98304000:pos-98304000+64].copy()
        end=start
    n=2*count*width
    assert len(rows)>=n and not rows.keys()&held
    print("PASS unused train documents",len(rows),"first verified offset",end,flush=True)
    return np.stack([rows[k] for k in sorted(rows)[:n]]).astype("i").reshape(count,2,width,64)


def norm(w):
    return mx.sqrt(sum(mx.sum(v*v) for v in w.values()))


def matched(p,z,mode,keys,pairs):
    def dot(a,b):
        return sum((a[k]*b[k]).sum() for k in keys).item()
    def inputs(t):
        y=mx.array(t.T)
        x=mx.concatenate([mx.full((1,len(t)),1015),y[:-1]])
        assert mx.array_equal(x[1:],y[:-1]).item()
        return x,y
    def arm(shared):
        w={k:(p if shared else z)[k] for k in keys}
        def expand(v):
            return cf.expand({**p,**v},mode) if shared else {**z,**v}
        assert all(mx.array_equal(expand(w)[k],v).item() for k,v in z.items())
        grad=mx.compile(mx.grad(lambda v,x,y:loss(expand(v),x,y)))
        @mx.compile
        def score(v,x,y):
            return -mx.log(mx.take_along_axis(predict(expand(v),x),y.T[...,None],-1)).mean()
        out=[]
        for a,b in pairs:
            x,y=inputs(a)
            g=grad(w,x,y)
            d=dot(g,g)
            assert np.isfinite(d) and d>0
            base=score(w,x,y).item()
            assert abs(base-loss(z,x,y).item())<2e-5
            def move(t):
                return {k:w[k]-(t/d)*g[k] for k in keys}
            def gain(t):
                return base-score(move(t),x,y).item()
            lo,hi=0.,.0025
            while gain(hi)<.01 and hi<.08:
                lo,hi=hi,hi*2
            assert gain(hi)>=.01, "unmatched; finite comparison inconclusive"
            for _ in range(15):
                mid=(lo+hi)/2
                if gain(mid)<.01:
                    lo=mid
                else:
                    hi=mid
            assert abs(gain(hi)-.01)<5e-6
            changed=expand(move(hi))
            assert all(mx.array_equal(changed[k],z[k]).item() for k in z if k not in keys)
            np.testing.assert_allclose(norm({k:changed[k]-z[k] for k in keys}).item(),
                                       hi/d**.5,rtol=.001)
            xb,yb=inputs(b)
            out.append([dot(g,grad(w,xb,yb))/d,score(w,xb,yb).item()-score(move(hi),xb,yb).item()])
        return np.array(out)
    c,u=arm(True),arm(False)
    assert np.isfinite(c+u).all()
    idx=np.random.default_rng(184).integers(len(c),size=(10000,len(c)))
    print("PASS matched A gain .01 within 5e-6, expanded norms, frozen non-FFN, shifted NLL")
    print("B slope and gain C U",c.mean(0),u.mean(0),"U-C",(u-c).mean(0),
          "Bonferroni 95%",np.quantile((u-c)[idx].mean(1),[.0125,.9875],axis=0))


def main(data):
    torch.set_num_threads(1)
    mx.set_cache_limit(48<<20)
    mode=cf.partition(data,"r161")
    assert mode==(data/"r161/head.bits").read_bytes()
    cf.check(mode,True,False)
    p=load(data,"r161","beed239ec647ee1625cd1514010ca8c932da07295104e6371f41c8c359da9471",cf.initial(mode))
    z=cf.expand(p,mode)
    keys=sorted(k for k in p if k.startswith(("glu","down")))
    assert len(keys)==8 and sum(p[k].size for k in keys)==55296
    radius=.001*norm({k:z[k] for k in keys}).item()
    results=[]
    fresh=sys.argv[2:]==["fresh"]
    count,width=(19,4) if fresh else ((10,32) if sys.argv[2:]==["wide"] else (32,4))
    pairs=(suffix(data,19,18).reshape(19,9,4,64) if fresh else suffix(data,count,width))
    print("pairs, documents per side",count,width,flush=True)
    if sys.argv[2:]==["matched"]:
        return matched(p,z,mode,keys,pairs)
    for shared in (True,False):
        w0={k:(p if shared else z)[k] for k in keys}
        def unpack(w):
            return cf.expand({**p,**w},mode) if shared else {**z,**w}
        assert all(mx.array_equal(unpack(w0)[k],v).item() for k,v in z.items())
        @mx.compile
        def step(w,x,y):
            grad=mx.grad(lambda v:loss(unpack(v),x,y))(w)
            scale=radius/norm(grad)
            return {k:w[k]-scale*grad[k] for k in keys}
        def score(w,x,y):
            prob=mx.take_along_axis(predict(unpack(w),x),y.T[...,None],-1)
            return -np.log(np.asarray(prob).astype(float)).mean()
        scores=[]
        for i,block in enumerate(pairs):
            def inputs(t):
                y=mx.array(t.T)
                x=mx.concatenate([mx.full((1,width),1015),y[:-1]])
                assert mx.array_equal(x[1:],y[:-1]).item()
                return x,y
            if fresh:
                train=[inputs(t) for t in block[:-1]]
                assert len(train)==8
                first=step(w0,*train[0])
                ends=[]
                for schedule in (train,[train[0]]*8):
                    w=first
                    for batch in schedule[1:]:
                        new=step(w,*batch)
                        if i==0:
                            v,u=unpack(new),unpack(w)
                            np.testing.assert_allclose(norm({k:v[k]-u[k] for k in keys}).item(),radius,rtol=1e-4)
                            assert all(mx.array_equal(v[k],z[k]).item() for k in z if k not in keys)
                        w=new
                    ends.append(w)
                test=inputs(block[-1])
                scores.append([score(w,*test) for w in ends])
                if i==0:
                    for w,s in zip(ends,scores[-1]):
                        assert abs(loss(unpack(w),*test).item()-s)<2e-5
                continue
            a,b=block
            x,y=inputs(a)
            w=w0
            for j in range(8):
                new=step(w,x,y)
                if i==0:
                    v,u=unpack(new),unpack(w)
                    np.testing.assert_allclose(norm({k:v[k]-u[k] for k in keys}).item(),radius,rtol=1e-4)
                    assert all(mx.array_equal(v[k],z[k]).item() for k in z if k not in keys)
                w=new
            scores.append([score(w,x,y),score(w,*inputs(b))])
            if i==0:
                assert abs(loss(unpack(w),x,y).item()-scores[-1][0])<2e-5
        results.append(np.array(scores))
    a,b=(results[0]-results[1]).T
    stats=np.stack([a,b,a-b if fresh else 2*b-a],1)
    assert np.isfinite(stats).all()
    idx=np.random.default_rng(182).integers(count,size=(10000,count))
    print("PASS identical starts, expanded step norms, frozen non-FFN, shifted NLL")
    if fresh:
        print("fresh repeat NLL C U",*[r.mean(0) for r in results])
    print("C-U fresh repeat interaction" if fresh else "a b 2b-a nats/token",stats.mean(0),"Bonferroni 95%",
          np.quantile(stats[idx].mean(1),[.05/6,1-.05/6],axis=0))


if __name__=="__main__":
    main(Path(sys.argv[1]))
