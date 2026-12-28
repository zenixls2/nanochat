"""Frozen trajectory partition calibration and small directed-chain contrasts."""
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np
import torch
from scripts.srn_r86 import SHA, BASE, verify, shifted, forward, predict, data_for, digest
from scripts.srn_bpe import restore
from nanochat.srn_lastkv import predict as last


def extract(p,x):
    rows = []
    for _,pi,r,z,u in forward(p,x,mx.full((4,x.shape[1]),4),trajectory=True):
        per = (r[...,None]*mx.softmax(z,-1)).sum(-2)
        v = u[1:]-u[:-1]
        a = v[1:]-v[:-1]
        features = mx.stack([(v*v).mean((0,3)),(a*a).mean((0,3)),
                             .5*mx.abs(per[1:]-per[:-1]).sum(-1).mean(0)],-1)
        rows.append((pi.transpose(1,2,0),features,per.transpose(1,2,0,3)))
    return tuple(mx.concatenate(col,1) for col in zip(*rows))


def collect(f,batches):
    rows = []
    for batch in batches:
        x,_,y = shifted(batch)
        a,s,l = f(x,y)
        rows.append(np.array(mx.concatenate([a,s,l],-1)).reshape(-1,11))
    d = np.concatenate(rows).astype("float64")
    assert np.isfinite(d).all() and d[:,7:].min()>0
    return d[:,:4],d[:,4:7],d[:,7:]


def bins(s,median,mask):
    return ((s>median) @ np.array([1,2,4])) & mask


def stats(r,a,l):
    prob = ((a@r)*l).sum(1)
    return np.log(prob).sum(), a.T@(l/prob[:,None])


def fit(a,s,l,median,mask):
    idx = bins(s,median,mask)
    maps = np.tile(BASE,(8,1,1))
    for i in np.unique(idx):
        b,y = a[idx==i],l[idx==i]
        r = maps[i]
        initial = stats(r,b,y)[0]
        for _ in range(32):
            _,g = stats(r,b,y)
            delta = BASE[g.argmax(1)]-r
            if (delta*g).sum()<1e-7*len(b):
                break
            ratio = ((b@delta)*y).sum(1)/((b@r)*y).sum(1)
            lo,hi = 0.,1.
            for _ in range(14):
                m = (lo+hi)/2
                if (ratio/(1+m*ratio)).sum()>0:
                    lo = m
                else:
                    hi = m
            r += lo*delta
        assert stats(r,b,y)[0]>=initial-1e-6
    assert maps.min()>=.05-1e-10
    np.testing.assert_allclose(maps.sum(-1),1.,atol=1e-10)
    return maps


def raw(pi):
    a = np.maximum(pi-.05,0.)
    return a/a.sum(-1,keepdims=True)


def report(maps,median,mask,pi,s,l):
    a = raw(pi)
    k = 262007*np.log(2)
    assert abs(-np.log((pi*l).sum(1)).sum()/k-2.115454)<3e-6
    idx = bins(s,median,mask)
    total = np.zeros(3)
    for i in np.unique(idx):
        r = maps[i]
        v,g = stats(r,a[idx==i],l[idx==i])
        total += [-v]+[-v+(r*g).sum()-e*g.sum()-(1-4*e)*g.max(1).sum() for e in (.05,0.)]
    print("mask",mask,"BPB / lower .05 / lower 0",total/k,flush=True)


def graphs(tok):
    # No prompt, label or graph used for fitting. Four external single-character candidates.
    rng = np.random.default_rng(87001)
    prompts,at,choices,gold = [],[],[],[]
    for k in range(1,5):
        for j in range(128):
            names,rename = rng.permutation(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")).reshape(2,13)
            n = k+1
            edges = [(i,i+1) for i in list(range(k))+list(range(n,n+k))]+[(10,11)]
            order = rng.permutation(len(edges))
            cut = int(rng.integers(k))
            opts = np.roll([k,n+k,0,n],j%4)
            for variant in range(4):
                letters = rename if variant==1 else names
                facts = edges.copy()
                if variant==2:
                    facts[-1] = (10,12)
                if variant==3:
                    facts[cut],facts[k+cut] = (cut,n+cut+1),(n+cut,cut+1)
                text = "".join(f"{letters[a]}>{letters[b]};" for a,b in (facts[i] for i in order))
                text += f" From {letters[0]} after {k} steps:"
                seq = tok.encode(text)
                ids = [tok.encode(letters[o]) for o in opts]
                assert len(seq)<64 and all(len(v)==1 for v in ids)
                assert all(tok.encode(text+letters[o])==seq+v for o,v in zip(opts,ids))
                prompts.append([1015]+seq+[0]*(63-len(seq)))
                at.append(len(seq))
                choices.append([v[0] for v in ids])
                gold.append((j+int(variant==3))%4)
    return np.array(prompts,np.int32),np.array(at),np.array(choices),np.array(gold)


def bounds(per,opts,gold,floor):
    # Diagnostic only, after inference. Strict winner possible at one
    # simplex vertex => witness. One rival dominates all => impossible.
    scores = np.take_along_axis(per,opts[:,None,:],axis=2).astype(float)
    vertices = (1-4*floor)*scores+floor*scores.sum(1,keepdims=True)
    delta = np.take_along_axis(vertices,gold[:,None,None],axis=2)-vertices
    delta[np.arange(len(gold)),:,gold] = np.inf
    return delta.min(2).max(1)>0,delta.max(1).min(1)>0


def evaluate(p,q,router,tok):
    x,at,opts,gold = graphs(tok)
    med,maps = router
    def run(ids,t):
        a,s,v = extract(p,ids)
        ix = mx.arange(ids.shape[1]),t
        return (last(q,ids,3).transpose(1,0,2)[ix],last(q,ids,4).transpose(1,0,2)[ix],
                a[ix],s[ix],v[ix])
    f = mx.compile(run)
    outputs,exits = [],[]
    for i in range(0,len(x),16):
        b,c,pi,s,l = map(np.array,f(mx.array(x[i:i+16].T.copy()),mx.array(at[i:i+16],mx.int32)))
        w = (raw(pi.astype(float))[:,None]@maps[bins(s,med,7)])[:,0]
        exits.append(l)
        outputs.append(np.stack([b,c,(pi[...,None]*l).sum(1),(w[...,None]*l).sum(1)]))
    prob = np.concatenate(outputs,1)
    np.testing.assert_allclose(prob.sum(-1),1.,atol=2e-5)
    scores = np.take_along_axis(prob,opts[None],-1)
    hit = ((scores.argmax(-1)==gold)&((scores==scores.max(-1,keepdims=True)).sum(-1)==1))
    hit = hit.reshape(4,4,128,4)
    token_gold = np.take_along_axis(opts,gold[:,None],-1)[:,0]
    print("full vocab unique hits",((prob.argmax(-1)==token_gold)&
          ((prob==prob.max(-1,keepdims=True)).sum(-1)==1)).sum(1))
    print("original vs edited choice changes",
          (scores.argmax(-1).reshape(4,-1,4)[:,:,0]!=scores.argmax(-1).reshape(4,-1,4)[:,:,3]).sum(1))
    for floor in (0.,.05):
        lo,hi = bounds(np.concatenate(exits),opts,gold,floor)
        assert np.all(~lo|hi) and np.all(~hit[2:].reshape(2,-1)|hi)
        for tag,r in zip(("witness","upper"),(lo,hi)):
            b = r.reshape(4,128,4)
            print("diagnostic",floor,tag,"items",r.sum(),"pairs",
                  (b[:,:,0]&b[:,:,3]).sum(1),"groups",b.all(2).sum(1))
    groups = hit.all(-1)
    rng = np.random.default_rng(871)
    ix = rng.integers(128,size=(2000,4,128))
    for name,h,g in zip(("R81-D3","R81-D4","R85","trajectory"),hit,groups):
        diff = g.astype(int)-groups[0]
        boot = diff[np.arange(4)[None,:,None],ix].mean((1,2))
        print(name,"items",h.sum((1,2)),"original+edit",(h[:,:,0]&h[:,:,3]).sum(1),
              "groups",g.sum(1),"repairs/regressions",(diff>0).sum(),(diff<0).sum(),
              "bootstrap",np.quantile(boot,[.025,.975]),flush=True)


def main(data,out):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    verify()
    path = data/"r81full"/"last.npz"
    assert digest(path)=="ad956530cd89b014d8c5350a4db104f1ae0fd2d335bf2ccec78616ae7408c750"
    q = mx.load(str(path))
    path = data/"r85full"/"exits.npz"
    assert digest(path)==SHA
    p = mx.load(str(path))
    def gather(x,y):
        a,s,v = extract(p,x)
        return a,s,mx.take_along_axis(v,y.T[...,None,None],axis=-1)[...,0]
    f = mx.compile(gather)
    x,_,y = shifted(torch.randint(1015,(3,64),generator=torch.Generator().manual_seed(87)))
    a,s,v = extract(p,x)
    np.testing.assert_allclose(np.array((a[...,None]*v).sum(2)),np.array(predict(p,x)),atol=3e-6)
    for orig,other in zip(f(x,y)[:2],f(x,(y+1)%1015)[:2]):
        np.testing.assert_array_equal(np.array(orig),np.array(other))
    changed = mx.concatenate([x[:33],(x[33:]+17)%1015])
    for fn in (lambda z:extract(p,z),lambda z:tuple(last(q,z,d).transpose(1,0,2) for d in (3,4))):
        for b,c in zip(fn(x),fn(changed)):
            np.testing.assert_allclose(np.array(b[:,:33]),np.array(c[:,:33]),atol=3e-6)
    print("PASS target independence, future intervention, R85 independent mixture replay",flush=True)
    fixture = np.array([[[.3,.6,.1,0],[.3,.1,.6,0]]*2,[[.1,.6,.2,.1]]*4,[[.7,.1,.1,.1]]*4])
    lo,hi = bounds(fixture,np.tile(np.arange(4),(3,1)),np.zeros(3,int),0.)
    assert lo.tolist()==[False,False,True] and hi.tolist()==[True,False,True]
    if out.name=="r87margin":
        path = data/"r87route"/"router.npz"
        assert digest(path)=="44545af528dca1be1a9c50339593a74bf89d887484f11e714ea0a4436d9b1dc2"
        bpe = path.with_name("bpe.json")
        assert digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
        with np.load(path,allow_pickle=False) as ck:
            evaluate(p,q,(ck["median"],ck["maps"][-1]),restore(bpe))
        return
    cache,val = data_for(data,out)
    with cache.open("rb") as stream:
        stream.seek(48000*2048*2)
        ids = np.fromfile(stream,"<u2",397*2048).astype("int64")
    cache.unlink()
    assert len(ids)==397*2048 and ids.max()<1015
    tok = restore(out/"bpe.json")
    graphs(tok)
    pi,s,l = collect(f,torch.from_numpy(ids).reshape(-1,64).split(16))
    med = np.median(s,axis=0)
    arms = (0,3,4,7)
    np.savez(out/"router.npz",median=med,maps=np.stack([fit(raw(pi),s,l,med,m) for m in arms]))
    with np.load(out/"router.npz",allow_pickle=False) as ck:
        med,maps = ck["median"],ck["maps"]
    test = collect(f,val.split(16))
    for mask,r in zip(arms,maps):
        report(r,med,mask,*test)
    evaluate(p,q,(med,maps[-1]),tok)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
