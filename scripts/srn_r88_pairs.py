"""R88 follow-up. Equal data/steps from one frozen language checkpoint."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
import torch
from scripts.srn_r87 import graphs,restore,digest
from scripts.srn_r88 import checks
from nanochat.srn_fusion import forward,predict


def pair_data(tok,held,steps=1024):
    """Independent graphs, same wording as R87. Construct targets with the paths."""
    rng = np.random.default_rng(88002)
    train = []
    for j in range(steps*8):
        k = int(rng.integers(1,5))
        n = k+1
        names,rename = rng.permutation(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")).reshape(2,13)
        cut = int(rng.integers(k))
        order = rng.permutation(2*k+1)
        for v in range(4):
            letters = rename if v==1 else names
            pairs = [(i,i+1) for i in range(k)]+[(i+n,i+n+1) for i in range(k)]
            pairs.append((10,12 if v==2 else 11))
            if v==3:
                pairs[cut],pairs[cut+k] = (cut,n+cut+1),(n+cut,cut+1)
            text = "".join(letters[pairs[i][0]]+">"+letters[pairs[i][1]]+";" for i in order)
            text += f" From {letters[0]} after {k} steps:"
            seq = tok.encode(text)
            token = tok.encode(letters[k+n*(v==3)])
            assert len(seq)<64 and len(token)==1
            row = [1015]+seq+[0]*(63-len(seq))
            train.append(row+[len(seq),token[0]])
    a = np.array(train,np.int32)
    assert not set(map(bytes,a[:,:64])).intersection(map(bytes,held))
    return a.reshape(steps,32,66)


def transfer(tok):
    """New names/order draws and wording. Same edge notation and candidate protocol."""
    rng = np.random.default_rng(88901)
    rows = []
    for k in range(1,5):
        for j in range(128):
            names = rng.permutation(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")).reshape(2,13)
            n = k+1
            cut = int(rng.integers(k))
            order = rng.permutation(2*k+1)
            for v in range(4):
                alpha = names[int(v==1)]
                edges = [(i,i+1) for i in (*range(k),*range(n,n+k))]
                edges.append((10,11+int(v==2)))
                if v==3:
                    edges[cut],edges[cut+k] = (cut,cut+n+1),(cut+n,cut+1)
                facts = "".join(alpha[edges[i][0]]+">"+alpha[edges[i][1]]+";" for i in order)
                text = facts+f" Start {alpha[0]}, {k} moves:"
                seq = tok.encode(text)
                opts = np.roll([k,n+k,0,n],j%4)
                choices = [tok.encode(alpha[i]) for i in opts]
                assert len(seq)<64 and all(len(c)==1 for c in choices)
                assert all(tok.encode(text+alpha[i])==seq+c for i,c in zip(opts,choices))
                rows.append(([1015]+seq+[0]*(63-len(seq)),len(seq),
                             [c[0] for c in choices],(j+int(v==3))%4))
    return tuple(np.asarray(a,np.int32) for a in zip(*rows))


def read(p,x,at):
    ps,hs = [],[]
    for _,r,z,u in forward(p,x,mx.full((4,x.shape[1]),4)):
        ps.append((r[...,None]*mx.softmax(z,-1)).sum(-2))
        hs.append(u)
    rows = mx.arange(len(at))
    return (mx.concatenate(ps,1)[rows,at],
            mx.concatenate(hs,2).transpose(1,2,0,3)[rows,at])


def objective(p,x,at,y,weight):
    lp = mx.log(mx.maximum(read(p,x,at)[0],1e-30))
    nll = -mx.take_along_axis(lp,y[:,None],-1).mean()
    delta = lp[::4]-lp[3::4]
    ix = mx.arange(len(y)//4)
    gap = delta[ix,y[::4]]-delta[ix,y[3::4]]
    return nll+weight*mx.logaddexp(mx.zeros_like(gap),1.-gap).mean()


@mx.compile
def update(p,m,v,batch,weight,i):
    loss,g = mx.value_and_grad(objective)(p,batch[:,:64].T,batch[:,64],batch[:,65],weight)
    m = {k:.9*m[k]+.1*g[k] for k in g}
    v = {k:.999*v[k]+.001*g[k]**2 for k in g}
    lr = .001*mx.sqrt(1-.999**i)/(1-.9**i)
    p = {k:p[k]-lr*m[k]/(mx.sqrt(v[k])+1e-8) for k in g}
    return loss,p,m,v


def evaluate(name,p,test):
    x,t,opts,y = test
    f = mx.compile(lambda a,b:read(p,a,b))
    rows = [tuple(map(np.array,f(mx.array(x[i:i+32].T.copy()),mx.array(t[i:i+32],mx.int32))))
            for i in range(0,len(x),32)]
    prob,h = [np.concatenate(col) for col in zip(*rows)]
    np.testing.assert_allclose(prob.sum(1),1.,atol=2e-5)
    scores = np.take_along_axis(prob,opts,1)
    gold = opts[np.arange(len(y)),y]
    def hit(z,labels):
        return ((z.argmax(1)==labels)&((z==z.max(1,keepdims=True)).sum(1)==1)).reshape(4,128,4)
    good = hit(scores,y)
    full = hit(prob,gold)
    lp = np.log(np.maximum(prob,1e-30))
    odds = lp[:,None,:].reshape(-1,4,1024)
    ix = np.arange(len(gold)//4)
    margin = odds[ix,:,gold[::4]]-odds[ix,:,gold[3::4]]
    def movement(v):
        return np.sqrt(((h[::4]-h[v::4])**2).mean(-1)).reshape(4,128,4).mean(1)
    print(name,"items",good.sum((1,2)),"pairs",(good[:,:,0]&good[:,:,3]).sum(1),
          "groups",good.all(2).sum(1),"full vocab",full.sum((1,2)),"full groups",full.all(2).sum(1),
          "edit log-odds shift",(margin[:,0]-margin[:,3]).reshape(4,128).mean(1),
          "hidden RMS edit",movement(3),"irrelevant",movement(2),flush=True)


def main(data,out,sha,parent="r88full"):
    mx.set_cache_limit(48<<20)
    torch.set_num_threads(2)
    checks()
    ck = data/parent/"exits.npz"
    assert digest(ck)==sha and digest(ck.with_name("bpe.json"))=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    base = mx.load(str(ck))
    tok = restore(ck.with_name("bpe.json"))
    test = graphs(tok)
    fresh = transfer(tok)
    train = pair_data(tok,np.concatenate([test[0],fresh[0]]))
    a = mx.array(train[0])
    x,t,y = a[:,:64].T,a[:,64],a[:,65]
    pr,h = read(base,x,t)
    ref = predict(base,x)[mx.arange(len(t)),t]
    np.testing.assert_allclose(np.array(pr),np.array(ref),atol=2e-6)
    altered = mx.where(mx.arange(64)[:,None]>t[None,:],(x+79)%1015,x)
    for b,c in zip((pr,h),read(base,altered,t)):
        np.testing.assert_allclose(np.array(b),np.array(c),atol=2e-6)
    flipped = mx.arange(len(t))[::-1]
    np.testing.assert_allclose(np.array(pr[flipped]),np.array(read(base,x[:,flipped],t[flipped])[0]),atol=2e-6)
    lp = np.log(np.maximum(np.array(ref),1e-30))
    target = np.array(y)
    diff = lp[::4]-lp[3::4]
    delta = [row[a]-row[b] for row,a,b in zip(diff,target[::4],target[3::4])]
    for lam in (0.,.25):
        expect = -lp[np.arange(len(t)),target].mean()+lam*np.logaddexp(0.,1.-np.array(delta)).mean()
        np.testing.assert_allclose(objective(base,x,t,y,lam).item(),expect,atol=2e-5)
    print("PASS R88 disjoint graphs, suffix/pair order independence, full prediction and paired loss",flush=True)
    out.mkdir(exist_ok=False)
    evaluate("base",base,test)
    evaluate("base-transfer",base,fresh)
    for name,lam in (("nll",0.),("pair",.25)):
        p = dict(base)
        m = v = {k:mx.zeros_like(val) for k,val in p.items()}
        for i,b in enumerate(train,1):
            loss,p,m,v = update(p,m,v,mx.array(b),mx.array(lam),mx.array(float(i)))
            mx.eval(loss,p,m,v)
            assert np.isfinite(loss.item())
        path = out/(name+".npz")
        mx.savez(str(path),**p)
        restored = mx.load(str(path))
        assert all(mx.array_equal(p[k],restored[k]).item() for k in p)
        assert not mx.array_equal(base["E"],restored["E"]).item()
        evaluate(name,restored,test)
        evaluate(name+"-transfer",restored,fresh)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
