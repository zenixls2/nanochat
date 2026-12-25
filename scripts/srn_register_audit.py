"""Fixed R64 read semantics, register randomization and transport audit."""
from pathlib import Path
import sys
import mlx.core as mx
import numpy as np
from nanochat.srn_register import Register,FIELDS,_bank
from scripts.srn_climb import digest,documents,VAL
from scripts.srn_bpe import restore
from scripts.srn_register_train import checks
from scripts.srn_precision_train import evaluate


def main(data):
    mx.set_cache_limit(48<<20)
    checks()
    root = data/"r64climb"
    path,ck,tok = data/"climbmix_06542.parquet",root/"latest.npz",root/"bpe.json"
    assert digest(path)==VAL and digest(ck)=="9a51f4b42e9194e085f412c3bc9d1f71999bdc2cf6c1ca06e2111f4c04072f39"
    assert digest(tok)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    texts,total = [],0
    for text in documents(path):
        texts.append(text)
        total += len(text)
        if total>=300000:
            break
    tokenizer = restore(tok)
    raw = "\n".join(texts)
    y = np.array(tokenizer.encode(raw)[:103680],np.int32).reshape(-1,64)
    assert len(tokenizer.decode(y.flatten().tolist()).encode())==262007
    m = Register()
    with np.load(ck,allow_pickle=False) as f:
        assert f["step"]==48397
        for name in FIELDS:
            setattr(m,name,mx.array(f[name]))
    assert abs(evaluate(m,y)-3.1772754184722616)<1e-6
    # Repeated FP32 convex blends are not exactly row stochastic. Measure
    # the raw drift first, then project all categorical rows before TV.
    for name in FIELDS[:5]:
        p = getattr(m,name)
        err = float(np.abs(np.asarray(p,dtype=float).sum(-1)-1).max())
        print("raw drift",name,err)
        assert err<1e-5 and np.asarray(p).min()>0
        setattr(m,name,p/p.sum(-1,keepdims=True))
    print("normalized BPB",evaluate(m,y))
    a,value,q,key = m.a,m.value,m.query,m.key
    bank = np.asarray(_bank(a,value,q),dtype=float)
    t = np.einsum("vk,kij->vij",np.array(key),bank)
    np.testing.assert_allclose(t.sum(-1),1.,atol=1e-6)
    # Every write keeps its total probability at each source, but maps
    # its destination to a cyclically shifted register. All other rows
    # and action probabilities are identical on the same source state.
    for shift in range(1,m.r):
        perm = np.roll(np.eye(m.r),shift,axis=1)
        change = np.einsum("sk,kr,si->ksir",np.asarray(q[...,2]).reshape(-1,m.r),
                           perm-np.eye(m.r),np.repeat(np.eye(m.n),m.r,axis=0)).reshape(bank.shape)
        changed = bank+change
        assert changed.min()>-1e-6
        np.testing.assert_allclose(changed.sum(-1),1.,atol=1e-6)
        # Relabel the key's write destination, undo relabeling in Q.
        m.key = mx.array(np.roll(np.array(key),shift,axis=1))
        m.query = mx.array(np.roll(np.array(q),shift,axis=2))
        np.testing.assert_allclose(np.roll(np.asarray(_bank(a,value,m.query)),-shift,axis=0),
                                   changed,atol=2e-7)
        print("shift",shift,"BPB",evaluate(m,y),flush=True)
    m.key,m.query = key,q
    # Raw T_v, not the observation-conditioned filter Jacobian.
    delta = []
    for v in np.unique(y):
        mat = t[v]
        delta.append(.5*np.abs(mat[:,None]-mat[None,:]).sum(-1).max())
    print("observed types",len(delta),"transport TV min/median/max",np.quantile(delta,[0,.5,1]))
    # Bound histories merge only in the unobserved joint model. Compare
    # two opposite register states before any symbol, holding site fixed.
    u = np.zeros((1,m.n,m.r),np.float32)
    u[:,:,0] = np.array(m.pi).reshape(m.n,m.r).sum(-1)
    s = m.future()
    b = m.future()
    s.w = mx.array(u.reshape(1,-1))
    b.w = mx.array(np.roll(u,1,axis=2).reshape(1,-1))
    for k in range(65):
        if k in (0,1,2,4,8,16,32,64):
            tv = lambda x,y: .5*float(np.abs(np.asarray(x,dtype=float)-np.asarray(y,dtype=float)).sum())
            print("skips",k,"state TV",tv(s.w,b.w),"forecast TV",tv(s.next(),b.next()))
        if k<64:
            s.skip()
            b.skip()


if __name__=="__main__":
    main(Path(sys.argv[1]))
