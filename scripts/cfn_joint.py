"""Train only on independent examples. Never pass a task switch to the model."""
from pathlib import Path
import sys
import numpy as np
import mlx.core as mx
import torch
from scripts.cfn_r104 import check,compare,shifted,initial
from scripts.srn_r93_control import blocks,digest
from scripts.srn_r87 import graphs,restore
from scripts.srn_r88_pairs import pair_data,transfer
from scripts.srn_r102_audit import evaluate,validation,outcomes
from nanochat.cfn_wide import predict,heads,adam_update,_observed,switch


def key(tok,row,t):
    text=tok.decode(row[1:1+t].tolist())
    edges,_,source,*rest=text.split()
    k=rest[-2]
    return tuple(sorted(edges[:-1].split(";"))),source.rstrip(","),int(k)


def independent(tok,held,steps):
    forbidden={key(tok,row,t) for ids,at,_,_ in held for row,t in zip(ids,at)}
    # Only use prompt metadata for exclusions. No evaluation targets enter training.
    candidates=pair_data(tok,np.empty((0,64),np.int32),steps+32)
    clean=[]
    for batch in candidates:
        if any(key(tok,row,row[64]) in forbidden for row in batch):
            continue
        for row in batch:
            ids=row[1:1+row[64]].tolist()
            assert tok.encode(tok.decode(ids)+tok.decode([int(row[65])]))==ids+[int(row[65])]
        clean.append(batch)
        if len(clean)==steps:
            break
    assert len(clean)==steps
    print("PASS independent labeled graph keys and token boundaries",len(clean)*32,flush=True)
    return np.stack(clean)


def objective(p,x,y,at):
    ab,z=heads(p,x)
    ll=_observed(z,y.T)[0]
    r=switch(mx.concatenate([ab,ll],-1))[0]
    lp=mx.logaddexp(mx.log(1-r)+ll[...,0],mx.log(r)+ll[...,1])
    # Inputs before and at the graph query are shifted exactly as for text.
    # Only score the final, unobserved symbol in the second half.
    return -lp[:16].mean()-.2*lp[16:][mx.arange(16),at].mean()


def mix(x,y,rows):
    ids=rows[:,:64]
    at,ans=rows[:,64],rows[:,65]
    targets=mx.concatenate([ids[:,1:],mx.zeros_like(ids[:,:1])],1)
    targets=mx.where(mx.arange(64)[None,:]==at[:,None],ans[:,None],targets)
    return mx.concatenate([x[:,:16],ids.T],1),mx.concatenate([y[:,:16],targets.T],1),at,ans


@mx.compile
def update(p,m,v,x,y,rows,i):
    l,g=mx.value_and_grad(objective)(p,*mix(x,y,rows)[:3])
    lr=.00006+.00034*(1-i/3072)
    return l,*adam_update(p,m,v,g,lr,1-.9**i,1-.999**i)


def verify(p,x,y,rows):
    fixture=np.eye(10)[[7,1,7,7]]
    fixture[2,4]=1
    fixture[3,4]=2
    full,choice=outcomes(fixture,np.tile([5,7],(4,1)),np.ones(4,int))
    assert full.tolist()==[True,False,False,False] and choice.tolist()==[True,False,True,True]
    a,b,t,ans=mix(x,y,rows)
    pr=predict(p,a)
    gold=pr[16:][mx.arange(16),t,ans]
    ref=-mx.log(mx.take_along_axis(pr[:16],y[:,:16].T[...,None],-1)).mean()-.2*mx.log(gold).mean()
    compare(ref,objective(p,a,b,t),2e-5,0)
    alt=mx.where(mx.arange(64)[:,None]>t[None,:],(a[:,16:]+83)%1015,a[:,16:])
    compare(predict(p,alt)[mx.arange(16),t],pr[16:][mx.arange(16),t],1e-5,1e-4)
    # The graph answer must not affect any scored prior.
    altered=mx.where(mx.arange(64)[:,None]>=t[None,:],(b[:,16:]+13)%1015,b[:,16:])
    ab,z=heads(p,a[:,16:])
    def prior(ids):
        return switch(mx.concatenate([ab,_observed(z,ids.T)[0]],-1))[0][mx.arange(16),t]
    compare(prior(altered),prior(b[:,16:]),1e-7,0)
    print("PASS same input-only prediction, shifted CE and label intervention",flush=True)


def cropped(p,tok,fixture,name):
    ids,at,opts,gold=fixture
    assert ids.shape==(2048,64)
    values=np.empty((len(ids),1024),np.float32)
    get=mx.compile(lambda x:predict(p,x)[:,-1])
    for t in np.unique(at):
        ix=np.flatnonzero(at==t)
        for j in range(0,len(ix),32):
            batch=ix[j:j+32]
            values[batch]=np.asarray(get(mx.array(ids[batch,:1+t].T)))
    assert np.isfinite(values).all()
    np.testing.assert_allclose(values.sum(1),1,atol=6e-6)
    good=outcomes(values,opts,gold)[0].reshape(4,128,4)
    strict=good.all(2)
    print(name,"cropped unrestricted",good.sum(),"strict",strict.sum(),
          "items by hop",good.sum((1,2)),"groups by hop",strict.sum(1),flush=True)
    if name=="R87" and strict.any():
        i=int(np.flatnonzero(strict)[0])
        print("unrestricted group (zero based)",i,"hop",1+i//128)
        for j in range(i*4,i*4+4):
            prefix=ids[j,:1+at[j]]
            dist=np.asarray(predict(p,mx.array(prefix[:,None]))[0,-1])
            target=opts[j,gold[j]]
            assert dist.argmax()==target and (dist==dist.max()).sum()==1
            print(tok.decode(prefix[1:].tolist()),"predicted",tok.decode([int(dist.argmax())]),
                  "gold",tok.decode([int(target)]),"p",dist.max(),flush=True)


def main(data,out,pin):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    check()
    root=data/"r104full"
    assert digest(root/"exits.npz")==pin
    assert digest(root/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    cache=data/"r93control/train.u16"
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    p=mx.load(str(root/"exits.npz"))
    assert {k:a.shape for k,a in p.items()}=={k:a.shape for k,a in initial().items()}
    tok=restore(root/"bpe.json")
    test,fresh=graphs(tok),transfer(tok)
    examples=independent(tok,(test,fresh),1536).reshape(3072,16,66)
    m={k:mx.zeros_like(a) for k,a in p.items()}
    v=m.copy()
    pending=[]
    for i,(x,_,y) in enumerate(blocks(cache,4096,7168,torch.Generator().manual_seed(104)),1):
        rows=mx.array(examples[i-1])
        if i==1:
            verify(p,x,y,rows)
        l,p,m,v=update(p,m,v,x,y,rows,mx.array(i,mx.float32))
        mx.async_eval(l,p,m,v)
        pending.append(l)
        if len(pending)>4:
            assert np.isfinite(pending.pop(0).item())
        if i%512==0:
            assert np.isfinite(l.item())
            print(i,"mixed loss",l.item(),flush=True)
    assert i==3072
    assert all(np.isfinite(loss.item()) for loss in pending)
    out.mkdir(exist_ok=False)
    path=out/"joint.npz"
    mx.savez(str(path),**p)
    frozen=mx.load(str(path))
    assert p.keys()==frozen.keys() and all(mx.array_equal(frozen[k],v).item() for k,v in p.items())
    print("joint SHA",digest(path),flush=True)
    val,_=validation(data)
    evaluate("R104 joint",lambda x:predict(frozen,x),val,test)
    cropped(frozen,tok,test,"R87")
    cropped(frozen,tok,fresh,"transfer")


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
