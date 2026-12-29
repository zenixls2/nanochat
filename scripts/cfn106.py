"""Fixed R104 joint checkpoint. Compress before loading any evaluation examples."""
import sys
from pathlib import Path
import numpy as np
import mlx.core as mx
import torch
from nanochat.cfn_pack import pack, restore
from scripts.cfn_r104 import check,initial,predict,compare
from scripts.cfn_joint import digest,graphs,transfer,restore as tokenizer
from scripts.cfn105_eval import paired,prompts,COMMON
from scripts.srn_r102_audit import evaluate,validation,outcomes


def generate(p,tok):
    rows=[[1015]+tok.encode(q) for q in (*prompts,*COMMON)]
    start=list(map(len,rows))
    assert max(start)+24<=64
    for _ in range(24):
        x=mx.array([s+[0]*(64-len(s)) for s in rows]).T
        pr=predict(p,x)[mx.arange(len(rows)),mx.array([len(s)-1 for s in rows])]
        for s,v in zip(rows,pr.argmax(-1).tolist()):
            s.append(v)
    for s,n in zip(rows,start):
        assert predict(p,mx.array(s[:-1])[:,None],"scan")[0,n-1:].argmax(-1).tolist()==s[n:]
    return np.array([s[n:] for s,n in zip(rows,start)])


def cropped(p,fixture):
    ids,at,opts,gold=fixture
    dist=np.empty((len(ids),1024),np.float32)
    for t in np.unique(at):
        indices=np.flatnonzero(at==t)
        for j in range(0,len(indices),32):
            ix=indices[j:j+32]
            dist[ix]=np.asarray(predict(p,mx.array(ids[ix,:1+t].T))[:,-1])
    np.testing.assert_allclose(dist.sum(1),1,atol=6e-6)
    good=outcomes(dist,opts,gold)[0].reshape(-1,4)
    return dist.argmax(1),good


def main(data,out,width):
    torch.set_num_threads(2)
    mx.set_cache_limit(48<<20)
    check()
    source=data/"r104joint/joint.npz"
    assert digest(source)=="79ee3a813746af223c76c075c60c40e4ec8d57b7660486c812c1f812ee87e3db"
    template=initial()
    shapes={k:a.shape for k,a in template.items()}
    with np.load(source,allow_pickle=False) as f:
        orig=dict(f)
    assert {k:a.shape for k,a in orig.items()}==shapes
    assert all(a.dtype==np.float32 for a in orig.values())
    out.mkdir(exist_ok=True)
    path=out/"joint.cfn"
    payload=pack(orig,width)
    if path.exists():
        assert path.read_bytes()==payload
    else:
        path.write_bytes(payload)
    decoded=restore(path,shapes)
    changed=sum(np.count_nonzero(v.view("I")!=decoded[k].view("I")) for k,v in orig.items())
    assert (changed==0)==(width==32)
    print("width",width,"source",source.stat().st_size,"stored",len(payload),
          "bits/weight",8*len(payload)/539344,"changed",changed,"SHA",digest(path),flush=True)
    p={k:mx.array(v) for k,v in decoded.items()}
    ref=mx.load(str(source))
    x=mx.array(np.random.default_rng(106).integers(0,1015,(64,3),dtype="i"))
    pr=predict(p,x)
    compare(pr,predict(p,x,"scan"),2e-5,1e-4)
    assert mx.max(mx.abs(pr-predict(template,x))).item()>1e-4
    if width==32:
        assert mx.array_equal(pr,predict(ref,x)).item()
    fixture=np.eye(10)[[7,1,7,7]]
    fixture[2,4],fixture[3,4]=1,2
    assert outcomes(fixture,np.tile([5,7],(4,1)),np.ones(4,int))[0].tolist()==[True,False,False,False]
    print("PASS restored weights, scan, fresh intervention, unique unrestricted scoring",flush=True)
    bpe=data/"r104full/bpe.json"
    assert digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    tok=tokenizer(bpe)
    val,lengths=validation(data)
    test=graphs(tok)
    bits=evaluate(out.name,lambda x:predict(p,x),val,test)
    paired(data,val,lengths,bits,True)
    for name,examples in (("R87",test),("transfer",transfer(tok))):
        before,base=cropped(ref,examples)
        after,good=cropped(p,examples)
        print(name,"hits",good.sum(),"groups",np.flatnonzero(good.all(1)),
              "changed",np.sum(before!=after),"lost",np.sum(base&~good),"gained",np.sum(good&~base),flush=True)
        if width==32:
            assert np.array_equal(before,after) and np.array_equal(base,good)
    old,new=generate(ref,tok),generate(p,tok)
    print("identical greedy",np.sum((old==new).all(1)),"of",len(new),"France",repr(tok.decode(new[0].tolist())))
    if width==32:
        assert np.array_equal(old,new)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
