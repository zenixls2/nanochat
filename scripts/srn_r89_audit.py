"""Local derivatives and held-out evidence sensitivity; no training or solver."""
import sys
from pathlib import Path
import mlx.core as mx
import numpy as np
from scripts.srn_r89 import verify,forward,predict,compare
from scripts.srn_r87 import digest,restore,graphs
from nanochat.srn_lastkv_fast import norm,reads,update
from nanochat.srn_paths import transport
from nanochat.srn_exits import radius


def local(p,last,h,kv,anchor,lag,i):
    # Recompute only the last token in a chunk. Earlier tokens, anchor
    # and all past chunks are conditionally fixed by causality.
    h = mx.concatenate([mx.broadcast_to(h[:,:-1],(len(last),15,32)),last],1)
    z = norm(h)
    qkv = z@p["memory2"]
    if "radius_qk" in p:
        qkv = mx.concatenate([qkv[...,:16]+radius(h)*p["radius_qk"],qkv[...,16:]],-1)
    q = qkv[...,:8]
    history = mx.broadcast_to(kv[:,:-16],(len(h),kv.shape[1]-16,40))
    dynamic = mx.concatenate([history,qkv[...,8:]],1)
    if i>1 and "radius_qk" in p:
        a = reads(q,mx.broadcast_to(anchor,dynamic.shape),lag,p["position2"],p["short"])
    elif i>1 and anchor is not None:
        both = reads(mx.concatenate([q,q],0),
                     mx.concatenate([dynamic,mx.broadcast_to(anchor,dynamic.shape)],0),
                     lag,p["position2"],p["short"])
        a,fixed = mx.split(both,2,0)
        a = a+mx.sigmoid(p["persistent"])*(fixed-a)
    else:
        a = reads(q,dynamic,lag,p["position2"],p["short"])
    att = (a@p["read2"])[:,:16]
    after = update(p,"2",h,z,att,i)
    if i>1 and anchor is not None:
        after = h+mx.sigmoid(p["damping"])*(after-h)
    return after[:,-1:]


def jac(p,x):
    trace = []
    list(forward(p,x,mx.full((4,1),4),trace=trace))
    values = []
    for j,(h,after,q,kv,anchor,lag) in enumerate(trace):
        a = h[:,-1:]
        fn = lambda u:local(p,u,h,kv,anchor,lag,1+j%4)
        compare(fn(a),after[:,-1:],2e-4,1e-5)
        basis = mx.eye(32)[:,None,:]
        eps = .002*float(mx.sqrt(mx.mean(a*a)).item())
        def derive(step):
            return np.array((fn(a+step*basis)-fn(a-step*basis))[:,0]/(2*step))
        J = derive(eps)
        assert np.linalg.norm(J-derive(2*eps))<.03*np.linalg.norm(J)
        sv = np.linalg.svd(J,compute_uv=False)
        values.append([sv[-1],np.median(sv),sv[0]])
    return np.array(values).reshape(4,4,3)


def responses(p,x,t):
    trace = []
    ps,exits = [],[]
    for pos,m,z,u in forward(p,x,mx.full((4,len(t)),4),trace=trace):
        ps.append((m[...,None]*mx.softmax(z,-1)).sum(-2))
        # Native two-branch single-round read, D4 committed history.
        ids = x[pos:pos+16]
        diffs = []
        for i,(h,after,q,kv,anchor,lag) in enumerate(trace[-4:]):
            a = reads(q,kv,lag,p["position2"],p["short"])
            if i and anchor is not None:
                a += mx.sigmoid(p["persistent"])*(reads(q,anchor,lag,p["position2"],p["short"])-a)
            long,short = mx.split(a@p["read2"],2,1)
            diffs.append(norm(after+short-long))
        reps = mx.stack([mx.stack(diffs)@p["out"],u@p["other"]],-2)
        logit = reps@p["E"].T+p["gate"][ids.T%16][...,None,:]
        exits.append((transport(p,u)[...,None]*mx.softmax(logit,-1)).sum(-2))
    raw = mx.stack([mx.concatenate([row[1] for row in trace[i::4]],1) for i in range(4)],2)
    ix = mx.arange(len(t)),t
    return (raw[ix],norm(raw[ix]),mx.concatenate(ps,1)[ix],
            mx.concatenate(exits,2).transpose(1,2,0,3)[ix])


def audit(p,test):
    x,t,opts,gold = test
    def f(a,b):
        return responses(p,a,b)
    rows = []
    for i in range(0,len(x),16):
        a,b = mx.array(x[i:i+16].T.copy()),mx.array(t[i:i+16],mx.int32)
        outputs = f(a,b)
        if i==0:
            compare(outputs[2],predict(p,a)[mx.arange(16),b],3e-6,0)
            changed = mx.where(mx.arange(64)[:,None]>b[None,:],(a+77)%1015,a)
            for v,w in zip(outputs,f(changed,b)):
                compare(v,w,2e-5,1e-5)
        rows.append(tuple(map(np.array,outputs)))
    h,u,pr,depth = (np.concatenate(col) for col in zip(*rows))
    np.testing.assert_allclose(depth.sum(-1),1.,atol=2e-5)
    for tag,r in (("raw",h),("normalized",u)):
        print(tag,"edit RMS by hop and depth",
              np.sqrt(((r[::4]-r[3::4])**2).mean(-1)).reshape(4,128,4).mean(1))
    prob = np.concatenate([depth,pr[:,None]],1)
    scores = np.take_along_axis(prob,opts[:,None],2)
    hit = ((scores.argmax(2)==gold[:,None])&((scores==scores.max(-1,keepdims=True)).sum(-1)==1))
    print("rounds 1-4 and fusion hits",hit.sum(0),"groups",hit.reshape(-1,4,5).all(1).sum(0),flush=True)
    # Post-hoc stopping simulation with the same D4 previous-chunk state.
    tv = .5*np.abs(np.diff(depth,axis=1)).sum(2)
    for threshold in (.01,.05):
        stop = 1+np.where(tv<threshold,np.arange(3),2).min(1)
        selected = hit[np.arange(len(stop)),stop]
        print("TV",threshold,"depth",(stop+1).mean(),"hits",selected.sum(),
              "groups",selected.reshape(-1,4).all(1).sum(),flush=True)


def main(data,sha):
    mx.set_cache_limit(32<<20)
    verify()
    bpe = data/"r89full"/"bpe.json"
    assert digest(bpe)=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    test = graphs(restore(bpe))
    rng = np.random.default_rng(8900)
    inputs = rng.integers(1015,size=(64,8),dtype=np.int32)
    inputs[0] = 1015
    for name,expected in (("r88full","2371bf03ac9a343b579fbecee18a827e006c06208ff90fee0492e14b8e1502ee"),
                          ("r89full",sha)):
        path = data/name/"exits.npz"
        assert digest(path)==expected
        p = mx.load(str(path))
        values = [jac(p,mx.array(inputs[:,i:i+1])) for i in range(8)]
        print(name,"conditional J median min,median,max",np.median(values,axis=(0,1)),flush=True)
        audit(p,test)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
