"""R91 joint conditional Jacobian, graph sensitivity and matched supervision."""
import sys
from pathlib import Path
import numpy as np
import mlx.core as mx
from scripts.srn_r91 import verify,forward,compare,norm,predict,rotate
from scripts.srn_r88_pairs import main as tune,digest,graphs,restore
from nanochat.srn_lastkv_fast import reads,update


def jac(p,x):
    trace = []
    list(forward(p,x,mx.full((4,1),4),trace=trace))
    values = []
    for j,(h,after,_,kv,anchor,lag,L,end) in enumerate(trace):
        i = j%4
        a = h[:,-1:]
        scale = mx.sqrt(mx.mean(a*a)+1e-5)
        def fn(delta):
            row = a+scale*delta[:,:32,None].transpose(0,2,1)
            ell = L[:,-1:]+delta[:,None,32:]
            z = norm(row)
            proj = z@p["memory2"]
            qk = proj[...,:16]+.25*(ell-p["centers"][i])*p["radius_qk"]
            bank = mx.broadcast_to(anchor,(len(delta),anchor.shape[1],40))
            if not i:
                past = mx.broadcast_to(kv[:,:-1],(len(delta),kv.shape[1]-1,40))
                bank = mx.concatenate([past,mx.concatenate([qk[...,8:],proj[...,16:]],-1)],1)
            att = reads(qk[...,:8],bank,lag[-1:],p["position2"],p["short"])[:,:1]@p["read2"]
            step = mx.sigmoid(p["damping"]) if i else 1.
            out = rotate(row,p["turn"])+step*(update(p,"2",row,z,att,i+1)-row)
            mem = ell+(z@p["innovation"])*(32**-.5)
            return mx.concatenate([(out-after[:,-1:])/scale,mem-end[:,-1:]],-1)[:,0]
        compare(fn(mx.zeros((1,33))),mx.zeros((1,33)),2e-4,0)
        def derive(e):
            d = mx.eye(33)*e
            return np.array((fn(d)-fn(-d))/(2*e))
        J = derive(.002)
        assert np.linalg.norm(J-derive(.004))<.03*np.linalg.norm(J)
        sv = np.linalg.svd(J,compute_uv=False)
        values.append([sv[-1],np.median(sv),sv[0],J[-1,-1]])
    return np.array(values).reshape(4,4,4)


def run(data,out,sha):
    mx.set_cache_limit(48<<20)
    verify()
    root = data/"r91full"
    assert digest(root/"exits.npz")==sha
    assert digest(root/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    p = mx.load(str(root/"exits.npz"))
    inputs = np.random.default_rng(8900).integers(1015,size=(64,8),dtype=np.int32)
    inputs[0] = 1015
    js = [jac(p,mx.array(inputs[:,i:i+1])) for i in range(8)]
    print("joint J scaled min/median/max and direct scalar",np.median(js,axis=(0,1)),flush=True)
    x,t,_,_ = graphs(restore(root/"bpe.json"))
    def extract(ids,at):
        trace = []
        rows = list(forward(p,ids,mx.full((4,len(at)),4),trace=trace))
        ix = mx.arange(len(at)),at
        u = mx.concatenate([r[3] for r in rows],2).transpose(1,2,0,3)[ix]
        mem = mx.stack([mx.concatenate([r[-1] for r in trace[i::4]],1) for i in range(4)],2)
        prob = mx.concatenate([(m[...,None]*mx.softmax(z,-1)).sum(-2) for _,m,z,_ in rows],1)
        return u,.25*(mem[ix]-p["centers"][1:,None]),prob[ix]
    parts = []
    for j in range(0,len(x),32):
        ids,at = mx.array(x[j:j+32].T.copy()),mx.array(t[j:j+32],mx.int32)
        res = extract(ids,at)
        if not j:
            compare(res[2],predict(p,ids)[mx.arange(32),at],3e-6,0)
            changed = mx.where(mx.arange(64)[:,None]>at[None,:],(ids+61)%1015,ids)
            for a,b in zip(res,extract(changed,at)):
                compare(a,b,2e-5,1e-5)
        parts.append(tuple(map(np.array,res[:2])))
    for tag,col in zip(("direction","scalar"),zip(*parts)):
        v = np.concatenate(col)
        if tag=="scalar":
            print("query scalar mean/sd",v.mean(0).ravel(),v.std(0).ravel())
        for edit in (2,3):
            print(tag,"irrelevant" if edit==2 else "swap",
                  np.sqrt(((v[::4]-v[edit::4])**2).mean(-1)).reshape(4,128,4).mean(1),flush=True)
    mx.clear_cache()
    tune(data,out,sha,"r91full")


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
