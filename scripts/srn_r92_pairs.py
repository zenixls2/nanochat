"""R92 ordered four-step derivative and counterfactual memory edits."""
import sys
from pathlib import Path
import numpy as np
import mlx.core as mx
from nanochat.srn_exits import norm,reads,rotate,update
from scripts.srn_r92 import verify,forward,compare,predict
from scripts.srn_r88_pairs import main as tune,digest,graphs,restore


def jac(p,x):
    trace = []
    list(forward(p,x,mx.full((4,1),4),trace=trace))
    result = []
    for start in range(0,16,4):
        h,_,_,_,_,_,m,_ = trace[start]
        unit = mx.sqrt(mx.mean(h[:,-1:]**2)+1e-5)
        def fn(d):
            row = h[:,-1:]+unit*d[:,None,:32]
            mem = m[:,-1:]+d[:,None,32:]
            out = []
            for i,(_,after,_,kv,anchor,lag,_,end) in enumerate(trace[start:start+4]):
                z = norm(row)
                s = .25*(mem-p["centers"][i])
                proj = z@p["memory2"]
                qk = proj[...,:16]+s@p["radius_qk"]
                if i==0:
                    last = mx.concatenate([qk[...,8:],proj[...,16:]],-1)
                bank = anchor if i else kv
                past = mx.broadcast_to(bank[:,:-1],(len(d),bank.shape[1]-1,40))
                a = reads(qk[...,:8],mx.concatenate([past,last],1),lag[-1:],
                          p["position2"],p["short"])[:,:1]@p["read2"]
                f = mx.concatenate([z,norm(a),s],-1)
                v,b = mx.split((f@p["write"])*(68**-.5),2,-1)
                w = v*mx.sigmoid(b)
                if "novelty" in p:
                    gains = 2*mx.sigmoid((f@p["novelty"])*(68**-.5))
                    b = mem*(mem*w).sum(-1,keepdims=True)/((mem*mem).sum(-1,keepdims=True)+1e-5)
                    w = gains[...,1:]*w+(gains[...,:1]-gains[...,1:])*b
                mem = mem+w
                step = mx.sigmoid(p["damping"]) if i else 1.
                row = rotate(row,p["turn"])+step*(update(p,"2",row,z,a,i+1)-row)
                out.append(mx.concatenate([(row-after[:,-1:])/unit,mem-end[:,-1:]],-1)[:,0])
            return mx.stack(out)
        compare(fn(mx.zeros((1,36))),mx.zeros((4,1,36)),1e-3,0)
        def derive(e):
            d = mx.eye(36)*e
            return np.array((fn(d)-fn(-d))/(2*e))
        J = derive(.002)
        err = np.linalg.norm(J-derive(.004),axis=(1,2))/np.linalg.norm(J,axis=(1,2))
        assert np.max(err)<.06,err
        sv = np.linalg.svd(J,compute_uv=False)
        result.append(np.stack([sv[:,-1],np.median(sv,axis=1),sv[:,0],err],1))
    return result


def run(data,out,sha,parent="r92full",check=verify):
    mx.set_cache_limit(48<<20)
    check()
    root = data/parent
    assert digest(root/"exits.npz")==sha
    assert digest(root/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    p = mx.load(str(root/"exits.npz"))
    inputs = np.random.default_rng(8900).integers(1015,size=(64,8),dtype=np.int32)
    inputs[0] = 1015
    js = [jac(p,mx.array(inputs[:,i:i+1])) for i in range(8)]
    print("cumulative 36D min/median/max, relative FD change",np.median(js,axis=(0,1)),flush=True)
    x,t,_,_ = graphs(restore(root/"bpe.json"))
    def extract(ids,at):
        trace = []
        rows = list(forward(p,ids,mx.full((4,len(at)),4),trace=trace))
        ix = mx.arange(len(at)),at
        u = mx.concatenate([r[3] for r in rows],2).transpose(1,2,0,3)[ix]
        mem = mx.stack([mx.concatenate([r[-1] for r in trace[i::4]],1) for i in range(4)],2)
        prob = mx.concatenate([(m[...,None]*mx.softmax(z,-1)).sum(-2) for _,m,z,_ in rows],1)
        return u,.25*(mem[ix]-p["centers"][1:]),prob[ix]
    parts = []
    for j in range(0,len(x),32):
        ids,at = mx.array(x[j:j+32].T.copy()),mx.array(t[j:j+32],mx.int32)
        res = extract(ids,at)
        if not j:
            compare(res[2],predict(p,ids)[mx.arange(32),at],3e-6,0)
            alt = mx.where(mx.arange(64)[:,None]>at[None,:],(ids+61)%1015,ids)
            for a,b in zip(res,extract(alt,at)):
                compare(a,b,2e-5,1e-5)
        parts.append(tuple(map(np.array,res[:2])))
    for tag,col in zip(("direction","memory"),zip(*parts)):
        v = np.concatenate(col)
        if tag=="memory":
            print("memory centered singular values",
                  np.linalg.svd((v-v.mean(0)).transpose(1,0,2),compute_uv=False))
        for edit in (2,3):
            print(tag,"irrelevant" if edit==2 else "swap",
                  np.sqrt(((v[::4]-v[edit::4])**2).mean(-1)).reshape(4,128,4).mean(1),flush=True)
    mx.clear_cache()
    tune(data,out,sha,parent)


if __name__=="__main__":
    if len(sys.argv)==5:
        from scripts.srn_r93 import verify as check93
        run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4],check93)
    else:
        run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
