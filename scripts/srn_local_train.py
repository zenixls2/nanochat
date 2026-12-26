"""R70 paired pilot / one selected full arm. Fixed R59 readout for all arms."""
import sys,time,json,hashlib
from pathlib import Path
import torch
import numpy as np
import mlx.core as mx
from nanochat.srn_local import ARMS,Local,Row,Residual
from scripts.srn_geometric_train import score, pair, prepare, digest
from scripts.srn_r69_checks import verify
from nanochat.srn_row import mark
from scripts.srn_adaptive import run


def common(net):
    m = Local("deep")
    m.load_state_dict(net.state_dict())
    return m


def check():
    verify(mark)
    y = torch.tensor([[1,7,3,8,1],[8,2,8,1,9]])
    x,_ = pair(y,1015)
    for arm in ARMS:
        m = Local(arm)
        m.accept.copy_(torch.linspace(.2,.8,m.accept.numel()).reshape_as(m.accept))
        p = m.predict(x)
        changed = x.clone()
        changed[:,3:] = 41
        torch.testing.assert_close(m.predict(changed)[:,:3],p[:,:3])
        stats = m.expected(y,depth_loss=True)
        torch.testing.assert_close(stats[-1],-p.gather(2,y[...,None]).log().mean())
        for i,j in ((3,5),(4,6),(10,11)):
            torch.testing.assert_close(stats[i].sum(1),stats[j].sum(1))
        if m.level>=3:
            for d in range(17):
                m.forced = d
                pred = run(m,x,d)[0] if d else None
                loss = m.expected(y,depth_loss=True)[-1]
                if d:
                    torch.testing.assert_close(loss,-pred.gather(2,y[...,None]).log().mean())
                if d==16:
                    torch.testing.assert_close(p,pred)
            before = [w.clone() for w in (m.query,m.value,m.key,m.accept)]
            m.learn(y,0,0)
            for old,new in zip(before,(m.query,m.value,m.key,m.accept),strict=True):
                assert torch.equal(old,new)
        elif arm=="control":
            ref = Row("batch")
            ref.load_state_dict(m.state_dict())
            ref.learn(y,0)
            m.learn(y,0)
            torch.testing.assert_close(m.state_dict(),ref.state_dict())
        v,s = m.value[44].clone(),m.accept[44].clone()
        m.learn(y,1,8)
        if m.level:
            assert torch.equal(v,m.value[44]) and torch.equal(s,m.accept[44])
        assert (p-m.predict(x)).abs().max()>1e-7
        clone = Local(arm)
        clone.load_state_dict(m.state_dict())
        torch.testing.assert_close(clone.predict(x),m.predict(x))
    a,b = Local("scale"),Local("local")
    for net in (a,b):
        net.learn(y,0,8)
    torch.testing.assert_close(a.predict(x),b.predict(x))
    print("PASS R69 control, no history, forced depths, zeros, causal, likelihood, reload",flush=True)


def baseline(val):
    ref = Residual(1024,16,5,64,1015,tilt=True)
    weights = ref.state_dict()
    assert sum(t.numel() for t in weights.values())==122720
    sha = hashlib.sha256()
    for k,w in sorted(weights.items()):
        sha.update(k.encode()+w.numpy().tobytes())
    for arm in ARMS:
        m = Local(arm)
        state = m.state_dict()
        assert state.pop("history").count_nonzero()==0
        assert state.keys()==weights.keys() and all(torch.equal(w,state[k]) for k,w in weights.items())
    # Exact weight identity implies one common score, irrespective of native depth.
    anchor = score(common(m),val)["bpb"]
    assert abs(anchor-3.9834580060090694)<2e-6
    print("PASS step 0, all arms identical",sha.hexdigest(),"R59 fixed16",anchor,flush=True)
    for arm in ("control","single","deep"):
        print("native step 0",arm,score(Local(arm),val)["bpb"],flush=True)
    return weights


@torch.no_grad()
def main(data,out):
    torch.set_num_threads(4)
    mx.set_cache_limit(64<<20)
    check()
    if out.name=="r70check":
        return
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert val.numel()==103680 and int(lens[val].sum())==262007 and bos==1015
    assert cache.stat().st_size//4096==48397
    weights = baseline(val)
    pilot = out.name=="r70pilot"
    steps = 512 if pilot else 48397
    depths = torch.randint(17,(48397,),generator=torch.Generator().manual_seed(58))
    for arm in (ARMS if pilot else [out.name.removeprefix("r70full")]):
        m = Local(arm)
        assert all(torch.equal(w,m.state_dict()[k]) for k,w in weights.items())
        elapsed = 0.
        with cache.open("rb") as f:
            for i in range(1,steps+1):
                y = torch.from_numpy(np.fromfile(f,dtype="<u2",count=2048).astype("int64")).view(32,64)
                assert y.max()<bos
                start = time.monotonic()
                change = m.learn(y,i-1,int(depths[i-1]),i in (1,128,512,1024,steps))
                elapsed += time.monotonic()-start
                if change:
                    print("logRMS",arm,i,change,flush=True)
                if i==steps or i in (256,1024) or i%8192==0:
                    fixed = score(common(m),val,i==steps)
                    native = score(m,val)["bpb"] if m.level<3 else fixed["bpb"]
                    line = dict(arm=arm,step=i,train_s=elapsed,native=native,**fixed)
                    print(line,flush=True)
                    with (out/"curve.jsonl").open("a") as log:
                        print(json.dumps(line),file=log)
                    torch.save(m.state_dict(),out/f"{arm}.pt")
        clone = Local(arm)
        clone.load_state_dict(torch.load(out/f"{arm}.pt",weights_only=True))
        assert abs(score(clone,val)["bpb"]-native)<1e-7
        if pilot and arm=="control":
            assert abs(native-3.194884268741056)<.0005
        print("PASS replay",arm,digest(out/f"{arm}.pt"),flush=True)
    cache.unlink()


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
