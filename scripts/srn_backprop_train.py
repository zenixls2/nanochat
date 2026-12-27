"""R73 BP side-by-side with unmodified R72-W EM. No warm start."""
import json
from pathlib import Path
import sys
import time
import mlx.core as mx
import numpy as np
import torch
from nanochat.srn_backprop import Adam,CompiledAdam,ROWS,inputs,packed_inputs,export,weights,read_kernels
from scripts.srn_vector_train import check,fresh,prepare,digest,score,pair
from nanochat.srn_residual import Residual
from nanochat.srn_geometric import Geometric
from scripts.srn_adaptive import run


class Static(Residual):
    """Original R59 buffer schema. Matrix power supports zero training depth."""
    predict = Geometric.predict
    forced = 16

    def reads(self,x):
        proposal = .875*torch.eye(16)+.125*(self.query@self.memory_rows(x))
        raw = proposal*self.accept[x][...,None,:]
        return torch.linalg.matrix_power(raw/raw.sum(-1,keepdim=True),self.forced)


def make(static):
    ref = fresh(32)
    if not static:
        return ref
    m = Static(1024,16,5,64,1015,tilt=True)
    m.running_loss = torch.zeros(4)
    expected = ref.state_dict()
    del expected["history"]
    torch.testing.assert_close(m.state_dict(),expected,atol=0,rtol=0)
    return m


def preflight(static):
    check(32)
    m = make(static)
    y = torch.tensor([[3,8,1,4,8],[7,8,3,5,9]])
    x,_ = pair(y,1015)
    opt = Adam(m,static)
    torch.testing.assert_close(m.predict(x),fresh(32).predict(x))
    # Break offset and gate symmetry before checking gradients.
    for name in ("gate","accept"):
        a = opt.params[name]
        opt.params[name] = .45*mx.sin(mx.arange(a.size).reshape(a.shape))
    export(m,opt.params)
    batch = inputs(m,y)
    for depth in (0,1,4,16):
        nll,grad = opt.grad(opt.params,*batch,depth)
        ref = make(static)
        ref.forced = depth
        params = {k:torch.tensor(np.array(v),requires_grad=True) for k,v in opt.params.items()}
        for k in ROWS:
            setattr(ref,k,params[k].softmax(-1))
        ref.accept = .1+.8*params["accept"].sigmoid()
        ref.gate = (params["gate"]-params["gate"].amax(-1,keepdim=True)).exp()
        probs = ref.predict(x)
        if static and depth:
            original = run(ref,x,depth)[0]
            torch.testing.assert_close(probs,original,atol=1e-7,rtol=2e-5)
            probs = original
        target = -probs.gather(2,y[...,None]).log().mean()
        target.backward()
        torch.testing.assert_close(torch.tensor(nll.item()),target.detach(),atol=2e-5,rtol=1e-5)
        for k,p in params.items():
            expected = torch.zeros_like(p) if p.grad is None else p.grad
            actual = torch.tensor(np.array(grad[k]))
            torch.testing.assert_close(actual,expected,atol=2e-6,rtol=.001)
            if depth==16:
                assert expected.norm()>0 and (actual-expected).norm()<.005*expected.norm(),k
    m.forced = 4
    before_score = m.predict(x).gather(2,y[...,None]).log().mean()
    for i in range(1,9):
        opt.step(batch,4,i)
    export(m,opt.params)
    m.forced = 4
    after = m.predict(x)
    assert after.gather(2,y[...,None]).log().mean()>before_score
    changed = x.clone()
    changed[:,3:] = 1
    torch.testing.assert_close(m.predict(changed)[:,:3],after[:,:3])
    clone = make(static)
    clone.load_state_dict(m.state_dict())
    clone.forced = 4
    torch.testing.assert_close(clone.predict(x),after)
    if static:
        from nanochat.srn_conditional import Conditional
        from nanochat.srn_nested import future
        tokens = torch.arange(1024)
        paths = torch.stack([torch.full_like(tokens,1015),tokens],1)
        p = run(clone,paths,4)[0].double()
        torch.testing.assert_close(future(clone,[None]),p[0,0]@p[:,1],atol=1e-7,rtol=2e-5)
        clone.update(Conditional.expected(clone,y),None,0)
    else:
        clone.learn(y,0,4)
    assert (clone.predict(x)-after).abs().max()>0
    print("PASS BP gradients vs original torch autograd (0/1/4/16), causal, fit, replay, EM switch",flush=True)


def compare(a,b,atol,rtol):
    torch.testing.assert_close(torch.tensor(np.array(a)),torch.tensor(np.array(b)),
                               atol=atol,rtol=rtol)


def fast_check():
    net = make(False)
    opt,fast = Adam(net),CompiledAdam(net)
    rng = torch.Generator().manual_seed(73)
    y = torch.randint(1015,(32,64),generator=rng)
    for k in ("accept","gate"):
        w = opt.params[k]
        opt.params[k] = fast.params[k] = .4*mx.sin(mx.arange(w.size).reshape(w.shape))
    a,b = inputs(net,y),packed_inputs(net,y)
    for x,z in zip(a,b,strict=True):
        compare(x,z,0,0)
    altered = y.clone()
    altered[:,32:] = 42
    later = packed_inputs(net,altered)
    def prefix(params,x):
        path = read_kernels(weights(params),x,3,False,True)
        return path[-1][:33,...,0].mean()
    probe = mx.value_and_grad(prefix)
    left,g = probe(fast.params,b[0])
    right,h = probe(fast.params,later[0])
    compare(left,right,1e-7,0)
    for k in g:
        compare(g[k],h[k],1e-7,1e-4)
    for d in (0,7,16):
        la,ga = opt.grad(opt.params,*a,d)
        lb,gb = fast.grad(fast.params,*b,d)
        mx.eval(la,lb,ga,gb)
        compare(la,lb,2e-5,0)
        for k in ga:
            compare(ga[k],gb[k],1e-7,1e-3)
    for i,d in enumerate((7,0,7,16,1),1):
        assert abs(opt.step(a,d,i)-fast.step(b,d,i))<2e-5
        for state in ("params","m","v"):
            for k,v in getattr(opt,state).items():
                compare(v,getattr(fast,state)[k],2e-6 if state=="params" else 1e-8,2e-4)
    export(net,fast.params)
    clone = make(False)
    clone.load_state_dict(net.state_dict())
    torch.testing.assert_close(net.predict(y[:2,:5]),clone.predict(y[:2,:5]))
    print("PASS fast features, production gradients, Adam decay/reuse, export",flush=True)


def bench(cache,depths):
    """Fresh optimizers with identical inputs and step numbers, reference first."""
    with cache.open("rb") as f:
        data = torch.tensor(np.fromfile(f,dtype="<u2",count=320*2048).astype("int64")).view(-1,32,64)
    for trainer,prep in ((Adam,inputs),(CompiledAdam,packed_inputs)):
        net = make(False)
        opt = trainer(net)
        mx.reset_peak_memory()
        start = time.monotonic()
        times = []
        for i,y in enumerate(data,1):
            d = int(depths[i-1])
            t = time.monotonic()
            nll = opt.step(prep(net,y),d,i)
            times.append(time.monotonic()-t)
        warm = sum(times[64:])
        print(trainer.__name__,dict(cold_s=time.monotonic()-start,warm_s=warm,
              tok_s=256*2048/warm,nll=nll,metal_peak=mx.get_peak_memory()),flush=True)


def main(data,out):
    torch.set_num_threads(4)
    mx.set_cache_limit(64<<20)
    static = out.name in ("r59bpcheck","r59bp")
    print("BP architecture", "R59" if static else "R72-W",flush=True)
    preflight(static)
    cap = out.name=="r74full"
    fast = cap or out.name in ("r73packed","r73fast")
    if fast:
        fast_check()
    def model():
        m = make(static)
        if cap:
            from scripts.srn_refresh import Refresh
            deploy = Refresh(32)
            deploy.load_state_dict(m.state_dict())
            deploy.reset(1.)
            return deploy
        return m
    if cap:
        from scripts.srn_refresh import checks
        probe = model()
        probe.accept.copy_(torch.linspace(.2,.8,probe.accept.numel()).reshape_as(probe.accept))
        checks(probe)
    if out.name in ("r73check","r59bpcheck"):
        return
    assert fast or out.name in ("r73bp","r59bp")
    out.mkdir(exist_ok=False)
    cache,val,lens,bos = prepare(data,out)
    assert digest(cache)=="46c671ffff67150ffd3b72324bc4ad1c578c78beb610ac5d06a0a4579ce0cf8d"
    assert digest(out/"bpe.json")=="00e572305f4db24ffbda6362563829b522dc7db7d40b54eba7dab8d2aabc71c0"
    assert val.numel()==103680 and int(lens[val].sum())==262007 and bos==1015
    assert cache.stat().st_size//4096==48397
    depths = torch.randint(17,(48397,),generator=torch.Generator().manual_seed(58))
    if out.name=="r73packed":
        bench(cache,depths)
        cache.unlink()
        return
    m = model()
    opt = CompiledAdam(m,"cap" if cap else "full") if fast else Adam(m,static)
    prep = packed_inputs if fast else inputs
    export(m,opt.params)
    initial = score(m,val)["bpb"]
    assert abs(initial-3.9834580060090694)<2e-6
    print("PASS matched step 0",initial,flush=True)
    (out/"config.json").write_text(json.dumps(dict(architecture="R59" if static else "R72-W",
        width=None if static else 32,sites=16,depth=16,trainer="bp",compiled=fast,
        refresh_cap=2 if cap else None)))
    best,elapsed = float("inf"),0.
    with cache.open("rb") as f:
        for i,d in enumerate(depths.tolist(),1):
            y = torch.from_numpy(np.fromfile(f,dtype="<u2",count=2048).astype("int64")).view(32,64)
            assert y.max()<bos
            start = time.monotonic()
            opt.step(prep(m,y),d,i)
            elapsed += time.monotonic()-start
            if i in (256,1024,48397) or i%8192==0:
                export(m,opt.params)
                line = dict(step=i,train_s=elapsed,**score(m,val,i==48397))
                print(line,flush=True)
                with (out/"curve.jsonl").open("a") as log:
                    print(json.dumps(line),file=log)
                for name in (["best","latest"] if line["bpb"]<best else ["latest"]):
                    tmp = out/"tmp.pt"
                    torch.save(m.state_dict(),tmp)
                    tmp.replace(out/(name+".pt"))
                best = min(best,line["bpb"])
    (out/"latest.pt").replace(out/"final.pt")
    for name,expected in (("best",best),("final",line["bpb"])):
        net = model()
        path = out/(name+".pt")
        net.load_state_dict(torch.load(path,weights_only=True))
        assert abs(score(net,val)["bpb"]-expected)<1e-7
        print("PASS replay",name,digest(path),flush=True)
    cache.unlink()


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
