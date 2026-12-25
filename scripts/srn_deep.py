"""R58 stochastic forced-depth training, Apple Silicon."""
import sys
import time
from pathlib import Path
import torch
import mlx.core as mx
from nanochat.srn_residual import Residual
from nanochat.srn_conditional import Conditional
from scripts.srn_mac import read
from scripts.srn_bpe import build
from scripts.srn_depth_checks import verify_residual
from scripts.srn_checks import check_causal


def check(sites=2,controllers=2):
    verify_residual()
    m = Residual(4,sites,controllers,4,3,4,tilt=True)
    m.accept.copy_(torch.linspace(.2,.8,m.accept.numel()).reshape_as(m.accept))
    x = torch.tensor([[3,0,1,2],[3,1,2,0]])
    y = torch.tensor([[0,1,2,0],[1,2,0,2]])
    check_causal(m,x)
    for d in (0,1,3,8,16):
        m.forced = d
        stats = Conditional.expected(m,y,depth_loss=True)
        torch.testing.assert_close(stats[12].sum(),torch.tensor(float(y.numel()*d)))
        h = m.memory_rows(x)
        B = .875*torch.eye(sites)+.125*(m.query@h)
        P = B*m.accept[x][:,:,None,:]
        E = torch.linalg.matrix_power(P/P.sum(-1,keepdim=True),d)@m.b
        p = m.pi.expand(len(x),-1)
        nll = 0.
        for t in range(4):
            e = E[torch.arange(len(x)),t,:,y[:,t]]
            q = p*e.repeat(1,controllers)
            nll -= q.sum(1).log().sum()
            p = (q/q.sum(1,keepdim=True))@m.operator()
        torch.testing.assert_close(stats[-1],nll/y.numel())
        torch.testing.assert_close(stats[1].sum(),torch.tensor(6.))
        torch.testing.assert_close(stats[2].sum(),torch.tensor(6.))
    print("PASS forced 0..16 counts, dense sequence likelihood and causal input",flush=True)


def main(data,out,compact=False):
    torch.set_num_threads(4)
    mx.set_cache_limit(64<<20)
    sites,k = (16,5) if compact else (96,2)
    check(sites,k)
    out.mkdir(exist_ok=False)
    train,_,_,bos = build(read(data,"train"),read(data,"validation"),out/"bpe.json")
    m = Residual(1024,sites,k,64,bos,tilt=True)
    count = sum(t.numel() for t in m.buffers())
    print("sites/controllers",sites,k,"weights",count,"excluding clock",count-m.clock.numel())
    if compact:
        assert count <= 122922 and count > 122922*.99
    # The inherited 4-column clock remains a uniform diagnostic reference.
    m.running_loss = torch.zeros(4)
    rng = torch.Generator().manual_seed(81)
    depths = torch.randint(17,(1024,),generator=torch.Generator().manual_seed(58))
    print("depth histogram",depths.bincount().tolist(),flush=True)
    avg = None
    start = time.perf_counter()
    for step,d in enumerate(depths.tolist()):
        ix = torch.randint(len(train)-63,(32,1),generator=rng)
        y = train[ix+torch.arange(64)]
        m.forced = d
        stats = Conditional.expected(m,y)
        avg = m.update(stats,avg,step)
    del m.forced
    assert all(torch.isfinite(t).all() for t in m.buffers())
    assert (m.clock==.25).all()
    print("1024 steps seconds",time.perf_counter()-start,"MLX peak MiB",mx.get_peak_memory()/2**20)
    torch.save(m.state_dict(),out/"Residual.pt")
    replay = Residual(1024,sites,k,64,bos,tilt=True)
    replay.load_state_dict(torch.load(out/"Residual.pt",weights_only=True))
    assert all(torch.equal(a,b) for a,b in zip(m.buffers(),replay.buffers(),strict=True))
    print("PASS frozen weight replay")


if __name__=="__main__":
    assert sys.argv[3:] in ([],["--compact"])
    main(Path(sys.argv[1]),Path(sys.argv[2]),bool(sys.argv[3:]))
