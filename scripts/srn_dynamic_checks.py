import itertools
import torch
from nanochat.srn_dynamic import Dynamic, repeat
from scripts.srn_checks import check_causal


def verify_dynamic():
    m = Dynamic(4,2,2,3,3,rank=3)
    x, y = torch.tensor([[3,0,1]]), torch.tensor([[0,1,2]])
    check_causal(m,x)
    counts = m.expected(y)
    ref = [torch.zeros_like(v) for v in counts]
    total = 0.
    A = m.operator()
    for path in itertools.product(range(4), repeat=3):
        mass = m.pi[path[0]].clone()
        events = []
        for t,z in enumerate(path):
            mass *= m.b[z%2,y[0,t]]
            if t:
                a = path[t-1]
                ids = [int(y[0,t-1-l]) if t>l else 3 for l in m.lags]
                r = m.route[1:,None]*m.u[ids]*m.v[:,z]
                f = m.route[0]*A[a,z]
                den = f+r.sum()
                mass *= den
                events.append((a,z,ids,f/den,r/den))
        total += mass
        ref[0][path[0]] += mass
        for t,z in enumerate(path):
            ref[3][z%2,y[0,t]] += mass
        for a,z,ids,f,r in events:
            ref[1][a//2,a%2,z%2] += mass*f
            ref[2][z%2,a//2,z//2] += mass*f
            ref[7][0] += mass*f
            ref[7][1:] += mass*r.sum(1)
            for i,j in enumerate(ids):
                ref[8][j] += mass*r[i]
            ref[9][:,z] += mass*r.sum(0)
    torch.testing.assert_close((-3*m(x,y)).exp(),total)
    for i in (0,1,2,3,7,8,9):
        torch.testing.assert_close(counts[i],ref[i]/total, atol=2e-5, rtol=1e-4)
    before = m(x)
    other = Dynamic(4,2,2,3,3,rank=3)
    other.update(counts,None,0,shrink=False)
    m.update(counts,None,0)
    torch.testing.assert_close(other.gate.pow(.997),m.gate)
    for name,w in other.named_buffers():
        if name != "gate":
            torch.testing.assert_close(w,getattr(m,name))
    assert not torch.allclose(before,m(x))
    M,c = (A*m.route[0]).double(),m.context(y)[1][0,0].double()
    p = m.pi.double()
    for _ in range(255):
        p = p@M+c
    P,q = repeat(M,c,255)
    torch.testing.assert_close(m.pi.double()@P+q,p,rtol=1e-12,atol=1e-12)
    print("PASS dynamic: 64 joint paths, routes, U/V, causal, update, 255 loops")


def remote(m,val,bos,lengths):
    x = val.roll(1,1)
    x[:,0] = bos
    alt = x.clone()
    alt[:,1:-31] = x[:,1:-31].flip(1)
    def score(inputs):
        lp = torch.cat([m(b)[:,-1] for b in inputs.split(16)])
        return float(-lp.gather(1,val[:,-1:]).sum()/lengths[val[:,-1]].sum()/torch.log(torch.tensor(2.)))
    base = score(x)
    remote_delta = score(alt)-base
    saved = m.route.clone()
    try:
        m.route[0] += m.route[3:].sum()
        m.route[3:] = 0
        ablated = score(x)-base
    finally:
        m.route.copy_(saved)
    print("route", saved.tolist(), "final_bpb", base, "remote_delta",remote_delta,"disable_8_32_delta",ablated)
