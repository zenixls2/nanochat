import itertools
import torch
from nanochat.srn_retain import Retain
from nanochat.srn_conditional import Conditional
from scripts.srn_checks import check_causal
from nanochat.srn_blocks import compile_block, power


def verify_blocks(m):
    I = torch.eye(4,dtype=torch.float64)
    swap = I.roll(2,0)
    assert torch.equal((I+swap)[0],(I+swap)[2])
    A = m.operator().double()
    p = m.pi.double()
    first = m.b[:,0].double().repeat(2)[:,None]*swap
    second = m.b[:,1].double().repeat(2)[:,None]*A
    assert not torch.allclose(first@second,second@first)
    for seq,block in [([first,second,first],compile_block([first,second,first])),
                      ([second]*255,power(second,255))]:
        u,log = p,0.
        for factor in seq:
            q = u@factor
            log = log+q.sum().log()
            u = q/q.sum()
        q = p@block[0]
        torch.testing.assert_close(q/q.sum(),u,atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(block[1]+q.sum().log(),log,atol=1e-10,rtol=1e-12)
    print("PASS permutation collapse, ordered evidence and powered likelihood")


def verify_retain():
    m = Retain(4,2,2,3,3,rank=3)
    verify_blocks(m)
    x,y = torch.tensor([[3,0,1]]),torch.tensor([[0,1,2]])
    check_causal(m,x)
    counts = m.expected(y)
    ref = [torch.zeros_like(c) for c in counts]
    A = m.operator()
    total = 0.
    for path in itertools.product(range(4),repeat=3):
        mass = m.pi[path[0]].clone()
        events = []
        for t,z in enumerate(path):
            mass *= m.b[z%2,y[0,t]]
            if t:
                a = path[t-1]
                ids = [int(y[0,t-1-l]) if t>l else 3 for l in m.lags]
                action = torch.tensor([A[a,z],float(a==z)])
                w = m.lag[:,None,None]*m.u[ids,:,None]*m.hold[:,a,:]*action
                mass *= w.sum()
                events.append((a,z,ids,w/w.sum()))
        total += mass
        ref[0][path[0]] += mass
        for t,z in enumerate(path):
            ref[3][z%2,y[0,t]] += mass
        for a,z,ids,w in events:
            w = w*mass
            ref[1][a//2,a%2,z%2] += w[:,:,0].sum()
            ref[2][z%2,a//2,z//2] += w[:,:,0].sum()
            ref[7] += w.sum((1,2))
            for j,i in enumerate(ids):
                ref[8][i] += w[j].sum(1)
            ref[9][:,a] += w.sum(0)
    torch.testing.assert_close((-3*m(x,y)).exp(),total)
    for j in (0,1,2,3,7,8,9):
        torch.testing.assert_close(counts[j],ref[j]/total,atol=2e-5,rtol=1e-4)
    before = m(x)
    m.hold[:,:,1] = 0
    m.hold[:,:,0] = 1
    torch.testing.assert_close(m(x),Conditional(4,2,2,3,3,"both")(x))
    assert not torch.allclose(before,m(x))
    m.update(counts,None,0)
    assert not torch.allclose(before,m(x))
    print("PASS retain: weighted causal, exhaustive action credit, no-carry parity, update")


def summarize(m,avg,val,bos,lengths):
    f = avg[3].sum(1)
    p = f/f.sum()
    usage = float((-(p*p.log()).sum()).exp())
    print("lag",m.lag.tolist(),"carry posterior",float(avg[7][:,:,1].sum()/avg[7].sum()),
          "effective sites",usage,"hold std across sources",float(m.hold[:,:,1].std(1).mean()))
    x = val.roll(1,1)
    x[:,0] = bos
    def score():
        losses = [m(a,b,"none").sum() for a,b in zip(x.split(16),val.split(16),strict=True)]
        return float(sum(losses)/lengths[val].sum()/torch.log(torch.tensor(2.)))
    saved = m.hold.clone()
    try:
        m.hold[:,:,1] = 0
        m.hold[:,:,0] = 1
        print("forced recurrent BPB",score())
    finally:
        m.hold.copy_(saved)
