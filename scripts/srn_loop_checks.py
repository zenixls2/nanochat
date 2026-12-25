import itertools
import torch
from nanochat.srn_loop import Loop
from scripts.srn_checks import check_causal


def verify_loop(memory):
    m = Loop(4,2,2,3,3,memory)
    m.depth_bits = 1
    x,y = torch.tensor([[3,1]]),torch.tensor([[1,2]])
    check_causal(m,x)
    counts = m.expected(y)
    ref = [torch.zeros_like(c) for c in counts]
    def events(t,i):
        w = m.read[i,0] if memory else 1.
        for u,v in itertools.product(range(3),repeat=2):
            a = i
            weight = w
            keys = [(9,(i,0))] if memory else []
            for b in (u,v):
                reset = int(b==2)
                keys.append((8,reset))
                weight = weight*m.clock[reset]
                if not reset:
                    keys.append((7,(a,b)))
                    weight = weight*m.q[a,b]
                a = i if reset else b
            yield a,weight,keys
        if memory:
            for r in range(4):
                scores = [1+7*int(s%4==r) for s in x[0,:t+1]]
                for s,score in enumerate(scores):
                    token = x[0,s]
                    for a in range(2):
                        yield a,m.read[i,r+1]*score/sum(scores)*m.value[token,a],[(9,(i,r+1)),(10,(token,a))]
    obs = torch.zeros(2,2)
    records = {}
    for t,i in itertools.product(range(2),repeat=2):
        records[t,i] = []
        for a,w,keys in events(t,i):
            mass = w*m.b[a,y[0,t]]
            obs[t,i] += mass
            records[t,i].append((mass,keys+[(3,(a,y[0,t]))]))
    A = m.operator()
    total = 0.
    for u,v in itertools.product(range(4),repeat=2):
        mass = m.pi[u]*A[u,v]*obs[0,u%2]*obs[1,v%2]
        total += mass
        ref[0][u] += mass
        ref[1][u//2,u%2,v%2] += mass
        ref[2][v%2,u//2,v//2] += mass
        for t,i in enumerate((u%2,v%2)):
            for w,keys in records[t,i]:
                for j,idx in keys:
                    ref[j][idx] += mass*w/obs[t,i]
    torch.testing.assert_close((-2*m(x,y)).exp(),total)
    for j in [0,1,2,3,*range(7,len(ref))]:
        torch.testing.assert_close(counts[j],ref[j]/total,atol=2e-5,rtol=1e-4)
    m.depth_bits = 3
    counts = m.expected(y)
    n = counts[9][:,0].sum() if memory else torch.tensor(2.)
    torch.testing.assert_close(counts[8].sum(),8*n)
    old = m(x)
    m.update(counts,None,0)
    assert not torch.allclose(old,m(x))
    print("PASS loop: enumerated time paths, resets, prefix reads, eight draws, update")


def diagnostics(m,avg,val,bos,lengths):
    from scripts.srn_remote import evaluate
    from scripts.srn_smoothing import report
    x = val.roll(1,1)
    x[:,0] = bos
    def score():
        loss = sum(m(a,b,"none").sum() for a,b in zip(x.split(16),val.split(16),strict=True))
        return float(loss/lengths[val].sum()/torch.log(torch.tensor(2.)))
    print("clock",m.clock.tolist())
    report(m.q,float(m.clock[1]),m(x[:32],anchors=True))
    save = m.clock.clone()
    try:
        m.clock.copy_(torch.tensor([1.,0.]))
        print("no restart BPB",score())
        m.clock.copy_(torch.tensor([0.,1.]))
        print("zero loop BPB",score())
    finally:
        m.clock.copy_(save)
    if m.memory:
        print("read posterior",float(avg[7][:,1:].sum()/avg[7].sum()))
        save = m.read.clone()
        try:
            m.read.zero_()
            m.read[:,0] = 1
            print("no memory BPB",score())
        finally:
            m.read.copy_(save)
    evaluate(m,val,bos,lengths)
