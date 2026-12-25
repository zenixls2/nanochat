import torch
from nanochat.srn_depth import Depth,gibbs
from nanochat.srn_query import Query
from scripts.srn_checks import check_causal


def verify_depth():
    m = Depth(4,2,2,4,3,2)
    m.gate.copy_(torch.linspace(.3,2.,m.gate.numel()).reshape_as(m.gate))
    x = torch.tensor([[3,0,1,2],[3,2,0,1]])
    y = torch.tensor([[0,1,2,0],[2,0,1,1]])
    base = Query(4,2,2,4,3,2)
    base.load_state_dict(m.state_dict())
    w = torch.tensor([.1,.2,.3,.4])
    total,loss = m.weighted(y,w)
    ref = [torch.zeros_like(t) for t in total]
    for d in range(4):
        base.clock.copy_(torch.eye(4)[d])
        torch.testing.assert_close(loss[d],base(x,y))
        counts = base.expected(y)
        for a,b in zip(ref,counts,strict=True):
            a.add_(b,alpha=float(w[d]))
        if d==0:
            assert all(a.abs().sum()==0 for a in counts[8:])
    for a,b in zip(total,ref,strict=True):
        torch.testing.assert_close(a,b)
    torch.testing.assert_close(total[7].sum(0),w*y.numel())
    torch.testing.assert_close(total[8].sum(),(w@torch.arange(4).float())*y.numel())
    assert (m.clock==.25).all()
    m.update(m.expected(y),None,0)
    torch.testing.assert_close(m.clock[0],(-loss).softmax(0))
    frozen = {k:v.clone() for k,v in m.named_buffers() if k!="clock"}
    gain = m.calibrate([y])
    for k,v in frozen.items():
        assert torch.equal(v,getattr(m,k))
    torch.testing.assert_close(m.clock.sum(1),torch.ones(2))
    offset = gain-.1*m.clock.double().log()
    torch.testing.assert_close(offset,offset[:,:1].expand_as(offset))
    assert gibbs(gain,10.).max()<=m.clock.max()
    check_causal(m,x)
    print("PASS depth: four independent sequence NLLs, weighted counts, clock, Gibbs optimum, frozen fit")


def compare(model,val,bos,lengths,stage):
    saved = model.clock.clone()
    totals = []
    try:
        for c in [saved,stage,torch.full_like(saved,.25),*torch.eye(4)]:
            model.clock.copy_(c)
            bits = 0.
            for y in val.split(32):
                x = y.roll(1,1)
                x[:,0] = bos
                bits += model(x,y,"none").double().sum()/torch.log(torch.tensor(2.)).double()
            totals.append(float(bits/lengths[val].sum()))
    finally:
        model.clock.copy_(saved)
    print("full-filter BPB [calibrated,stage1,uniform,0,1,2,3]",totals)
