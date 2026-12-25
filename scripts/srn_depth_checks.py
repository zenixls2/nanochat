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


def verify_residual():
    from nanochat.srn_residual import Residual
    from nanochat.srn import normalize
    x = torch.tensor([[3,0,1,2],[3,2,0,1]])
    y = torch.tensor([[0,1,2,0],[2,0,1,1]])
    m = Residual(4,2,2,4,3,2,tilt=True)
    base = Depth(4,2,2,4,3,2)
    m.alpha = 1.
    torch.testing.assert_close(m(x),base(x))
    for t,c in zip(m.expected(y)[:8],base.expected(y)[:8],strict=True):
        torch.testing.assert_close(t,c)
    m.alpha = .125
    plain = Residual(4,2,2,4,3,2)
    torch.testing.assert_close(m(x),plain(x))
    for t,c in zip(m.expected(y)[:8],plain.expected(y)[:8],strict=True):
        # Rejected draws change proposal counts, but leave the score unchanged.
        torch.testing.assert_close(t,c)
    m.accept.copy_(torch.linspace(.15,.85,8).reshape(4,2))
    assert not torch.allclose(m(x),plain(x))
    for model in (plain,m):
        check_causal(model,x)
        lp = model(x)
        for seq,row in zip(x,lp,strict=True):
            p = model.pi
            for t in range(len(seq)):
                tok = seq[:t+1]
                k = normalize(model.key[:,torch.cat([tok[:1],tok[:-1]])])
                B = .875*torch.eye(2)+.125*model.query@k@model.value[tok]
                P = normalize(B*m.accept[tok[-1]]) if model is m else B
                E = sum(torch.linalg.matrix_power(P,d) for d in range(4))@model.b/4
                torch.testing.assert_close(p.view(2,2).sum(0)@E,row[t].exp())
                if t+1<len(seq):
                    p = normalize(p*E[:,seq[t+1]].repeat(2))@model.operator()
        w = torch.tensor([.1,.2,.3,.4])
        stats,loss = model.weighted(y,w)
        def score():
            values = []
            for d in range(4):
                model.clock.copy_(torch.eye(4)[d])
                values.append(model(x,y))
            model.clock.fill_(.25)
            return torch.stack(values)
        torch.testing.assert_close(score(),loss)
        params = [model.query,model.value,model.key]
        scores = [n-p*n.sum(1,keepdim=True) for p,n in zip(params[:2],stats[8:10])]
        scores.append(stats[10]-stats[11])
        if model is m:
            yes,no = stats[12:]
            torch.testing.assert_close(yes.sum(),(w@torch.arange(4).float())*y.numel())
            params.append(m.accept)
            scores.append(yes-(yes+no)*m.accept)
        for p,g in zip(params,scores,strict=True):
            old = p.clone()
            direction = torch.arange(p.numel()).reshape_as(p).float().cos()
            vals = []
            for delta in (.01,-.01):
                shift = delta*direction
                p.copy_((old.logit()+shift).sigmoid() if p is getattr(model,"accept",None)
                        else normalize(old*shift.exp()))
                vals.append(-y.numel()*(w.double()@score().double()))
            p.copy_(old)
            torch.testing.assert_close(((vals[0]-vals[1])/.02).float(),(direction*g).sum(),
                                       atol=.0004,rtol=.003)
        model.update(model.expected(y),None,0)
        assert not torch.allclose(model(x),lp)
    print("PASS residual: dense powers, neutral tilt, causal filters, rejection scores and updates")
