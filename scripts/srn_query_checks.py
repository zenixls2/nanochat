"""Checks and prespecified diagnostics for the repeated-read experiment."""
import math
import torch
from nanochat.srn import normalize
from nanochat.srn_query import Query
from scripts.srn_checks import check_causal


def verify_query():
    m = Query(4,2,2,4,3,2)
    m.clock.copy_(torch.tensor([[.1,.4,.3,.2],[.25,.15,.25,.35]]))
    x = torch.tensor([[3,0,1,2],[3,2,0,1]])
    y = torch.tensor([[0,1,2,0],[2,0,1,1]])
    check_causal(m,x)
    lp = m(x)
    torch.testing.assert_close(lp.exp().sum(-1),torch.ones_like(x).float())
    torch.testing.assert_close(m(x,y,"none"),-lp.gather(2,y[:,:,None]).squeeze(2))
    # Dense independent oracle: enumerate source depths with matrix powers.
    for seq,row in zip(x,lp,strict=True):
        p = m.pi
        for t in range(len(seq)):
            tokens = seq[:t+1]
            key = normalize(m.key[:,torch.cat([tokens[:1],tokens[:-1]])])
            P = m.query@key@m.value[tokens]
            R = sum(m.clock[:,d:d+1]*torch.linalg.matrix_power(P,d) for d in range(4))
            E = R@m.b
            torch.testing.assert_close(p.view(2,2).sum(0)@E,row[t].exp())
            if t+1<len(seq):
                p = normalize(p*E[:,seq[t+1]].repeat(2))@m.operator()
    counts = m.expected(y)
    depth,q,v,k,exposure = counts[7:]
    torch.testing.assert_close(depth.sum(),torch.tensor(float(y.numel())))
    for a in (q,v,k,exposure):
        torch.testing.assert_close(a.sum(),(depth*torch.arange(4)).sum())
    # Check the full sequence likelihood derivative along simplex directions.
    for w,n in zip((m.clock,m.query,m.value,m.key),(depth,q,v,k),strict=True):
        score = n-(exposure if w is m.key else w*n.sum(1,keepdim=True))
        old = w.clone()
        direction = torch.arange(w.numel()).reshape(w.shape).float().cos()
        vals = []
        for step in (.005,-.005):
            w.copy_(normalize(old*(step*direction).exp()))
            vals.append(-m(x,y,"none").sum())
        w.copy_(old)
        torch.testing.assert_close((vals[0]-vals[1])/.01,(score*direction).sum(),atol=.0005,rtol=.002)
    m.update(counts,None,0)
    assert not torch.allclose(m(x),lp)
    print("PASS repeated query: causal, CE, dense powers, posterior counts, four directional scores")


def binding(model,bos):
    # Counterfactual directed pairs: a->b, b->c, d->e vs a->b, b->e, d->c.
    # Both candidates occur once. No sentinels beyond ordinary input and BOS.
    rng = torch.Generator().manual_seed(540)
    batch = torch.stack([torch.randperm(bos,generator=rng)[:7] for _ in range(512)])
    a,b,c,d,e,sep,pad = batch.T
    def prompts(u,v):
        return torch.stack([a*0+bos,a,b,sep,b,u,sep,d,v,sep]+[pad]*32+[sep,a],1)
    x,y = prompts(c,e),prompts(e,c)
    assert torch.equal(x.sort(1).values,y.sort(1).values) and torch.equal(x[:,9:],y[:,9:])
    def margins(z):
        rows = []
        for inputs in z.split(16):
            lp,f,_,Z,D = model(inputs,diagnose=True)
            pred = ((f[:,-1]/Z[:,-1,None,:])@model.b)*D[:,-1,None,:]
            rows.append(torch.cat([lp[:,-1,None,:],pred.log()],1))
        p = torch.cat(rows)
        ix = torch.arange(len(p))
        return p[ix,:,c]-p[ix,:,e]
    left,right = margins(x),margins(y)
    print("two-hop both directions /512 [mixture,0,1,2,3]",
          ((left>0)&(right<0)).sum(0).tolist(),"mean margin shift",(left-right).mean(0).tolist())


@torch.inference_mode()
def diagnostics(model,val,bos,lengths):
    from scripts.srn_remote import evaluate
    scores,usage = [],[]
    for y in val.split(16):
        x = y.roll(1,1)
        x[:,0] = bos
        lp,f,w,Z,D = model(x,diagnose=True)
        B = model.b.T[y]
        forced = (f*(B/Z)[:,:,None,:]).sum(-1)*D.gather(2,y[...,None])
        scores.append(-torch.cat([lp.gather(2,y[...,None]),forced.log()],2).double()/math.log(2))
        usage.append(w)
    costs = torch.cat(scores).sum(1)
    size = lengths[val].sum(1)
    print("predictive depth",torch.cat(usage).mean((0,1)).tolist())
    print("BPB [mixture,0,1,2,3] same time filter",(costs.sum(0)/size.sum()).tolist())
    gain = costs[:,1:-1]-costs[:,2:]
    loo = (gain.sum(0)-gain)/(size.sum()-size[:,None])
    print("gain BPB 1..3",(gain.sum(0)/size.sum()).tolist(),
          "row jackknife SE",(loo.std(0,correction=0)*math.sqrt(len(loo)-1)).tolist())
    binding(model,bos)
    evaluate(model,val,bos,lengths)
