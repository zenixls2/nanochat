"""R58 train-only adaptive read policy and low-rank equilibrium."""
from pathlib import Path
import sys,time
import torch
from nanochat.srn import normalize
from scripts.srn_horizon import DoubleResidual,check,matrices
from scripts.srn_mac import read,pair
from scripts.srn_bpe import restore


def equilibrium(m,h,s):
    v = h*s[:,None,:]
    mass = v.sum(2)
    v = v/mass[:,:,None]
    u = m.alpha*m.query*mass[:,None,:]
    leave = u.sum(2)
    tau = 1+(1-m.alpha)*s/leave
    chain = v@(u/leave[:,:,None])
    # (I - chain.T + 11.T) r = 1.
    A = torch.eye(chain.size(-1),dtype=h.dtype)+1-chain.transpose(1,2)
    r = torch.linalg.solve(A,torch.ones_like(mass)[...,None])
    return normalize((r*v).sum(1)*tau)


def tag(p,q,cuts):
    kl = (q*(q.log()-p.log())).sum(1)
    return kl if cuts is None else torch.bucketize(kl,cuts)


def fit(m,train):
    # Last 32 training batches replayed under the frozen uniform reference.
    rng = torch.Generator().manual_seed(81)
    losses,keys = [],[]
    for i in range(1024):
        ix = torch.randint(len(train)-63,(32,1),generator=rng)
        if i<992:
            continue
        y = train[ix+torch.arange(64)]
        x,_ = pair(y,m.bos)
        _,f,_,Z,D = m(x,diagnose=True)
        p,q = (f[:,:,j].reshape(-1,m.d) for j in (0,1))
        keys.append(tag(p,q,None))
        target = (m.b.T[y]/Z*D.gather(2,y[...,None])).reshape(-1,m.d)
        h = m.memory_rows(x).flatten(0,1)
        step,_ = m.operators(h,x.flatten())
        scores = []
        for d in range(1,17):
            if d>1:
                q = step(q)
            scores.append((q*target).sum(1))
        losses.append(torch.stack(scores,1))
    kl = torch.cat(keys)
    cuts = kl.quantile(torch.arange(1,9,dtype=kl.dtype)/9)
    bins = torch.bucketize(kl,cuts)
    likelihood = torch.cat(losses)
    w = likelihood.new_full((9,16),1/16)
    for _ in range(64):
        resp = normalize(w[bins]*likelihood)
        w = normalize(torch.zeros_like(w).index_add_(0,bins,resp)+.5)
    # Posterior mean depth minimizes squared discrepancy to latent depth.
    return cuts,w


def run(m,x,policy,cuts=None):
    D = (m.features(x)@m.gate.log()).exp()
    Z = D@m.b.T
    H = m.memory_rows(x)
    if policy is None:
        eq = equilibrium(m,H.flatten(0,1),m.accept[x.flatten()]).reshape_as(Z)
        return ((eq/Z)@m.b)*D,None
    p = m.pi.expand(len(x),-1)
    A = m.operator()
    dest,used = [],[]
    for t in range(x.size(1)):
        h,ids = H[:,t],x[:,t]
        prior = p.reshape(len(x),m.k,m.d).sum(1)
        step,back = m.operators(h,ids)
        q = step(prior)
        fixed = isinstance(policy,int)
        n = torch.full_like(ids,policy) if fixed else policy[tag(prior,q,cuts)]
        used.append(n)
        # The depth decision is complete before observing the next token.
        if t+1<x.size(1):
            obs = back(m.b.T[x[:,t+1]]/Z[:,t])
        for d in range(1,int(n.max())):
            if fixed:
                q = step(q)
                if t+1<x.size(1):
                    obs = back(obs)
            else:
                active = (n>d).nonzero().flatten()
                read_more,back_more = m.operators(h[active],ids[active])
                q[active] = read_more(q[active])
                if t+1<x.size(1):
                    obs[active] = back_more(obs[active])
        dest.append(q)
        if t+1<x.size(1):
            p = normalize(p*obs.repeat(1,m.k))@A
    return ((torch.stack(dest,1)/Z)@m.b)*D,torch.stack(used,1)


def verify(m):
    check(m)
    x = torch.tensor([[m.bos,1,2,3],[m.bos,8,7,6]])
    P = matrices(m,x)
    eq = equilibrium(m,m.memory_rows(x).flatten(0,1),m.accept[x.flatten()])
    torch.testing.assert_close((eq[:,None,:]@P).squeeze(1),eq)
    torch.testing.assert_close(torch.linalg.matrix_power(P,2048)[:,0],eq)
    cuts = torch.tensor([.001,.01,.03,.1],dtype=eq.dtype)
    plan = torch.tensor([1,3,7,9,16])
    for policy in (plan,None):
        probs,depths = run(m,x,policy,cuts)
        alt = x.clone()
        alt[:,-1] += 1
        other,n = run(m,alt,policy,cuts)
        torch.testing.assert_close(probs[:,:-1],other[:,:-1])
        torch.testing.assert_close(probs.sum(2),torch.ones_like(x).double())
        if depths is not None:
            assert torch.equal(depths[:,:-1],n[:,:-1])
            gate = (m.features(x)@m.gate.log()).exp()
            for i,seq in enumerate(x):
                p = m.pi
                for t in range(4):
                    E = normalize(m.b*gate[i,t])
                    R = torch.linalg.matrix_power(P[4*i+t],int(depths[i,t]))@E
                    torch.testing.assert_close(p.view(m.k,m.d).sum(0)@R,probs[i,t])
                    if t<3:
                        p = normalize(p*R[:,seq[t+1]].repeat(m.k))@m.operator()
    print("PASS analytic equilibrium, dense adaptive filters, causal choices")


@torch.inference_mode()
def main(root):
    torch.set_num_threads(4)
    tok = restore(root/"bpe.json")
    bos = tok.get_bos_token_id()
    m = DoubleResidual(1024,96,2,64,bos,tilt=True)
    m.load_state_dict(torch.load(root/"Residual.pt",weights_only=True))
    m.double().eval()
    for t in (m.pi,m.t,m.s,m.query,m.key,m.value):
        t.div_(t.sum(-1,keepdim=True))
    verify(m)
    def tokens(split):
        return torch.tensor(tok.encode(read(root.parent,split).numpy().tobytes().decode()))
    cuts,w = fit(m,tokens("train"))
    plan = (w@torch.arange(1,17,dtype=w.dtype)).round().long()
    path = root/"adaptive.pt"
    with path.open("xb") as f:
        torch.save({"cuts":cuts,"w":w,"plan":plan},f)
    saved = torch.load(path,weights_only=True)
    assert all(torch.equal(saved[k],v) for k,v in zip(("cuts","w","plan"),(cuts,w,plan)))
    print("KL cuts",cuts.tolist(),"depth policy",plan.tolist(),flush=True)
    ids = tokens("validation")
    lengths = torch.tensor([len(tok.decode_single_token_bytes(i)) for i in range(bos)])
    val = ids[:414*64].reshape(414,64)
    size = int(lengths[val].sum())
    assert size==65405
    # Spectral and directional diagnostics on one position per row.
    x,_ = pair(val,bos)
    h = m.memory_rows(x)[:,-1]
    tokens_last = x[:,-1]
    P = m.alpha*(m.query@h)+(1-m.alpha)*torch.eye(m.d,dtype=h.dtype)
    P = normalize(P*m.accept[tokens_last][:,None,:])
    lam = torch.linalg.eigvals(P).abs().sort(descending=True).values[:,1]
    a = m.pi.reshape(m.k,m.d).sum(0)
    delta = a@P-a
    ratio = (delta[:,None,:]@P).squeeze(1).norm(dim=1)/delta.norm(dim=1)
    print("last-position median abs lambda2, directional ratio, 1% modal steps",
          lam.median().item(),ratio.median().item(),(-4.605170186/lam.log()).ceil().median().item())
    for policy in (1,8,16,saved["plan"],None):
        bits = 0.
        hist = torch.zeros(17,dtype=torch.long)
        start = time.perf_counter()
        for y in val.split(16):
            pred,n = run(m,pair(y,bos)[0],policy,saved["cuts"])
            bits -= pred.gather(2,y[...,None]).log2().sum().item()
            if n is not None:
                hist += n.flatten().bincount(minlength=17)
        print("policy",policy,"BPB",bits/size,"seconds",time.perf_counter()-start,
              "mean reads",float(hist@torch.arange(17))/val.numel() if n is not None else "solve",
              "histogram",hist.tolist(),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
